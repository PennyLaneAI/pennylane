# Copyright 2026 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for the Operator2 adjoint decomposition rules."""

import pytest

import pennylane2 as qp
from pennylane2.decomposition.decomposition_rule import register_condition, register_resources
from pennylane2.decomposition.resources import Resources
from pennylane2.decomposition_rules.op_math.adjoint2 import (
    adjoint_cancel,
    adjoint_negate_angle,
    make_adjoint_decomp,
)
from pennylane2.ops.op_math.adjoint2 import Adjoint2, _adjoint_abstract
from pennylane2.testing import decomp_rule_to_tape
from pennylane2.typing import Float, Wire
from tests.core.operator.operator2_utils import CompilableOp, DynOp, OneWireDynOp
from tests.decomposition.conftest import to_resources


@pytest.mark.unit
class TestAdjointDecompositionRules:
    """Tests the decomposition rules defined for the adjoint of operations."""

    def test_cancel_adjoint2(self):
        """Tests the adjoint_cancel rule written for Operator2."""

        op = qp.adjoint(qp.adjoint(OneWireDynOp(0.5, wires=[0])))

        tape = decomp_rule_to_tape(op, adjoint_cancel)

        assert tape.operations == [OneWireDynOp(0.5, wires=[0])]
        assert adjoint_cancel.compute_resources(**op.arguments) == to_resources({OneWireDynOp: 1})

    def test_adjoint2_general(self):
        """Tests the rules populated for Adjoint2."""

        @register_condition(lambda phi, wires: len(wires) == 1)
        @register_resources({qp.RX: 1, qp.H: 1, qp.T: 1, OneWireDynOp: 1}, name="custom_rule")
        def custom_rule(phi, wires):
            qp.H(wires)
            qp.RX(phi, wires)
            qp.T(wires)
            OneWireDynOp(phi, wires)

        qp.add_decomps(DynOp, custom_rule)

        op = qp.adjoint(DynOp(0.5, wires=0))
        [rule] = qp.list_decomps(op)

        op2 = qp.adjoint(DynOp(0.5, wires=[0, 1]))
        [rule2] = qp.list_decomps(op2)
        assert not rule2.is_applicable(**op2.arguments)

        assert rule.compute_resources(**op.arguments) == to_resources(
            {
                _adjoint_abstract(qp.T): 1,
                _adjoint_abstract(qp.RX): 1,
                _adjoint_abstract(qp.H): 1,
                Adjoint2(OneWireDynOp(Float, Wire[1])): 1,
            }
        )

        tape = decomp_rule_to_tape(op, rule)

        assert tape.operations == [
            qp.adjoint(OneWireDynOp(0.5, wires=0)),
            qp.adjoint(qp.T)(0),
            qp.adjoint(qp.RX)(0.5, 0),
            qp.adjoint(qp.H(0)),
        ]


def test_adjoint_rotation_decomposition_rule():
    """Tests the adjoint_negate_angle decomposition with an ``Operator2`` base."""

    op = qp.adjoint(OneWireDynOp(0.5, wires=[0]))
    assert isinstance(op, Adjoint2)

    tape = qp.testing.decomp_rule_to_tape(op, adjoint_negate_angle)

    assert tape.operations == [OneWireDynOp(-0.5, wires=[0])]
    assert adjoint_negate_angle.compute_resources(**op.arguments) == Resources(
        {OneWireDynOp(Float, wires=Wire[1]): 1}
    )


@pytest.mark.catalyst
def test_make_adjoint_decomp_closes_over_compilable_args():
    """Regression test for ``make_adjoint_decomp``: ``static_argnames``/``compilable_argnames``
    must be closed over (via ``functools.partial``) rather than forwarded as keyword arguments
    to ``qp.adjoint(...)``. Catalyst's ``AdjointCallable`` traces *all* keyword arguments passed
    to the wrapped callable, so forwarding a compilable arg would turn it into a tracer and break
    any decomposition that branches on it with a Python ``if`` (as :class:`~.OutMultiplier`'s
    ``mod``/``output_wires_zeroed`` do)."""

    @register_resources(lambda n, wires: {qp.X: 1} if n else {qp.Y: 1}, name="some_decomp")
    def _some_decomp(n, wires):
        if n:
            qp.X(wires[0])
        else:
            qp.Y(wires[0])

    op = CompilableOp(True, wires=[0])
    rule = make_adjoint_decomp(_some_decomp)

    @qp.qjit(capture=False)
    @qp.qnode(qp.device("lightning.qubit", wires=1))
    def f():
        rule(base=op)
        return qp.probs()

    # Would raise a ``TracerBoolConversionError`` if ``n`` were forwarded as a traced kwarg.
    f()

    # ``n=True`` must take the ``qp.X`` branch, not the ``qp.Y`` one.
    assert "PauliX" in f.mlir
    assert "PauliY" not in f.mlir
