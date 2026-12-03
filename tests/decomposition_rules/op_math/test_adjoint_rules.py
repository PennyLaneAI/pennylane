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
"""Tests for the legacy adjoint decomposition rules."""

# pylint: disable=too-few-public-methods

from textwrap import dedent

import pytest

import pennylane2 as qp
from pennylane2.decomposition.resources import Resources, resource_rep
from pennylane2.decomposition_rules.op_math.adjoint import adjoint_cancel as adjoint_cancel_legacy
from pennylane2.decomposition_rules.op_math.adjoint import adjoint_negate_angle, make_adjoint_decomp
from pennylane2.ops.op_math.adjoint2 import _adjoint_abstract
from pennylane2.testing import decomp_rule_to_tape
from tests.decomposition.conftest import to_resources


class CustomOp(qp.operation.LegacyOperator):
    resource_keys = {"key"}

    @property
    def resource_params(self):
        return {"key": 0}


@pytest.mark.unit
class TestAdjointDecompositionRules:
    """Tests the decomposition rules defined for the adjoint of operations."""

    def test_cancel_adjoint(self):
        """Tests that the adjoint of an adjoint cancels out."""

        op = qp.adjoint(qp.adjoint(CustomOp(0.5, wires=0)))

        tape = decomp_rule_to_tape(op, adjoint_cancel_legacy)

        assert tape.operations == [CustomOp(0.5, wires=0)]
        assert adjoint_cancel_legacy.compute_resources(**op.resource_params) == to_resources(
            {resource_rep(CustomOp, key=0): 1}
        )

    @pytest.mark.capture
    def test_cancel_adjoint_capture(self):
        """Tests that the adjoint of an adjoint works with capture."""

        op = qp.adjoint(qp.adjoint(CustomOp(0.5, wires=0)))

        tape = decomp_rule_to_tape(op, adjoint_cancel_legacy)
        assert tape.operations == [CustomOp(0.5, wires=0)]

    def test_adjoint_general(self):
        """Tests the adjoint of a general operator can be correctly decomposed."""

        @qp.register_resources({qp.H: 1, qp.CNOT: 2, qp.RX: 1, qp.T: 1}, name="custom_decomp")
        def _custom_decomp(phi, wires, **_):
            qp.H(wires[0])
            qp.CNOT(wires=wires[:2])
            qp.RX(phi, wires=wires[1])
            qp.CNOT(wires=wires[1:3])
            qp.T(wires[2])

        op = qp.adjoint(CustomOp(0.5, wires=[0, 1, 2]))
        rule = make_adjoint_decomp(_custom_decomp)

        assert str(rule) == dedent("""
            @register_condition(_condition_fn)
            @register_resources(
                _resource_fn,
                work_wires=base_decomposition._work_wire_spec,  # pylint: disable=protected-access
                exact=base_decomposition.exact_resources,
                name=f"adjoint({base_decomposition.name})",
            )
            def _impl(*params, wires, base):
                # pylint: disable-next=protected-access
                ops.adjoint(base_decomposition._impl)(*params, wires=wires, **base.hyperparameters)

            where base_decomposition is defined as:

            @qp.register_resources({qp.H: 1, qp.CNOT: 2, qp.RX: 1, qp.T: 1}, name="custom_decomp")
            def _custom_decomp(phi, wires, **_):
                qp.H(wires[0])
                qp.CNOT(wires=wires[:2])
                qp.RX(phi, wires=wires[1])
                qp.CNOT(wires=wires[1:3])
                qp.T(wires[2])
            """).strip()

        assert rule.name == "adjoint(custom_decomp)"

        tape = decomp_rule_to_tape(op, rule)

        assert tape.operations == [
            qp.adjoint(qp.T(2)),
            qp.adjoint(qp.CNOT(wires=[1, 2])),
            qp.adjoint(qp.RX(0.5, wires=1)),
            qp.adjoint(qp.CNOT(wires=[0, 1])),
            qp.adjoint(qp.H(wires=0)),
        ]

        assert rule.compute_resources(**op.resource_params) == Resources(
            {
                _adjoint_abstract(qp.T): 1,
                _adjoint_abstract(qp.CNOT): 2,
                _adjoint_abstract(qp.RX): 1,
                _adjoint_abstract(qp.H): 1,
            }
        )

    def test_adjoint_rotation(self):
        """Tests the adjoint_negate_angle decomposition."""

        op = qp.adjoint(CustomOp(0.5, wires=[0, 1, 2]))
        tape = decomp_rule_to_tape(op, adjoint_negate_angle)

        assert tape.operations == [CustomOp(-0.5, wires=[0, 1, 2])]
        assert adjoint_negate_angle.compute_resources(**op.resource_params) == Resources(
            {resource_rep(CustomOp, key=0): 1}
        )
