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
"""Tests for the Operator2 controlled decomposition rules."""

import warnings

import numpy as np
import pytest

import pennylane2 as qp
from pennylane2.core import queuing
from pennylane2.core.operator import abstractify
from pennylane2.decomposition.decomposition_rule import register_resources
from pennylane2.decomposition.resources import Resources
from pennylane2.decomposition_rules.common import _normalize_control_values
from pennylane2.decomposition_rules.op_math.controlled2 import (
    controlled_flip_adjoint,
    controlled_to_unitary,
    flip_zero_control,
    make_controlled_decomp,
    single_work_wire,
)
from pennylane2.ops.op_math.adjoint2 import Adjoint2
from pennylane2.ops.op_math.controlled2 import ControlledOp2
from pennylane2.testing import decomp_rule_to_tape
from pennylane2.typing import Bool, Complex, Float, Wire
from tests.core.operator.operator2_utils import (
    CompilableOp,
    DynOp,
    DynOpWithMatrix,
    NonParametricOp,
    OneWireDynOp,
)
from tests.decomposition.conftest import to_resources


@pytest.mark.unit
@pytest.mark.parametrize("control_values, flipped", [([1, 1], []), ([1, 0], [3]), ([0, 0], [2, 3])])
def test_normalize_control_values(control_values, flipped):
    """Only zero-valued controls receive X gates on either side of the body."""
    with qp.queuing.AnnotatedQueue() as queue:
        with _normalize_control_values([2, 3], control_values):
            qp.Toffoli([2, 3, 0])

    flips = [qp.X(wire) for wire in flipped]
    assert queue.queue == [*flips, qp.Toffoli([2, 3, 0]), *flips]


@pytest.mark.capture
def test_normalize_control_values_branch_prob():
    """Both flip loops carry the caller's estimate for a zero control value."""
    from pennylane2.capture.primitives import cond_prim, for_loop_prim

    def circuit(control_values):
        control_wires = qp.math.asarray([2, 3], like="jax")
        with _normalize_control_values(control_wires, control_values, branch_prob=0.25):
            qp.Toffoli([2, 3, 0])

    before, after = qp.testing.find_eqns(
        qp.capture.make_plxpr(circuit)(np.array([1, 0])), for_loop_prim
    )
    for loop in (before, after):
        [flip] = qp.testing.find_eqns(loop.params["jaxpr_body_fn"], cond_prim)
        assert flip.params["estimated_probabilities"] == (0.25, 0.75)


@pytest.mark.unit
class TestControlledDecomposition:
    """Tests applying control on the decomposition of the base operator."""

    def test_make_controlled_decomp2(self):
        """Tests the controlled decomp wrapper for ControlledOp2."""

        def _condition_fn(phi, wires):  # pylint: disable=unused-argument
            return len(wires) > 2

        def _resource_fn(phi, wires):  # pylint: disable=unused-argument
            return {OneWireDynOp: len(wires), qp.CNOT: len(wires) - 1}

        @qp.register_condition(_condition_fn)
        @qp.register_resources(_resource_fn, name="custom_decomp")
        def _custom_decomp(phi, wires):
            @qp.for_loop(0, len(wires))
            def _loop(i):
                OneWireDynOp(phi, wires[i])

            @qp.for_loop(0, len(wires) - 1)
            def _loop2(i):
                qp.CNOT([i, i + 1])

            _loop()
            _loop2()

        ctrl_rule = make_controlled_decomp(_custom_decomp)

        op = qp.ctrl(DynOp(0.5, [0]), control=[1])
        assert not ctrl_rule.is_applicable(**op.arguments)

        op = qp.ctrl(DynOp(0.5, [0, 1, 2]), control=[3])
        assert ctrl_rule.is_applicable(**op.arguments)

        tape = decomp_rule_to_tape(op, ctrl_rule)

        assert tape.operations == [
            ControlledOp2(OneWireDynOp(0.5, 0), control_wires=[3]),
            ControlledOp2(OneWireDynOp(0.5, 1), control_wires=[3]),
            ControlledOp2(OneWireDynOp(0.5, 2), control_wires=[3]),
            ControlledOp2(qp.X(1), [3, 0]),
            ControlledOp2(qp.X(2), [3, 1]),
        ]

        assert ctrl_rule.compute_resources(**op.arguments) == to_resources(
            {
                ControlledOp2(abstractify(OneWireDynOp), control_wires=Wire[1]): 3,
                qp.ctrl(qp.X(Wire[1]), control=Wire[2], control_values=Bool[2]): 2,
                qp.X: 1,
            }
        )

    def test_flip_control_adjoint2(self):
        """Tests the controlled_flip_adjoint decomposition."""

        op = qp.ctrl(qp.adjoint(DynOp(0.5, wires=[0, 1])), control=2)
        tape = decomp_rule_to_tape(op, controlled_flip_adjoint)

        assert tape.operations == [qp.adjoint(qp.ctrl(DynOp(0.5, wires=[0, 1]), 2))]
        assert controlled_flip_adjoint.compute_resources(**op.arguments) == to_resources(
            {Adjoint2(ControlledOp2(DynOp(Float, Wire[2]), control_wires=Wire[1])): 1}
        )

    def test_flip_zero_control2(self):
        """Tests the new flip_zero_control."""

        def _condition_fn(control_wires, **_):
            return len(control_wires) == 3

        @qp.register_condition(_condition_fn)
        @qp.register_resources({qp.CNOT: 3, qp.H: 2}, name="custom_controlled_rule")
        def _custom_controlled_rule(base, control_wires, **_):
            qp.CNOT(control_wires[:2])
            qp.H(control_wires[2])
            qp.CNOT([control_wires[-1], base.wires[0]])
            qp.H(control_wires[2])
            qp.CNOT(control_wires[:2])

        custom_rule = flip_zero_control(_custom_controlled_rule, "custom_rule")

        op = qp.ctrl(NonParametricOp(wires=[0]), control=[1, 2, 3, 4])
        assert not custom_rule.is_applicable(**op.arguments)

        op = qp.ctrl(NonParametricOp(wires=[0]), control=[1, 2, 3], control_values=[1, 1, 0])
        assert custom_rule.is_applicable(**op.arguments)

        resources = custom_rule.compute_resources(**op.arguments)
        assert resources == to_resources({qp.CNOT: 3, qp.H: 2, qp.X: 3})

        tape = decomp_rule_to_tape(op, custom_rule)

        assert tape.operations == [
            qp.X(3),
            qp.CNOT([1, 2]),
            qp.H(3),
            qp.CNOT([3, 0]),
            qp.H(3),
            qp.CNOT([1, 2]),
            qp.X(3),
        ]

    @pytest.mark.catalyst
    def test_flip_zero_control_qjit(self):
        """Tests flip_zero_control with qjit."""

        @qp.register_resources({qp.CNOT: 3, qp.H: 2}, name="custom_controlled_rule")
        def _custom_controlled_rule(base, control_wires, **_):
            qp.CNOT(control_wires[:2])
            qp.H(control_wires[2])
            qp.CNOT([control_wires[-1], base.wires[0]])
            qp.H(control_wires[2])
            qp.CNOT(control_wires[:2])

        custom_rule = flip_zero_control(_custom_controlled_rule, "custom_rule")
        op = NonParametricOp(wires=[0])

        @qp.qjit
        @qp.qnode(qp.device("null.qubit", wires=4))
        def circuit(cvals):
            custom_rule(
                base=op,
                control_wires=[1, 2, 3],
                control_values=cvals,
                work_wires=[],
                work_wire_type="borrowed",
            )
            return qp.probs()

        specs = qp.specs(circuit, level="device")([1, 1, 0])
        assert specs.resources.quantum_operations == {"CNOT": 3, "Hadamard": 2, "PauliX": 2}

    @pytest.mark.capture
    def test_flip_zero_control_capture(self):
        """Capture both flip loops and their branch probabilities for list-valued controls."""

        from pennylane2.capture.primitives import cond_prim, for_loop_prim
        from pennylane2.exceptions import CaptureWarning
        from pennylane2.tape.plxpr_conversion import CollectOpsandMeas

        @qp.register_resources({qp.CNOT: 3, qp.H: 2}, name="custom_controlled_rule")
        def _custom_controlled_rule(base, control_wires, **_):
            qp.CNOT(control_wires[:2])
            qp.H(control_wires[2])
            qp.CNOT([control_wires[-1], base.wires[0]])
            qp.H(control_wires[2])
            qp.CNOT(control_wires[:2])

        custom_rule = flip_zero_control(_custom_controlled_rule, "custom_rule")
        op = NonParametricOp(wires=[0])

        def circuit():
            custom_rule(
                base=op,
                control_wires=[1, 2, 3],
                control_values=[1, 1, 0],
                work_wires=[],
                work_wire_type="borrowed",
            )

        # Structured capture must succeed (no fallback to an unrolled Python loop).
        with warnings.catch_warnings():
            warnings.simplefilter("error", CaptureWarning)
            plxpr = qp.capture.make_plxpr(circuit)()

        before, after = qp.testing.find_eqns(plxpr, for_loop_prim)
        for loop in (before, after):
            [flip] = qp.testing.find_eqns(loop.params["jaxpr_body_fn"], cond_prim)
            assert flip.params["estimated_probabilities"] == (0.5, 0.5)

        collector = CollectOpsandMeas()
        collector.eval(plxpr.jaxpr, plxpr.consts)
        assert collector.state["ops"] == [
            qp.X(3),
            qp.CNOT([1, 2]),
            qp.H(3),
            qp.CNOT([3, 0]),
            qp.H(3),
            qp.CNOT([1, 2]),
            qp.X(3),
        ]

    @pytest.mark.unit
    def test_controlled_decomp_with_work_wire2(self):
        """Tests the controlled decomposition with a single work wire (Lemma 7.11 from https://arxiv.org/pdf/quant-ph/9503016)."""

        op = qp.ctrl(DynOp(0.5, [0]), control=[1, 2, 3], control_values=[1, 0, 1])

        with queuing.AnnotatedQueue() as q:
            qp.Projector([0], wires=4)
            single_work_wire(**op.arguments)

        assert single_work_wire.compute_resources(**op.arguments) == to_resources(
            {
                qp.X: 3,
                ControlledOp2(DynOp(Float, Wire[1]), control_wires=Wire[1]): 1,
                qp.MultiControlledX(Wire[4]): 2,
            }
        )

        tape = qp.tape.QuantumScript.from_queue(q)
        [tape], _ = qp.transforms.resolve_dynamic_wires([tape], min_int=4)

        assert tape.operations == [
            qp.Projector([0], wires=4),
            qp.X(2),
            qp.MultiControlledX([1, 2, 3, 4]),
            qp.ctrl(DynOp(0.5, [0]), control=[4]),
            qp.MultiControlledX([1, 2, 3, 4]),
            qp.X(2),
        ]

    @pytest.mark.unit
    def test_decompose_to_controlled_unitary2(self):
        """Tests the decomposition to controlled qubit unitary."""

        op = qp.ctrl(DynOpWithMatrix(0.1, 0.2, 0.3, wires=0), control=[1, 2, 3], work_wires=[4, 5])
        tape = decomp_rule_to_tape(op, controlled_to_unitary)

        assert tape.operations == [
            qp.ControlledQubitUnitary(
                qp.Rot.compute_matrix(0.1, 0.2, 0.3), wires=[1, 2, 3, 0], work_wires=[4, 5]
            )
        ]
        assert controlled_to_unitary.compute_resources(**op.arguments) == Resources(
            {
                qp.ControlledQubitUnitary(
                    Complex[2, 2],
                    wires=Wire[3 + 1],
                    control_values=Bool[3],
                    work_wires=Wire[2],
                    work_wire_type="borrowed",
                ): 1
            }
        )


@pytest.mark.catalyst
def test_make_controlled_decomp_closes_over_compilable_args():
    """Regression test for ``make_controlled_decomp``: ``static_argnames``/``compilable_argnames``
    must be closed over (via ``functools.partial``) rather than forwarded as keyword arguments
    to ``qp.ctrl(...)``. Catalyst's controlled-callable tracing traces *all* keyword arguments
    passed to the wrapped callable, so forwarding a compilable arg would turn it into a tracer
    and break any decomposition that branches on it with a Python ``if`` (as
    :class:`~.OutMultiplier`'s ``mod``/``output_wires_zeroed`` do)."""

    @register_resources(lambda n, wires: {qp.X: 1} if n else {qp.Y: 1}, name="some_decomp")
    def _some_decomp(n, wires):
        if n:
            qp.X(wires[0])
        else:
            qp.Y(wires[0])

    op = CompilableOp(True, wires=[0])
    rule = make_controlled_decomp(_some_decomp)

    @qp.qjit(capture=False)
    @qp.qnode(qp.device("lightning.qubit", wires=2))
    def f():
        rule(
            base=op,
            control_wires=[1],
            control_values=[True],
            work_wires=[],
            work_wire_type="zeroed",
        )
        return qp.probs()

    # Would raise a ``TracerBoolConversionError`` if ``n`` were forwarded as a traced kwarg.
    f()

    # ``n=True`` must take the ``qp.X`` branch, not the ``qp.Y`` one.
    assert "PauliX" in f.mlir
    assert "PauliY" not in f.mlir
