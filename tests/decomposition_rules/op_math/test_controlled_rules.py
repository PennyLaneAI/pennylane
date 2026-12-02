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
"""Tests for the legacy controlled decomposition rules."""

# pylint: disable=too-few-public-methods

from textwrap import dedent

import pytest

import pennylane2 as qp
from pennylane2.core import LegacyOperator, Operator1, queuing
from pennylane2.decomposition.resources import (
    Resources,
    adjoint_resource_rep,
    controlled_resource_rep,
)
from pennylane2.decomposition_rules.op_math.controlled import (
    controlled_flip_adjoint as controlled_flip_adjoint_legacy,
)
from pennylane2.decomposition_rules.op_math.controlled import (
    controlled_to_unitary as controlled_to_unitary_legacy,
)
from pennylane2.decomposition_rules.op_math.controlled import (
    ctrl_single_work_wire,
)
from pennylane2.decomposition_rules.op_math.controlled import (
    flip_zero_control as flip_zero_control_legacy,
)
from pennylane2.decomposition_rules.op_math.controlled import (
    make_controlled_decomp as make_controlled_decomp_legacy,
)
from pennylane2.ops.op_math.controlled2 import ControlledOp2
from pennylane2.testing import decomp_rule_to_tape
from pennylane2.typing import Bool, Complex, Float, Wire
from tests.decomposition.conftest import to_resources


class DummyHadamard(qp.operation.LegacyOperator):
    resource_keys = set({})
    num_wires = 1


class CustomMultiQubitOp(qp.operation.Operation):
    """A custom op."""

    resource_keys = {"num_wires"}

    @property
    def resource_params(self):
        return {"num_wires": len(self.wires)}


def _custom_resource(num_wires):
    return {
        qp.X: 1,
        qp.CNOT: 1,
        qp.Toffoli: 1,
        qp.MultiControlledX(Wire[4], work_wires=Wire[1], work_wire_type="zeroed"): 1,
        qp.RX: 1,
        qp.Rot: 1,
        qp.CRZ: 1,
        qp.MultiRZ(Float, Wire[num_wires]): 1,
        qp.ctrl(qp.MultiRZ(Float, Wire[num_wires - 1]), control=Wire[1], control_values=Bool[1]): 1,
        qp.PauliRot(Float, pauli_word="XYX", wires=Wire[3]): 1,
        qp.Z: 1,
        qp.CZ: 1,
    }


@qp.register_resources(_custom_resource, name="custom_decomp")
def custom_decomp(*params, wires, **_):
    qp.X(wires[0])
    qp.CNOT(wires=wires[:2])
    qp.Toffoli(wires=wires[:3])
    qp.MultiControlledX(wires=wires[:4], control_values=[1, 0, 1], work_wires=[4])
    qp.RX(params[0], wires=wires[0])
    qp.Rot(params[0], params[1], params[2], wires=wires[0])
    qp.CRZ(params[0], wires=wires[:2])
    qp.MultiRZ(params[0], wires=wires)
    qp.ctrl(qp.MultiRZ(params[0], wires=wires[1:]), control=wires[0])
    qp.PauliRot(params[0], "XYX", wires=wires[:3])
    qp.Z(wires[0])
    qp.CZ(wires=wires[:2])


@pytest.mark.unit
class TestControlledDecomposition:
    """Tests applying control on the decomposition of the base operator."""

    def test_single_control_wire(self):
        """Tests a single control wire."""

        rule = make_controlled_decomp_legacy(custom_decomp)

        # Single control wire controlled on 1
        op = qp.ctrl(
            CustomMultiQubitOp(0.5, 0.6, 0.7, wires=[0, 1, 2, 3, 4, 5]), control=[6], work_wires=[7]
        )
        tape = decomp_rule_to_tape(op, rule)

        expected_ops = [
            ControlledOp2(qp.X(wires=0), control_wires=[6], work_wires=[7]),
            ControlledOp2(qp.X(wires=1), control_wires=[6, 0], work_wires=[7]),
            ControlledOp2(qp.X(wires=2), control_wires=[6, 0, 1], work_wires=[7]),
            ControlledOp2(
                qp.X(wires=3),
                control_wires=[6, 0, 1, 2],
                work_wires=[7, 4],
                control_values=[1, 1, 0, 1],
            ),
            ControlledOp2(qp.RX(0.5, wires=0), control_wires=[6], work_wires=[7]),
            ControlledOp2(qp.Rot(0.5, 0.6, 0.7, wires=0), control_wires=[6], work_wires=[7]),
            qp.ops.Controlled(qp.RZ(0.5, wires=[1]), control_wires=[6, 0], work_wires=[7]),
            qp.ops.ControlledOp2(
                qp.MultiRZ(0.5, wires=[0, 1, 2, 3, 4, 5]),
                control_wires=[6],
                work_wires=[7],
            ),
            qp.ops.ControlledOp2(
                qp.MultiRZ(0.5, wires=[1, 2, 3, 4, 5]),
                control_wires=[6, 0],
                work_wires=[7],
            ),
            qp.ctrl(
                qp.PauliRot(0.5, "XYX", wires=[0, 1, 2]),
                control=[6],
                work_wires=[7],
            ),
            ControlledOp2(qp.Z(wires=0), control_wires=[6], work_wires=[7]),
            ControlledOp2(qp.Z(wires=1), control_wires=[6, 0], work_wires=[7]),
        ]
        for actual, expected in zip(tape.operations, expected_ops, strict=True):
            qp.assert_equal(actual, expected)

        actual_resources = rule.compute_resources(**op.resource_params)
        assert actual_resources == to_resources(
            {
                qp.ctrl(
                    qp.X(Wire[1]), control=Wire[1], control_values=Bool[1], work_wires=Wire[1]
                ): 1,
                qp.ctrl(
                    qp.X(Wire[1]), control=Wire[2], control_values=Bool[2], work_wires=Wire[1]
                ): 1,
                qp.ctrl(
                    qp.X(Wire[1]), control=Wire[3], control_values=Bool[3], work_wires=Wire[1]
                ): 1,
                qp.ctrl(
                    qp.X(Wire[1]), control=Wire[4], control_values=Bool[4], work_wires=Wire[2]
                ): 1,
                qp.ctrl(
                    qp.RX(Float, Wire[1]),
                    control=Wire[1],
                    control_values=Bool[1],
                    work_wires=Wire[1],
                ): 1,
                qp.ctrl(
                    qp.Rot(Float, Float, Float, Wire[1]),
                    control=Wire[1],
                    control_values=Bool[1],
                    work_wires=Wire[1],
                ): 1,
                qp.ctrl(qp.RZ(Float, Wire[1]), Wire[2], work_wires=Wire[1]): 1,
                qp.ctrl(qp.MultiRZ(Float, Wire[6]), Wire[1], work_wires=Wire[1]): 1,
                qp.ctrl(qp.MultiRZ(Float, Wire[5]), Wire[2], work_wires=Wire[1]): 1,
                qp.ctrl(qp.PauliRot(Float, "XYX", wires=Wire[3]), Wire[1], work_wires=Wire[1]): 1,
                qp.ctrl(
                    qp.Z(Wire[1]), control=Wire[1], control_values=Bool[1], work_wires=Wire[1]
                ): 1,
                qp.ctrl(
                    qp.Z(Wire[1]), control=Wire[2], control_values=Bool[2], work_wires=Wire[1]
                ): 1,
            }
        )

    def test_double_control_wire(self):
        """Tests two control wires."""

        rule = make_controlled_decomp_legacy(custom_decomp)

        assert str(rule) == dedent("""
            @register_condition(_condition_fn)
            @register_resources(
                _resource_fn,
                work_wires=base_decomposition._work_wire_spec,  # pylint: disable=protected-access
                exact=base_decomposition.exact_resources,
                name=f"controlled({base_decomposition.name})",
            )
            # pylint: disable-next=too-many-arguments
            def _impl(*params, wires, control_wires, control_values, work_wires, work_wire_type, base, **_):
                zero_control_wires = [
                    w for w, val in zip(control_wires, control_values, strict=True) if not val
                ]
                for w in zero_control_wires:
                    ops.PauliX(w)
                # We're extracting control wires and base wires from the wires argument instead
                # of directly using control_wires and base.wires, `wires` is properly traced, but
                # `control_wires` and `base.wires` are not.
                ops.ctrl(
                    base_decomposition._impl,  # pylint: disable=protected-access
                    control=wires[: len(control_wires)],
                    work_wires=work_wires,
                    work_wire_type=work_wire_type,
                )(*params, wires=wires[-len(base.wires) :], **base.hyperparameters)
                for w in zero_control_wires:
                    ops.PauliX(w)

            where base_decomposition is defined as:

            @qp.register_resources(_custom_resource, name="custom_decomp")
            def custom_decomp(*params, wires, **_):
                qp.X(wires[0])
                qp.CNOT(wires=wires[:2])
                qp.Toffoli(wires=wires[:3])
                qp.MultiControlledX(wires=wires[:4], control_values=[1, 0, 1], work_wires=[4])
                qp.RX(params[0], wires=wires[0])
                qp.Rot(params[0], params[1], params[2], wires=wires[0])
                qp.CRZ(params[0], wires=wires[:2])
                qp.MultiRZ(params[0], wires=wires)
                qp.ctrl(qp.MultiRZ(params[0], wires=wires[1:]), control=wires[0])
                qp.PauliRot(params[0], "XYX", wires=wires[:3])
                qp.Z(wires[0])
                qp.CZ(wires=wires[:2])
            """).strip()

        assert rule.name == "controlled(custom_decomp)"

        # Single control wire controlled on 1
        op = qp.ctrl(
            CustomMultiQubitOp(0.5, 0.6, 0.7, wires=[0, 1, 2, 3, 4, 5]),
            control=[6, 7],
            control_values=[False, True],
            work_wires=[8],
        )
        tape = decomp_rule_to_tape(op, rule)

        expected_ops = [
            qp.X(6),
            ControlledOp2(qp.X(wires=0), control_wires=[6, 7], work_wires=[8]),
            ControlledOp2(qp.X(wires=1), control_wires=[6, 7, 0], work_wires=[8]),
            ControlledOp2(qp.X(wires=2), control_wires=[6, 7, 0, 1], work_wires=[8]),
            ControlledOp2(
                qp.X(wires=3),
                control_wires=[6, 7, 0, 1, 2],
                work_wires=[8, 4],
                control_values=[1, 1, 1, 0, 1],
            ),
            qp.ctrl(qp.RX(0.5, wires=0), control=[6, 7], work_wires=[8]),
            qp.ctrl(
                qp.Rot(0.5, 0.6, 0.7, wires=0),
                control=[6, 7],
                work_wires=[8],
            ),
            qp.ctrl(qp.RZ(0.5, wires=[1]), control=[6, 7, 0], work_wires=[8]),
            qp.ctrl(
                qp.MultiRZ(0.5, wires=[0, 1, 2, 3, 4, 5]),
                control=[6, 7],
                work_wires=[8],
            ),
            qp.ctrl(
                qp.MultiRZ(0.5, wires=[1, 2, 3, 4, 5]),
                control=[6, 7, 0],
                work_wires=[8],
            ),
            qp.ctrl(
                qp.PauliRot(0.5, "XYX", wires=[0, 1, 2]),
                control=[6, 7],
                work_wires=[8],
            ),
            ControlledOp2(qp.Z(wires=0), control_wires=[6, 7], work_wires=[8]),
            qp.ctrl(qp.Z(1), control=[6, 7, 0], work_wires=[8]),
            qp.X(6),
        ]

        for actual, expected in zip(tape.operations, expected_ops, strict=True):
            qp.assert_equal(actual, expected)

        actual_resources = rule.compute_resources(**op.resource_params)
        assert actual_resources == to_resources(
            {
                qp.X: 2,
                qp.ctrl(
                    qp.X(Wire[1]), control=Wire[2], control_values=Bool[2], work_wires=Wire[1]
                ): 1,
                qp.ctrl(
                    qp.X(Wire[1]), control=Wire[3], control_values=Bool[3], work_wires=Wire[1]
                ): 1,
                qp.ctrl(
                    qp.X(Wire[1]), control=Wire[4], control_values=Bool[4], work_wires=Wire[1]
                ): 1,
                qp.ctrl(
                    qp.X(Wire[1]), control=Wire[5], control_values=Bool[5], work_wires=Wire[2]
                ): 1,
                qp.ctrl(
                    qp.RX(Float, Wire[1]),
                    control=Wire[2],
                    control_values=Bool[2],
                    work_wires=Wire[1],
                ): 1,
                qp.ctrl(
                    qp.Rot(Float, Float, Float, Wire[1]),
                    control=Wire[2],
                    control_values=Bool[2],
                    work_wires=Wire[1],
                ): 1,
                qp.ctrl(
                    qp.RZ(Float, Wire[1]),
                    control=Wire[3],
                    control_values=Bool[3],
                    work_wires=Wire[1],
                ): 1,
                qp.ctrl(
                    qp.MultiRZ(Float, Wire[6]),
                    control=Wire[2],
                    control_values=Bool[2],
                    work_wires=Wire[1],
                ): 1,
                qp.ctrl(
                    qp.MultiRZ(Float, Wire[5]),
                    control=Wire[3],
                    control_values=Bool[3],
                    work_wires=Wire[1],
                ): 1,
                qp.ctrl(
                    qp.PauliRot(Float, "XYX", wires=Wire[3]),
                    control=Wire[2],
                    control_values=Bool[2],
                    work_wires=Wire[1],
                ): 1,
                qp.ctrl(
                    qp.Z(Wire[1]), control=Wire[2], control_values=Bool[2], work_wires=Wire[1]
                ): 1,
                qp.ctrl(
                    qp.Z(Wire[1]), control=Wire[3], control_values=Bool[3], work_wires=Wire[1]
                ): 1,
            }
        )

    def test_multi_control_wires(self):
        """Tests with multiple (more than 2) control wires."""

        rule = make_controlled_decomp_legacy(custom_decomp)

        # Single control wire controlled on 1
        op = qp.ctrl(
            CustomMultiQubitOp(0.5, 0.6, 0.7, wires=[0, 1, 2, 3, 4, 5]),
            control=[6, 7, 9],
            control_values=[False, True, False],
            work_wires=[8],
        )
        tape = decomp_rule_to_tape(op, rule)

        expected_ops = [
            qp.X(6),
            qp.X(9),
            ControlledOp2(qp.X(wires=0), control_wires=[6, 7, 9], work_wires=[8]),
            ControlledOp2(qp.X(wires=1), control_wires=[6, 7, 9, 0], work_wires=[8]),
            ControlledOp2(qp.X(wires=2), control_wires=[6, 7, 9, 0, 1], work_wires=[8]),
            ControlledOp2(
                qp.X(wires=3),
                control_wires=[6, 7, 9, 0, 1, 2],
                work_wires=[8, 4],
                control_values=[1, 1, 1, 1, 0, 1],
            ),
            qp.ctrl(qp.RX(0.5, wires=0), control=[6, 7, 9], work_wires=[8]),
            qp.ctrl(
                qp.Rot(0.5, 0.6, 0.7, wires=0),
                control=[6, 7, 9],
                work_wires=[8],
            ),
            qp.ctrl(qp.RZ(0.5, wires=[1]), control=[6, 7, 9, 0], work_wires=[8]),
            qp.ctrl(
                qp.MultiRZ(0.5, wires=[0, 1, 2, 3, 4, 5]),
                control=[6, 7, 9],
                work_wires=[8],
            ),
            qp.ctrl(
                qp.MultiRZ(0.5, wires=[1, 2, 3, 4, 5]),
                control=[6, 7, 9, 0],
                work_wires=[8],
            ),
            qp.ctrl(
                qp.PauliRot(0.5, "XYX", wires=[0, 1, 2]),
                control=[6, 7, 9],
                work_wires=[8],
            ),
            qp.ctrl(qp.Z(0), control=[6, 7, 9], work_wires=[8]),
            qp.ctrl(qp.Z(1), control=[6, 7, 9, 0], work_wires=[8]),
            qp.X(6),
            qp.X(9),
        ]

        for actual, expected in zip(tape.operations, expected_ops, strict=True):
            qp.assert_equal(actual, expected)

        if isinstance(op, Operator1):
            actual_resources = rule.compute_resources(**op.resource_params)
        else:
            actual_resources = rule.compute_resources(**op.arguments)
        assert actual_resources == to_resources(
            {
                qp.X: 4,
                qp.ctrl(
                    qp.X(Wire[1]), control=Wire[3], control_values=Bool[3], work_wires=Wire[1]
                ): 1,
                qp.ctrl(
                    qp.X(Wire[1]), control=Wire[4], control_values=Bool[4], work_wires=Wire[1]
                ): 1,
                qp.ctrl(
                    qp.X(Wire[1]), control=Wire[5], control_values=Bool[5], work_wires=Wire[1]
                ): 1,
                qp.ctrl(
                    qp.X(Wire[1]), control=Wire[6], control_values=Bool[6], work_wires=Wire[2]
                ): 1,
                qp.ctrl(
                    qp.RX(Float, Wire[1]),
                    control=Wire[3],
                    control_values=Bool[3],
                    work_wires=Wire[1],
                ): 1,
                qp.ctrl(
                    qp.Rot(Float, Float, Float, Wire[1]),
                    control=Wire[3],
                    control_values=Bool[3],
                    work_wires=Wire[1],
                ): 1,
                qp.ctrl(
                    qp.RZ(Float, Wire[1]),
                    control=Wire[4],
                    control_values=Bool[4],
                    work_wires=Wire[1],
                ): 1,
                qp.ctrl(
                    qp.MultiRZ(Float, Wire[6]),
                    control=Wire[3],
                    control_values=Bool[3],
                    work_wires=Wire[1],
                ): 1,
                qp.ctrl(
                    qp.MultiRZ(Float, Wire[5]),
                    control=Wire[4],
                    control_values=Bool[4],
                    work_wires=Wire[1],
                ): 1,
                qp.ctrl(
                    qp.PauliRot(Float, "XYX", wires=Wire[3]),
                    control=Wire[3],
                    control_values=Bool[3],
                    work_wires=Wire[1],
                ): 1,
                qp.ctrl(
                    qp.Z(Wire[1]), control=Wire[3], control_values=Bool[3], work_wires=Wire[1]
                ): 1,
                qp.ctrl(
                    qp.Z(Wire[1]), control=Wire[4], control_values=Bool[4], work_wires=Wire[1]
                ): 1,
            }
        )

    def test_flip_control_adjoint(self):
        """Tests the controlled_flip_adjoint decomposition."""

        op = qp.ctrl(qp.adjoint(CustomMultiQubitOp(0.5, wires=[0, 1])), control=2)
        tape = decomp_rule_to_tape(op, controlled_flip_adjoint_legacy)

        assert tape.operations == [qp.adjoint(qp.ctrl(CustomMultiQubitOp(0.5, wires=[0, 1]), 2))]
        assert controlled_flip_adjoint_legacy.compute_resources(**op.resource_params) == Resources(
            {
                adjoint_resource_rep(
                    qp.ops.Controlled,
                    {
                        "base_class": CustomMultiQubitOp,
                        "base_params": {"num_wires": 2},
                        "num_control_wires": 1,
                        "num_zero_control_values": 0,
                        "num_work_wires": 0,
                        "work_wire_type": "borrowed",
                    },
                ): 1
            }
        )

    def test_flip_zero_control(self):
        """Tests the `flip_zero_control` modifier."""

        @qp.register_resources({qp.CNOT: 3, qp.H: 2}, name="custom_controlled_rule")
        def _custom_controlled_rule(wires, **_):
            qp.CNOT(wires[0:2])
            qp.H(wires[1])
            qp.CNOT(wires[1:3])
            qp.H(wires[1])
            qp.CNOT(wires[0:2])

        rule = flip_zero_control_legacy(_custom_controlled_rule)
        assert rule.name == "flip_zero_ctrl_values(custom_controlled_rule)"

        assert str(rule) == dedent("""
            @register_condition(_condition_fn)
            @register_resources(
                _resource_fn,
                work_wires=inner_decomp._work_wire_spec,  # pylint: disable=protected-access
                exact=inner_decomp.exact_resources,
                name=name or f"flip_zero_ctrl_values({inner_decomp.name})",
            )
            def _impl(*params, wires, control_wires, control_values, **kwargs):
                zero_control_wires = [
                    w for w, val in zip(control_wires, control_values, strict=True) if not val
                ]
                for w in zero_control_wires:
                    ops.PauliX(w)
                inner_decomp(
                    *params,
                    wires=wires,
                    control_wires=control_wires,
                    control_values=[1] * len(control_wires),  # all control values are 1 now
                    **kwargs,
                )
                for w in zero_control_wires:
                    ops.PauliX(w)

            where inner_decomp is defined as:

            @qp.register_resources({qp.CNOT: 3, qp.H: 2}, name="custom_controlled_rule")
            def _custom_controlled_rule(wires, **_):
                qp.CNOT(wires[0:2])
                qp.H(wires[1])
                qp.CNOT(wires[1:3])
                qp.H(wires[1])
                qp.CNOT(wires[0:2])
            """).strip()

        with qp.queuing.AnnotatedQueue() as q:
            rule(wires=[2, 3, 4], control_wires=[2, 3], control_values=[True, False])

        assert q.queue == [
            qp.X(3),
            qp.CNOT([2, 3]),
            qp.H(3),
            qp.CNOT([3, 4]),
            qp.H(3),
            qp.CNOT([2, 3]),
            qp.X(3),
        ]

    @pytest.mark.unit
    def test_controlled_decomp_with_work_wire(self):
        """Tests the controlled decomposition with a single work wire (Lemma 7.11 from https://arxiv.org/pdf/quant-ph/9503016)."""

        class CustomRot(LegacyOperator):
            """A dummy legacy (Operator1) single-qubit op with a defined matrix."""

            @staticmethod
            def compute_matrix(*params):
                return qp.Rot.compute_matrix(*params)

        # the rule requires more than two control wires
        op = qp.ctrl(CustomRot(0.123, 0.234, 0.345, wires=0), control=[1, 2, 3])
        assert ctrl_single_work_wire.is_applicable(**op.resource_params)

        assert ctrl_single_work_wire.compute_resources(**op.resource_params) == to_resources(
            {
                qp.MultiControlledX(Wire[4]): 2,
                controlled_resource_rep(CustomRot, {}, 1): 1,
            }
        )
        assert ctrl_single_work_wire.get_work_wire_spec(**op.resource_params).zeroed == 1

        with queuing.AnnotatedQueue() as q:
            qp.Projector([0], wires=4)
            ctrl_single_work_wire(*op.parameters, wires=op.wires, **op.hyperparameters)

        tape = qp.tape.QuantumScript.from_queue(q)
        [tape], _ = qp.transforms.resolve_dynamic_wires([tape], min_int=4)
        mat = qp.matrix(tape, wire_order=[0, 1, 2, 3, 4])
        expected_mat = qp.matrix(op @ qp.Projector([0], wires=4), wire_order=[0, 1, 2, 3, 4])
        assert qp.math.allclose(mat, expected_mat)

    @pytest.mark.unit
    def test_controlled_decomp_with_work_wire_not_applicable(self):
        """Tests that the controlled_decomp_with_work_wire is not applicable sometimes."""

        op = qp.ctrl(DummyHadamard(wires=0), control=[1], control_values=[0], work_wires=[3])
        assert not ctrl_single_work_wire.is_applicable(**op.resource_params)

        op = qp.ctrl(DummyHadamard(wires=0), control=[1, 2])
        assert not ctrl_single_work_wire.is_applicable(**op.resource_params)

    @pytest.mark.unit
    def test_decompose_to_controlled_qubit_unitary(self):
        """Tests the decomposition to controlled qubit unitary"""

        class CustomRot(LegacyOperator):

            @staticmethod
            def compute_matrix(*params):
                return qp.Rot.compute_matrix(*params)

        op = qp.ctrl(CustomRot(0.1, 0.2, 0.3, wires=0), control=[1, 2, 3], work_wires=[4, 5])
        tape = decomp_rule_to_tape(op, controlled_to_unitary_legacy)

        assert tape.operations == [
            qp.ControlledQubitUnitary(
                qp.Rot.compute_matrix(0.1, 0.2, 0.3), wires=[1, 2, 3, 0], work_wires=[4, 5]
            )
        ]
        assert controlled_to_unitary_legacy.compute_resources(**op.resource_params) == Resources(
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
