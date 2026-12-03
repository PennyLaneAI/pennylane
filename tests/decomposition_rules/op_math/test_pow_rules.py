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
"""Tests for the legacy power decomposition rules."""

# pylint: disable=too-few-public-methods

import pytest

import pennylane2 as qp
from pennylane2.decomposition.resources import (
    Resources,
    adjoint_resource_rep,
    pow_resource_rep,
    resource_rep,
)
from pennylane2.decomposition_rules.op_math.pow import pow_flip_adjoint as pow_flip_adjoint_legacy
from pennylane2.decomposition_rules.op_math.pow import pow_involutory as pow_involutory_legacy
from pennylane2.decomposition_rules.op_math.pow import pow_merge_powers as pow_merge_powers_legacy
from pennylane2.decomposition_rules.op_math.pow import pow_repeat_base as pow_repeat_base_legacy
from pennylane2.decomposition_rules.op_math.pow import pow_scale_angle
from pennylane2.testing import decomp_rule_to_tape
from tests.decomposition.conftest import to_resources


class CustomOp(qp.operation.LegacyOperator):
    resource_keys = {"key"}

    @property
    def resource_params(self):
        return {"key": 0}


class DummyHadamard(qp.operation.LegacyOperator):
    resource_keys = set({})
    num_wires = 1


@pytest.mark.unit
class TestPowDecomposition:
    """Tests the decomposition rule defined for Pow."""

    def test_merge_powers(self):
        """Test the decomposition rule for nested powers."""

        op = qp.pow(qp.pow(DummyHadamard(0), 3), 2)
        tape = decomp_rule_to_tape(op, pow_merge_powers_legacy)

        assert tape.operations == [qp.pow(DummyHadamard(0), 6)]
        assert pow_merge_powers_legacy.compute_resources(**op.resource_params) == to_resources(
            {pow_resource_rep(DummyHadamard, {}, 6): 1}
        )

    def test_repeat_pow_base(self):
        """Tests repeating the same op z number of times."""

        op = qp.pow(DummyHadamard(0), 3)
        tape = decomp_rule_to_tape(op, pow_repeat_base_legacy)

        assert tape.operations == [DummyHadamard(0), DummyHadamard(0), DummyHadamard(0)]
        assert pow_repeat_base_legacy.compute_resources(**op.resource_params) == to_resources(
            {DummyHadamard: 3}
        )

    @pytest.mark.capture
    def test_repeat_pow_base_capture(self):
        """Tests that the general pow decomposition works with capture."""

        from pennylane2.tape.plxpr_conversion import CollectOpsandMeas

        op = qp.pow(qp.H(0), 3)

        def circuit():
            pow_repeat_base_legacy(*op.parameters, wires=op.wires, **op.hyperparameters)

        plxpr = qp.capture.make_plxpr(circuit)()
        collector = CollectOpsandMeas()
        collector.eval(plxpr.jaxpr, plxpr.consts)
        assert collector.state["ops"] == [qp.H(0), qp.H(0), qp.H(0)]

    def test_non_integer_pow_not_applicable(self):
        """Tests that is_applicable returns False when z isn't a positive integer."""

        op = qp.pow(DummyHadamard(0), 0.5)
        assert not pow_repeat_base_legacy.is_applicable(**op.resource_params)
        op = qp.pow(DummyHadamard(0), -1)
        assert not pow_repeat_base_legacy.is_applicable(**op.resource_params)

    def test_flip_pow_adjoint(self):
        """Tests the pow_flip_adjoint decomposition."""

        op = qp.pow(qp.adjoint(CustomOp(0.5, wires=[0, 1, 2])), 2)

        tape = decomp_rule_to_tape(op, pow_flip_adjoint_legacy)

        assert tape.operations == [qp.adjoint(qp.pow(CustomOp(0.5, wires=[0, 1, 2]), 2))]
        assert pow_flip_adjoint_legacy.compute_resources(**op.resource_params) == Resources(
            {
                adjoint_resource_rep(
                    qp.ops.Pow,
                    {"base_class": CustomOp, "base_params": {"key": 0}, "z": 2},
                ): 1
            }
        )

    def test_pow_involutory(self):
        """Tests the pow_involutory decomposition."""

        op1 = qp.pow(CustomOp(wires=[0, 1, 2]), 1)
        op2 = qp.pow(CustomOp(wires=[0, 1, 2]), 2)
        op3 = qp.pow(CustomOp(wires=[0, 1, 2]), 3)
        op4 = qp.pow(CustomOp(wires=[0, 1, 2]), 4)
        op5 = qp.pow(CustomOp(wires=[0, 1, 2]), 4.5)

        with qp.queuing.AnnotatedQueue() as q:
            pow_involutory_legacy(*op1.parameters, wires=op1.wires, **op1.hyperparameters)
            pow_involutory_legacy(*op2.parameters, wires=op2.wires, **op2.hyperparameters)
            pow_involutory_legacy(*op3.parameters, wires=op3.wires, **op3.hyperparameters)
            pow_involutory_legacy(*op4.parameters, wires=op4.wires, **op4.hyperparameters)
            pow_involutory_legacy(*op5.parameters, wires=op5.wires, **op5.hyperparameters)

        assert q.queue == [
            CustomOp(wires=[0, 1, 2]),
            CustomOp(wires=[0, 1, 2]),
            qp.pow(CustomOp(wires=[0, 1, 2]), 0.5),
        ]
        assert pow_involutory_legacy.compute_resources(**op1.resource_params) == Resources(
            {resource_rep(CustomOp, key=0): 1}
        )
        assert pow_involutory_legacy.compute_resources(**op3.resource_params) == Resources(
            {resource_rep(CustomOp, key=0): 1}
        )
        assert pow_involutory_legacy.compute_resources(**op2.resource_params) == Resources()
        assert pow_involutory_legacy.compute_resources(**op4.resource_params) == Resources()
        assert pow_involutory_legacy.compute_resources(**op5.resource_params) == Resources(
            {pow_resource_rep(CustomOp, {"key": 0}, 0.5): 1}
        )

        assert not pow_involutory_legacy.is_applicable(CustomOp, {}, z=0.5)

    def test_pow_rotations(self):
        """Tests the pow_rotations decomposition."""

        op = qp.pow(CustomOp(0.3, wires=[0, 1, 2]), 2.5)
        tape = decomp_rule_to_tape(op, pow_scale_angle)

        assert tape.operations == [CustomOp(0.3 * 2.5, wires=[0, 1, 2])]
        assert pow_scale_angle.compute_resources(**op.resource_params) == Resources(
            {resource_rep(CustomOp, key=0): 1}
        )
