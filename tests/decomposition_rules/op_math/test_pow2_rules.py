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
"""Tests for the Operator2 power decomposition rules."""

import numpy as np
import pytest

import pennylane2 as qp
from pennylane2.decomposition import Resources, list_decomps
from pennylane2.decomposition.global_registry import _fix_decomp
from pennylane2.decomposition_rules.op_math.pow2 import (
    pow_flip_adjoint,
    pow_involutory,
    pow_merge_powers,
    pow_repeat_base,
    pow_scale_angle,
)
from pennylane2.ops.op_math.adjoint2 import _adjoint_abstract
from pennylane2.ops.op_math.pow import pow
from pennylane2.ops.op_math.pow2 import Pow2, _pow_abstract
from pennylane2.testing import decomp_rule_to_tape
from pennylane2.typing import Float, Wire
from tests.core.operator.operator2_utils import DynOp, OneWireDynOp
from tests.decomposition.conftest import to_resources


@pytest.mark.unit
class TestPowDecomposition:
    """Tests the decomposition rule defined for Pow."""

    def test_merge_powers2(self):
        """Test the decomposition rule for nested powers."""

        op = pow(pow(qp.S(0), 3), 2)
        tape = decomp_rule_to_tape(op, pow_merge_powers)

        assert tape.operations == [pow(qp.S(0), 6)]
        assert pow_merge_powers.compute_resources(**op.arguments) == to_resources(
            {qp.S(Wire[1]) ** 6: 1}
        )

    @pytest.mark.parametrize("base", [qp.S(0), OneWireDynOp(0.5, 0)])
    def test_repeat_pow_base2(self, base):
        """Integer powers can repeat the base even without a custom pow method."""
        op = pow(base, 3)
        rule = list_decomps(op).applicable_to(op)["repeat_base"]
        tape = decomp_rule_to_tape(op, rule)

        assert tape.operations == [base] * 3
        assert rule.compute_resources(**op.arguments) == to_resources({type(base): 3})

    @pytest.mark.capture
    def test_repeat_pow_base_capture2(self):
        """Tests that the general pow decomposition works with capture."""

        op = pow(qp.S(0), 3)

        tape = decomp_rule_to_tape(op, pow_repeat_base)
        assert tape.operations == [qp.S(0), qp.S(0), qp.S(0)]

    def test_non_integer_pow_not_applicable2(self):
        """Tests that is_applicable returns False when z isn't a positive integer."""

        op = pow(qp.S(0), 0.5)
        assert not pow_repeat_base.is_applicable(**op.arguments)
        op = pow(qp.S(0), -1)
        assert not pow_repeat_base.is_applicable(**op.arguments)

    @pytest.mark.parametrize(
        "base, rule",
        [(qp.pow(qp.X(0), 2), pow_merge_powers), (qp.adjoint(qp.X(0)), pow_flip_adjoint)],
    )
    def test_nested_fractional_power(self, base, rule):
        """A fractional outer power must preserve the chosen matrix root."""
        op = qp.pow(base, 0.5)
        assert not rule.is_applicable(**op.arguments)
        assert rule not in list_decomps(op)

    def test_flip_pow_adjoint2(self):
        """Tests the pow_flip_adjoint decomposition."""

        op = pow(qp.adjoint(DynOp(0.5, wires=[0, 1, 2])), 2)

        tape = decomp_rule_to_tape(op, pow_flip_adjoint)

        assert tape.operations == [qp.adjoint(pow(DynOp(0.5, wires=[0, 1, 2]), 2))]
        assert pow_flip_adjoint.compute_resources(**op.arguments) == Resources(
            {
                _adjoint_abstract(
                    Pow2(DynOp(0.5, wires=[0, 1, 2]), 2),
                ): 1
            }
        )

    def test_pow_involutory2(self):
        """Tests the pow_involutory decomposition."""

        op1 = pow(DynOp(0.5, wires=[0, 1, 2]), 1)
        op2 = pow(DynOp(0.5, wires=[0, 1, 2]), 2)
        op3 = pow(DynOp(0.6, wires=[0, 1, 2]), 3)
        op4 = pow(DynOp(0.6, wires=[0, 1, 2]), 4)
        op5 = pow(DynOp(0.7, wires=[0, 1, 2]), 4.5)

        with qp.queuing.AnnotatedQueue() as q:
            pow_involutory(**op1.arguments)
            pow_involutory(**op2.arguments)
            pow_involutory(**op3.arguments)
            pow_involutory(**op4.arguments)
            pow_involutory(**op5.arguments)

        assert q.queue == [
            DynOp(0.5, wires=[0, 1, 2]),
            DynOp(0.6, wires=[0, 1, 2]),
            pow(DynOp(0.7, wires=[0, 1, 2]), 0.5),
        ]
        assert pow_involutory.compute_resources(**op1.arguments) == Resources(
            {DynOp(Float, wires=Wire[3]): 1}
        )
        assert pow_involutory.compute_resources(**op3.arguments) == Resources(
            {DynOp(Float, wires=Wire[3]): 1}
        )
        assert pow_involutory.compute_resources(**op2.arguments) == Resources()
        assert pow_involutory.compute_resources(**op4.arguments) == Resources()
        assert pow_involutory.compute_resources(**op5.arguments) == Resources(
            {_pow_abstract(DynOp(Float, wires=Wire[3]), 0.5): 1}
        )

        assert not pow_involutory.is_applicable(DynOp(0.5, wires=[0, 1, 2]), z=0.5)

    def test_list_pow_decomps2(self):
        """Tests the rules listed by _list_pow_decomps for a Pow2, covering all branches."""

        # a fixed decomposition rule overrides everything else
        op = pow(DynOp(0.5, wires=0), 2)
        with qp.decomposition.local_decomps():
            _fix_decomp(op, pow_repeat_base)
            assert list(list_decomps(op)) == [pow_repeat_base]

        # nested powers list only the pow_merge_powers rule
        nested = pow(pow(qp.S(0), 3), 2)
        assert list(list_decomps(nested)) == [pow_merge_powers]

        # a power of an adjoint lists only the pow_flip_adjoint rule
        pow_adjoint = pow(qp.adjoint(DynOp(0.5, wires=0)), 2)
        assert list(list_decomps(pow_adjoint)) == [pow_flip_adjoint]

        # an integer power appends pow_repeat_base to the custom rules
        integer_pow = pow(DynOp(0.5, wires=0), 3)
        assert pow_repeat_base in list_decomps(integer_pow)

        # a non-integer power does not append pow_repeat_base
        fractional_pow = pow(DynOp(0.5, wires=0), 0.5)
        assert pow_repeat_base not in list_decomps(fractional_pow)


def test_pow_rotation2():
    """Tests the pow_scale_angle decomposition with an ``Operator2`` base."""

    op = pow(OneWireDynOp(0.3, wires=[0]), 2.5)
    assert isinstance(op, Pow2)

    tape = qp.testing.decomp_rule_to_tape(op, pow_scale_angle)

    assert tape.operations == [OneWireDynOp(0.3 * 2.5, wires=[0])]
    assert pow_scale_angle.compute_resources(**op.arguments) == Resources(
        {OneWireDynOp(Float, wires=Wire[1]): 1}
    )


@pytest.mark.catalyst
def test_qjit_generic_power_rule():
    """Catalyst can execute and estimate a symbolic T power via the generic registry."""

    @qp.qjit
    @qp.qnode(qp.device("lightning.qubit", wires=1))
    def circuit():
        qp.H(0)
        qp.pow(qp.T(0), 3)
        return qp.state()

    np.testing.assert_allclose(circuit(), np.array([1, np.exp(3j * np.pi / 4)]) / np.sqrt(2))
    counts = qp.estimate(circuit, target={qp.H, qp.T})().resources.quantum_operations
    assert counts == {"Hadamard": 1, "T": 3}
