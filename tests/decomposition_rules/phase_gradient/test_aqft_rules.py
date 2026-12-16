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
"""Tests for ``qp.decomposition_rules.make_aqft_to_phase_gradient_decomp``."""

import pytest
from phase_gradient_helpers import assert_decomp_realizes_op

import pennylane2 as qp
from pennylane2.decomposition_rules.phase_gradient import make_aqft_to_phase_gradient_decomp
from pennylane2.testing import assert_valid_decomp_rule

CASES = [(n, order) for n in range(1, 7) for order in range(n)]


def _num_registers(n_wires, order):
    """Smallest numbers of phase gradient and work wires that the rule requires."""
    num_phases = min(n_wires - 1, order)
    num_bits = max(num_phases - 2, 0)
    num_phase_grad = num_bits + 3 if num_bits else 0
    num_work = max(2 * num_bits, int(num_phases >= 2))
    return num_phase_grad, num_work


def _rule_and_op(n_wires, order):
    """An AQFT on the wires ``0, ..., n_wires - 1`` and a rule with the smallest registers that it
    requires, placed on the wires ``100, 101, ...``."""
    num_phase_grad, num_work = _num_registers(n_wires, order)
    phase_grad_wires = list(range(100, 100 + num_phase_grad))
    work_wires = list(range(100 + num_phase_grad, 100 + num_phase_grad + num_work))
    rule = make_aqft_to_phase_gradient_decomp(phase_grad_wires, work_wires)
    return rule, qp.AQFT(order=order, wires=range(n_wires)), phase_grad_wires


@pytest.mark.usefixtures("enable_and_disable_capture")
@pytest.mark.parametrize("n_wires, order", CASES)
def test_valid_decomp(n_wires, order):
    """Test that the rule is applicable with the smallest registers it requires, and that its
    resources match the decomposition, with capture both disabled and enabled."""
    rule, op, _ = _rule_and_op(n_wires, order)
    assert rule.is_applicable(**op.arguments)
    assert_valid_decomp_rule(op, rule, check_matrix=False)


@pytest.mark.parametrize("n_wires, order", [c for c in CASES if c[0] <= 5])
def test_realizes_aqft(n_wires, order, seed):
    """Test that the rule realizes the AQFT if a phase gradient state is prepared, and returns the
    work wires to zero."""
    rule, op, phase_grad_wires = _rule_and_op(n_wires, order)
    tape = qp.testing.decomp_rule_to_tape(op, rule)
    assert_decomp_realizes_op(op, tape, phase_grad_wires, seed)


@pytest.mark.parametrize("n_wires, order", [(3, 2), (4, 3), (6, 4), (6, 5)])
@pytest.mark.parametrize("register", ["phase_grad", "work"])
def test_condition(n_wires, order, register):
    """Test that the rule is not applicable if one of its registers is a wire too short."""
    num_phase_grad, num_work = _num_registers(n_wires, order)
    if register == "phase_grad":
        if num_phase_grad == 0:
            pytest.skip("No phase gradient wires are required.")
        num_phase_grad -= 1
    else:
        num_work -= 1
    rule = make_aqft_to_phase_gradient_decomp(
        list(range(100, 100 + num_phase_grad)), list(range(200, 200 + num_work))
    )
    assert not rule.is_applicable(**qp.AQFT(order=order, wires=range(n_wires)).arguments)


def test_no_controlled_phase_shifts():
    """Test that the rule is picked as a fixed decomposition and replaces all controlled phase
    shifts of the AQFT by Clifford+T gates and elbows."""
    rule, op, _ = _rule_and_op(6, 4)
    gate_set = {
        "Hadamard",
        "SWAP",
        "CNOT",
        "T",
        "Adjoint(T)",
        "S",
        "TemporaryAND",
        "Adjoint(TemporaryAND)",
    }

    # pylint: disable-next=protected-access
    @qp.transforms._tape_decompose(gate_set=gate_set, fixed_decomps={qp.AQFT: rule})
    @qp.qnode(qp.device("null.qubit"))
    def circuit():
        qp.apply(op)
        return qp.state()

    tape = qp.workflow.construct_tape(circuit)()
    assert {o.name for o in tape.operations} <= gate_set


def test_decomp_has_name():
    """Test that the rule has a name."""
    rule, _, _ = _rule_and_op(4, 2)
    assert rule.name == "phase_gradient"
