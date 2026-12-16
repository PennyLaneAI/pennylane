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

import numpy as np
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


def _rule_and_op(n_wires, order, extra=0):
    """An AQFT on the wires ``0, ..., n_wires - 1`` and a rule with the smallest registers that it
    requires, each extended by ``extra`` wires, placed on the wires ``100, 101, ...``."""
    num_phase_grad, num_work = (num + extra for num in _num_registers(n_wires, order))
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


@pytest.mark.parametrize("n_wires, order", [(3, 2), (4, 3), (5, 4)])
def test_realizes_aqft_longer_registers(n_wires, order, seed):
    """Test that the rule realizes the AQFT if its registers are longer than required."""
    rule, op, phase_grad_wires = _rule_and_op(n_wires, order, extra=2)
    assert rule.is_applicable(**op.arguments)
    tape = qp.testing.decomp_rule_to_tape(op, rule)
    assert_decomp_realizes_op(op, tape, phase_grad_wires, seed)


@pytest.mark.catalyst
def test_qjit(seed):
    """Test that, compiled with qjit, the rule realizes the AQFT on a random product state, up to a
    global phase, and returns all auxiliary wires to zero."""
    pytest.importorskip("catalyst")
    n_wires, order = 4, 3
    num_phase_grad, num_work = _num_registers(n_wires, order)
    # Catalyst requires the device wires to be 0, 1, ...
    phase_grad_wires = list(range(n_wires, n_wires + num_phase_grad))
    aux_wires = list(range(n_wires, n_wires + num_phase_grad + num_work))
    rule = make_aqft_to_phase_gradient_decomp(phase_grad_wires, aux_wires[num_phase_grad:])
    op = qp.AQFT(order=order, wires=range(n_wires))
    angles = np.random.default_rng(seed).uniform(0, 2 * np.pi, size=(n_wires, 2))
    gate_set = {"Toffoli", "CNOT", "X", "Z", "CZ", "Hadamard", "S", "Adjoint(S)", "T"}
    gate_set |= {"Adjoint(T)", "SWAP", "RY", "RZ", "GlobalPhase", "measure", "PauliMeasure"}

    def prepare():
        for wire, (theta, phi) in enumerate(angles):
            qp.RY(theta, wire)
            qp.RZ(phi, wire)

    with qp.decomposition.local_decomps():
        # Catalyst only accepts fixed decompositions that are registered for the operator
        qp.add_decomps(qp.AQFT, rule)

        @qp.qjit(seed=42)
        @qp.decompose(gate_set=gate_set, fixed_decomps={qp.AQFT: rule})
        @qp.qnode(qp.device("lightning.qubit", wires=op.wires + qp.wires.Wires(aux_wires)))
        def circuit():
            prepare()
            qp.PhaseGradientStatePrep(phase_grad_wires)
            qp.apply(op)
            qp.adjoint(qp.PhaseGradientStatePrep(phase_grad_wires))
            return qp.state()

        result = circuit()

    @qp.qnode(qp.device("default.qubit", wires=op.wires))
    def reference():
        prepare()
        qp.apply(op)
        return qp.state()

    expected = np.kron(reference(), np.eye(2 ** len(aux_wires), 1)[:, 0])
    # Under qjit, PhaseGradientStatePrep and its adjoint leave a global phase
    assert np.isclose(np.abs(np.vdot(expected, result)), 1)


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


def test_decomp_has_name():
    """Test that the rule has a name."""
    rule, _, _ = _rule_and_op(4, 2)
    assert rule.name == "phase_gradient"
