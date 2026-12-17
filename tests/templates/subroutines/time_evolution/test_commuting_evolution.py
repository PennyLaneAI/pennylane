# Copyright 2018-2021 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Tests for the CommutingEvolution template.
"""

import numpy as np
import pytest
from scipy.linalg import expm

import pennylane2 as qp
from pennylane2.testing import assert_decomposable


@pytest.mark.usefixtures("enable_and_disable_capture")
def test_standard_validity():
    """Run standard tests of operation validity."""
    H = 2.0 * qp.PauliX(0) @ qp.PauliY(1) + 3.0 * qp.PauliY(0) @ qp.PauliZ(1)
    time = 0.5
    frequencies = (2, 4)
    shifts = (1, 0.5)
    op = qp.CommutingEvolution(H, time, frequencies=frequencies, shifts=shifts)
    qp.testing.assert_valid(op)


def test_adjoint():
    """Tests the CommutingEvolution.adjoint method provides the correct adjoint operation."""

    n_wires = 2
    dev = qp.device("default.qubit", wires=n_wires)

    obs = [qp.PauliX(0) @ qp.PauliY(1), qp.PauliY(0) @ qp.PauliX(1)]
    coeffs = [1, -1]
    hamiltonian = qp.Hamiltonian(coeffs, obs)
    frequencies = (2,)

    @qp.qnode(dev)
    def adjoint_evolution_circuit(time):
        for i in range(n_wires):
            qp.Hadamard(i)
        qp.adjoint(qp.CommutingEvolution)(hamiltonian, time, frequencies)
        return qp.expval(qp.PauliZ(1)), qp.state()

    @qp.qnode(dev)
    def evolution_circuit(time):
        for i in range(n_wires):
            qp.Hadamard(i)
        qp.CommutingEvolution(hamiltonian, time, frequencies)
        return qp.expval(qp.PauliZ(1)), qp.state()

    res1, state1 = evolution_circuit(0.13)
    res2, state2 = adjoint_evolution_circuit(-0.13)

    assert qp.math.allclose(res1, res2)
    assert qp.math.allclose(state1, state2)


def test_queuing():
    """Test that CommutingEvolution de-queues the input hamiltonian."""

    with qp.queuing.AnnotatedQueue() as q:
        H = qp.X(0) + qp.Y(1)
        op = qp.CommutingEvolution(H, 0.1, (2,))

    assert len(q.queue) == 1
    assert q.queue[0] is op


def test_decomposition_expand():
    """Test that the decomposition of CommutingEvolution is an ApproxTimeEvolution with one step."""

    hamiltonian = 0.5 * qp.PauliX(0) @ qp.PauliY(1)
    time = 2.345

    op = qp.CommutingEvolution(hamiltonian, time)

    decomp = op.decomposition()[0]

    assert isinstance(decomp, qp.ApproxTimeEvolution)
    assert qp.math.allclose(decomp.hyperparameters["hamiltonian"].data, hamiltonian.data)
    assert decomp.hyperparameters["n"] == 1

    tape = op.decomposition()
    assert len(tape) == 1
    assert isinstance(tape[0], qp.ApproxTimeEvolution)


DECOMP_PARAMS = [
    (qp.Hamiltonian([1, 1], [qp.PauliX(0), qp.PauliY(0)]), 0.5),
    (
        qp.Hamiltonian(
            [1, 1],
            [qp.PauliX(0) @ qp.PauliZ(1), qp.PauliX(0)],
        ),
        2,
    ),
]


@pytest.mark.usefixtures("enable_and_disable_capture")
@pytest.mark.parametrize(("hamiltonian", "time"), DECOMP_PARAMS)
def test_decomposition_new(hamiltonian, time):
    """Capture produces only the resource-declared ``ApproxTimeEvolution`` operation."""
    op = qp.CommutingEvolution(hamiltonian, time)
    assert_decomposable(op)


@pytest.mark.capture
def test_captured_decomposition_does_not_add_hamiltonian_to_tape():
    """The reconstructed Hamiltonian is consumed as an input, not collected separately."""
    hamiltonian = qp.Hamiltonian([1.0, 2.0], [qp.X(0), qp.Y(0)])

    rule = qp.list_decomps(qp.CommutingEvolution)["to_approx_time_evolution"]

    def decomposition(time):
        rule(time, wires=hamiltonian.wires, hamiltonian=hamiltonian)

    time = 0.5
    plxpr = qp.capture.make_plxpr(decomposition, autograph=False)(time)
    tape = qp.testing.plxpr_to_tape(plxpr.jaxpr, plxpr.consts, time)

    expected = qp.ApproxTimeEvolution(hamiltonian, time, 1)

    assert len(tape.operations) == 1
    qp.assert_equal(tape[0], expected)


def test_matrix():
    """Test that the matrix of commuting evolution is the same as exponentiating -1j * t the hamiltonian."""

    h = 2.34 * qp.PauliX(0)
    time = 0.234
    op = qp.CommutingEvolution(h, time)

    mat = qp.matrix(op)

    expected = expm(-1j * time * qp.matrix(h))

    assert qp.math.allclose(mat, expected)


def test_forward_execution():
    """Compare the foward execution to an exactly known result."""
    dev = qp.device("default.qubit", wires=2)

    H = qp.PauliX(0) @ qp.PauliY(1) - 1.0 * qp.PauliY(0) @ qp.PauliX(1)
    freq = (2, 4)

    @qp.qnode(dev, diff_method=None)
    def circuit(time):
        qp.PauliX(0)
        qp.CommutingEvolution(H, time, freq)
        return qp.expval(qp.PauliZ(0))

    t = 1.0
    res = circuit(t)
    expected = -np.cos(4)
    assert np.allclose(res, expected)


@pytest.mark.jax
def test_jax_jit():
    """Test that the template correctly compiles with JAX JIT."""
    import jax

    n_wires = 2
    dev = qp.device("default.qubit", wires=n_wires)

    coeffs = [1, -1]
    obs = [qp.X(0) @ qp.Y(1), qp.Y(0) @ qp.X(1)]
    hamiltonian = qp.ops.LinearCombination(coeffs, obs)
    frequencies = (2, 4)

    @qp.qnode(dev)
    def circuit(time):
        qp.X(0)
        qp.CommutingEvolution(hamiltonian, time, frequencies)
        return qp.expval(qp.Z(0))

    jit_circuit = jax.jit(circuit)

    assert qp.math.allclose(circuit(1), jit_circuit(1))


class TestInputs:  # pylint: disable=too-few-public-methods
    """Tests for input validation of `CommutingEvolution`."""

    def test_invalid_hamiltonian(self):
        """Tests TypeError is raised if `hamiltonian` does not have a pauli rep."""

        invalid_operator = qp.Hermitian(np.eye(2), 0)
        assert pytest.raises(TypeError, qp.CommutingEvolution, invalid_operator, 1)


class TestGradients:
    """Tests that correct gradients are obtained for `CommutingEvolution` when frequencies
    are specified."""

    @pytest.mark.unit
    def test_grad_method_and_recipe(self):
        """Tests that CommutingEvolution returns the correct grad method and recipe."""

        time = np.array(0.1)
        H = qp.Hamiltonian([0.5, 0.5], [qp.X(0), qp.Y(0)])
        op = qp.CommutingEvolution(H, time, frequencies=(2,))
        assert op.grad_method == "A"
        assert qp.math.allclose(
            op.grad_recipe[0], [[1.0, 1.0, 0.78539816], [-1.0, 1.0, -0.78539816]]
        )
        assert op.grad_recipe[1:] == (None, None)

    @pytest.mark.torch
    @pytest.mark.parametrize("use_sum", [False, True])
    def test_grad_method_is_none_when_trainable_hamiltonian(self, use_sum):
        """Tests that the grad method is None for a trainable Hamiltonian."""
        import torch

        if use_sum:
            H = qp.X(0) + torch.tensor(0.5, requires_grad=True) * qp.Y(0)
        else:
            H = qp.Hamiltonian(torch.tensor([0.5, 0.5], requires_grad=True), [qp.X(0), qp.Y(0)])

        time = torch.tensor(0.1, requires_grad=True)
        op = qp.CommutingEvolution(H, time, frequencies=(2,))
        assert op.grad_method is None
        assert op.grad_recipe == [None] * (len(H.data) + 1)

    @pytest.mark.jax
    def test_two_term_case(self):
        """Tests the parameter shift rules for `CommutingEvolution` equal the
        finite difference result for a two term shift rule case."""

        n_wires = 1
        dev = qp.device("default.qubit", wires=n_wires)

        hamiltonian = qp.Hamiltonian([1], [qp.PauliX(0)])
        frequencies = (2,)

        @qp.qnode(dev)
        def circuit(time):
            qp.PauliX(0)
            qp.CommutingEvolution(hamiltonian, time, frequencies)
            return qp.expval(qp.PauliZ(0))

        import jax.numpy as jnp

        x_vals = jnp.linspace(-np.pi, np.pi, num=10)

        finite_diff = qp.grad(circuit.update(diff_method="finite-diff"))
        param_shift = qp.grad(circuit.update(diff_method="parameter-shift"))
        grads_finite_diff = [finite_diff(x) for x in x_vals]
        grads_param_shift = [param_shift(x) for x in x_vals]

        assert all(np.isclose(grads_finite_diff, grads_param_shift, atol=1e-4))

    @pytest.mark.jax
    def test_four_term_case(self):
        """Tests the parameter shift rules for `CommutingEvolution` equal the
        finite difference result for a four term shift rule case."""

        n_wires = 2
        dev = qp.device("default.qubit", wires=n_wires)

        coeffs = [1, -1]
        obs = [qp.PauliX(0) @ qp.PauliY(1), qp.PauliY(0) @ qp.PauliX(1)]
        hamiltonian = qp.Hamiltonian(coeffs, obs)
        frequencies = (2, 4)

        @qp.qnode(dev)
        def circuit(time):
            qp.PauliX(0)
            qp.CommutingEvolution(hamiltonian, time, frequencies)
            return qp.expval(qp.PauliZ(0))

        import jax.numpy as jnp

        x_vals = jnp.linspace(-np.pi, np.pi, num=10)

        finite_diff = qp.grad(circuit.update(diff_method="finite-diff"))
        param_shift = qp.grad(circuit.update(diff_method="parameter-shift"))
        grads_finite_diff = [finite_diff(x) for x in x_vals]
        grads_param_shift = [param_shift(x) for x in x_vals]

        assert all(np.isclose(grads_finite_diff, grads_param_shift, atol=1e-4))

    @pytest.mark.jax
    def test_differentiable_hamiltonian(self):
        """Tests correct gradients are produced when the Hamiltonian is differentiable."""

        n_wires = 2
        dev = qp.device("default.qubit", wires=n_wires)
        obs = [qp.PauliX(0) @ qp.PauliY(1), qp.PauliY(0) @ qp.PauliX(1)]
        import jax.numpy as jnp

        diff_coeffs = jnp.array([1.0, -1.0])
        frequencies = (2, 4)

        def parametrized_hamiltonian(coeffs):
            return qp.Hamiltonian(coeffs, obs)

        from pennylane2.transforms import _tape_decompose

        @_tape_decompose(gate_set={qp.PauliX, qp.PauliRot})
        @qp.qnode(dev)
        def circuit(time, coeffs):
            qp.PauliX(0)
            qp.CommutingEvolution(parametrized_hamiltonian(coeffs), time, frequencies)
            return qp.expval(qp.PauliZ(0))

        x_vals = jnp.linspace(-np.pi, np.pi, num=10)

        finite_diff = qp.grad(circuit.update(diff_method="finite-diff"), argnums=(0, 1))
        param_shift = qp.grad(circuit.update(diff_method="parameter-shift"), argnums=(0, 1))
        grads_finite_diff = [np.hstack(finite_diff(x, diff_coeffs)) for x in x_vals]
        grads_param_shift = [np.hstack(param_shift(x, diff_coeffs)) for x in x_vals]

        assert np.isclose(grads_finite_diff, grads_param_shift, atol=1e-6).all()
