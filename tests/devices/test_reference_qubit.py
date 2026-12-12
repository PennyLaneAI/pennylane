# Copyright 2018-2025 Xanadu Quantum Technologies Inc.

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
Unit tests for reference qubit.
"""

import numpy as np
import pytest

import pennylane2 as qp


@pytest.mark.parametrize(
    "interface",
    (
        pytest.param("autograd", marks=pytest.mark.autograd),
        pytest.param("jax", marks=pytest.mark.jax),
        pytest.param("torch", marks=pytest.mark.torch),
    ),
)
def test_error_on_non_numpy_data(interface):
    """Test that an error is thrown in the interface data is not numpy."""

    x = qp.math.asarray(0.5, like=interface)
    tape = qp.tape.QuantumScript([qp.RX(x, 0)], [qp.expval(qp.Z(0))])
    dev = qp.device("reference.qubit", wires=1)

    with pytest.raises(ValueError, match="Reference qubit can only work with numpy data."):
        dev.execute(tape)


@pytest.mark.parametrize("shots", (None, 100))
def test_hermitian_observable_raises(shots):
    """Test that an observable requiring diagonalizing gates is rejected in preprocessing."""
    x_matrix = qp.X.compute_matrix()
    dev = qp.device("reference.qubit", wires=1)

    @qp.qnode(dev)
    def circuit():
        qp.Hadamard(0)
        obs = qp.Hermitian(x_matrix, wires=0)
        return qp.expval(obs), qp.var(obs)

    circuit = qp.set_shots(circuit, shots=shots)

    with pytest.raises(qp.exceptions.DeviceError, match="not supported on reference.qubit"):
        circuit()


def test_hermitian_x_matches_default_qubit():
    """Test that default.qubit returns the expected result for Hermitian(X), unlike the
    unsupported reference.qubit case."""
    x_matrix = qp.X.compute_matrix()

    @qp.qnode(qp.device("default.qubit", wires=1))
    def circuit():
        qp.Hadamard(0)
        obs = qp.Hermitian(x_matrix, wires=0)
        return qp.expval(obs), qp.var(obs)

    assert np.allclose(circuit(), (1.0, 0.0))


@pytest.mark.parametrize("obs", (qp.X(0), qp.Z(0)))
def test_native_pauli_observables_supported(obs):
    """Test that native Pauli observables are still supported by reference.qubit."""

    @qp.qnode(qp.device("reference.qubit", wires=1))
    def circuit():
        qp.Hadamard(0)
        return qp.expval(obs), qp.var(obs)

    expected = (1.0, 0.0) if isinstance(obs, qp.X) else (0.0, 1.0)
    assert np.allclose(circuit(), expected)


def test_diagonal_projector_supported():
    """Test that an observable that is already diagonal in the computational basis is
    still supported by reference.qubit."""

    @qp.qnode(qp.device("reference.qubit", wires=1))
    def circuit():
        qp.Hadamard(0)
        return qp.expval(qp.Projector([0], wires=0))

    assert np.allclose(circuit(), 0.5)
