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
"""Tests that a device gives the same output as the default device."""

import numpy as np
import pytest
from flaky import flaky

import pennylane2 as qp
from pennylane2.templates.layers import RandomLayers

from .conftest import get_legacy_capabilities

pytestmark = pytest.mark.skip_unsupported


@flaky(max_runs=10)
class TestComparison:
    """Test that a device different to default.qubit gives the same result"""

    def test_hermitian_expectation(self, device, tol, shots):
        """Test that arbitrary multi-mode Hermitian expectation values are correct"""
        n_wires = 2
        dev = device(n_wires)
        dev_def = qp.device("default.qubit")

        if shots:
            pytest.skip("Device is in non-analytical mode.")

        if dev.name == "default.qubit":
            pytest.skip("Device is default.qubit.")

        jnp = pytest.importorskip("jax.numpy")
        theta = jnp.array(0.432)
        phi = jnp.array(0.123)
        A_ = np.array(
            [
                [-6, 2 + 1j, -3, -5 + 2j],
                [2 - 1j, 0, 2 - 1j, -5 + 4j],
                [-3, 2 + 1j, 0, -4 + 3j],
                [-5 - 2j, -5 - 4j, -4 - 3j, -6],
            ],
        )

        def circuit(theta, phi):
            qp.RX(theta, wires=[0])
            qp.RX(phi, wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.Hermitian(A_, wires=[0, 1]))

        qnode_def = qp.QNode(circuit, dev_def, shots=shots)
        qnode = qp.QNode(circuit, dev, shots=shots)

        grad_def = qp.grad(qnode_def, argnums=[0, 1])
        grad = qp.grad(qnode, argnums=[0, 1])

        def workload():
            return (
                qnode(theta, phi),
                qnode_def(theta, phi),
                grad(theta, phi),
                grad_def(theta, phi),
            )

        qnode_res, qnode_def_res, grad_res, grad_def_res = workload()

        assert np.allclose(qnode_res, qnode_def_res, atol=tol)
        assert np.allclose(grad_res, grad_def_res, atol=tol)

    @pytest.mark.parametrize(
        "state",
        [
            [0, 0],
            [0, 1],
            [1, 0],
            [1, 1],
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
            np.array([1, 1, 0, 0]) / np.sqrt(2),
            np.array([0, 1, 0, 1]) / np.sqrt(2),
            np.array([1, 1, 1, 0]) / np.sqrt(3),
            np.array([1, 1, 1, 1]) / 2,
        ],
    )
    def test_projector_expectation(self, device, state, tol, shots):
        """Test that arbitrary multi-mode Projector expectation values are correct"""
        n_wires = 2
        dev = device(n_wires)
        dev_def = qp.device("default.qubit", wires=n_wires)

        if shots:
            pytest.skip("Device is in non-analytical mode.")

        if isinstance(dev, qp.devices.LegacyDevice) and "Projector" not in dev.observables:
            pytest.skip("Device does not support the Projector observable.")

        if dev.name == "default.qubit":
            pytest.skip("Device is default.qubit.")

        jnp = pytest.importorskip("jax.numpy")
        theta = jnp.array(0.432)
        phi = jnp.array(0.123)

        def circuit(theta, phi, state):
            qp.RX(theta, wires=[0])
            qp.RX(phi, wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.Projector(state, wires=[0, 1]))

        qnode_def = qp.QNode(circuit, dev_def, shots=shots)
        qnode = qp.QNode(circuit, dev, shots=shots)

        grad_def = qp.grad(qnode_def, argnums=[0, 1])
        grad = qp.grad(qnode, argnums=[0, 1])

        def workload():
            return (
                qnode(theta, phi, state),
                qnode_def(theta, phi, state),
                grad(theta, phi, state),
                grad_def(theta, phi, state),
            )

        qnode_res, qnode_def_res, grad_res, grad_def_res = workload()

        assert np.allclose(qnode_res, qnode_def_res, atol=tol)
        assert np.allclose(grad_res, grad_def_res, atol=tol)

    def test_pauliz_expectation_analytic(self, device, tol, shots):
        """Test that the tensor product of PauliZ expectation value is correct"""
        n_wires = 2
        dev = device(n_wires)
        dev_def = qp.device("default.qubit", wires=n_wires)

        if dev.name == dev_def.name:
            pytest.skip("Device is default.qubit.")

        supports_tensor = isinstance(dev, qp.devices.Device) or get_legacy_capabilities(dev).get(
            "supports_tensor_observables", False
        )

        if not supports_tensor:
            pytest.skip("Device does not support tensor observables.")

        if shots:
            pytest.skip("Device is in non-analytical mode.")

        jnp = pytest.importorskip("jax.numpy")
        theta = jnp.array(0.432)
        phi = jnp.array(0.123)

        def circuit(theta, phi):
            qp.RX(theta, wires=[0])
            qp.RX(phi, wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.Z(0) @ qp.Z(1))

        qnode_def = qp.QNode(circuit, dev_def, shots=shots)
        qnode = qp.QNode(circuit, dev, shots=shots)

        grad_def = qp.grad(qnode_def, argnums=[0, 1])
        grad = qp.grad(qnode, argnums=[0, 1])

        assert np.allclose(qnode(theta, phi), qnode_def(theta, phi), atol=tol)
        assert np.allclose(grad(theta, phi), grad_def(theta, phi), atol=tol)

    @pytest.mark.parametrize("ret", ["expval", "var"])
    def test_random_circuit(self, device, tol, ret, shots):
        """Compare the result of a random circuit to default.qubit"""
        n_wires = 2
        dev = device(n_wires)
        dev_def = qp.device("default.qubit", wires=n_wires)

        if dev.name == dev_def.name:
            pytest.skip("Device is default.qubit.")

        supports_tensor = isinstance(dev, qp.devices.Device) or get_legacy_capabilities(dev).get(
            "supports_tensor_observables", False
        )

        if not supports_tensor:
            pytest.skip("Device does not support tensor observables.")

        if shots:
            pytest.skip("Device is in non-analytical mode.")

        jnp = pytest.importorskip("jax.numpy")
        n_layers = np.random.randint(1, 5)
        weights = jnp.asarray(2 * np.pi * np.random.rand(n_layers, 1))

        ret_type = getattr(qp, ret)

        def circuit(weights):
            RandomLayers(weights, wires=range(n_wires))
            return ret_type(qp.Z(0) @ qp.X(1))

        qnode_def = qp.QNode(circuit, dev_def, shots=shots)
        qnode = qp.QNode(circuit, dev, shots=shots)

        grad_def = qp.grad(qnode_def, argnums=0)
        grad = qp.grad(qnode, argnums=0)

        assert np.allclose(qnode(weights), qnode_def(weights), atol=tol)
        assert np.allclose(grad(weights), grad_def(weights), atol=tol)

    def test_four_qubit_random_circuit(self, device, tol, shots):
        """Compare a four-qubit random circuit with lots of different gates to default.qubit"""
        n_wires = 4
        dev = device(n_wires)
        dev_def = qp.device("default.qubit")

        if dev.name == dev_def.name:
            pytest.skip("Device is default.qubit.")

        if shots:
            pytest.skip("Device is in non-analytical mode.")

        gates = [
            qp.X(0),
            qp.Y(1),
            qp.Z(2),
            qp.S(wires=3),
            qp.T(wires=0),
            qp.RX(2.3, wires=1),
            qp.RY(1.3, wires=2),
            qp.RZ(3.3, wires=3),
            qp.Hadamard(wires=0),
            qp.Rot(0.1, 0.2, 0.3, wires=1),
            qp.CRot(0.1, 0.2, 0.3, wires=[2, 3]),
            qp.Toffoli(wires=[0, 1, 2]),
            qp.SWAP(wires=[1, 2]),
            qp.CSWAP(wires=[1, 2, 3]),
            qp.U1(1.0, wires=0),
            qp.U2(1.0, 2.0, wires=2),
            qp.U3(1.0, 2.0, 3.0, wires=3),
            qp.CRX(0.1, wires=[1, 2]),
            qp.CRY(0.2, wires=[2, 3]),
            qp.CRZ(0.3, wires=[3, 1]),
        ]

        layers = 3
        # Avoid seed 1967 until https://github.com/Qiskit/qiskit/issues/15278 is fixed.
        rng = np.random.default_rng(1968)
        gates_per_layers = [rng.permutation(gates) for _ in range(layers)]

        def circuit():
            """4-qubit circuit with layers of randomly selected gates and random connections for
            multi-qubit gates."""
            for gates in gates_per_layers:
                for gate in gates:
                    qp.apply(gate)
            return qp.expval(qp.Z(0))

        qnode_def = qp.QNode(circuit, dev_def, shots=shots)
        qnode = qp.QNode(circuit, dev, shots=shots)

        assert np.allclose(qnode(), qnode_def(), atol=tol)
