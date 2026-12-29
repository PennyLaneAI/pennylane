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
Tests for the IQPEmbedding template.
"""

import numpy as np
import pytest
from helpers.decomposition_helpers import first_applicable_decomposition

import pennylane2 as qp
from pennylane2.testing import assert_decomposable
from pennylane2.typing import Wire


@pytest.mark.usefixtures("enable_and_disable_capture")
def test_standard_validity():
    """Check the operation using the assert_valid function."""
    features = (0.0, 1.0, 2.0)

    op = qp.IQPEmbedding(features, wires=(0, 1, 2))
    qp.testing.assert_valid(op, skip_differentiation=True)


class TestDecomposition:
    """Tests that the template defines the correct decomposition."""

    QUEUES = [
        (2, ["Hadamard", "RZ", "Hadamard", "RZ", "MultiRZ"], [[0], [0], [1], [1], [0, 1]]),
        (
            3,
            ["Hadamard", "RZ", "Hadamard", "RZ", "Hadamard", "RZ", "MultiRZ", "MultiRZ", "MultiRZ"],
            [[0], [0], [1], [1], [2], [2], [0, 1], [0, 2], [1, 2]],
        ),
    ]

    @pytest.mark.parametrize("n_wires, expected_names, expected_wires", QUEUES)
    def test_expansion(self, n_wires, expected_names, expected_wires):
        """Checks the queue for the default settings."""

        features = list(range(n_wires))

        op = qp.IQPEmbedding(features, wires=range(n_wires))
        gates = first_applicable_decomposition(op)
        assert [gate.name for gate in gates] == expected_names
        assert [gate.wires.tolist() for gate in gates] == expected_wires
        assert [gate.data[0] for gate in gates if gate.name == "RZ"] == features

    @pytest.mark.parametrize("n_repeats", [1, 2])
    @pytest.mark.parametrize("n_wires, expected_names, expected_wires", QUEUES)
    def test_expansion_broadcasted(self, n_wires, expected_names, expected_wires, n_repeats):
        """Every layer uses the same batch of single-wire and pairwise angles."""
        features = np.arange(n_wires * 3).reshape((3, n_wires))
        op = qp.IQPEmbedding(features, wires=range(n_wires), n_repeats=n_repeats)
        assert op.batch_size == 3
        gates = first_applicable_decomposition(op)
        assert [gate.name for gate in gates] == expected_names * n_repeats
        assert [gate.wires.tolist() for gate in gates] == expected_wires * n_repeats
        for gate in gates:
            if gate.name in ("RZ", "MultiRZ"):
                assert gate.batch_size == 3
                expected = np.prod(features[:, gate.wires.tolist()], axis=1)
                assert np.allclose(gate.data[0], expected)

    def test_repeat(self):
        """Checks the queue for repetition of the template."""

        features = list(range(3))

        _, names, wires = self.QUEUES[1]
        op = qp.IQPEmbedding(features, wires=range(3), n_repeats=2)
        gates = first_applicable_decomposition(op)
        assert [gate.name for gate in gates] == names * 2
        assert [gate.wires.tolist() for gate in gates] == wires * 2

    def test_custom_pattern(self):
        """Checks the queue for custom pattern for the entanglers."""

        features = list(range(3))
        pattern = [[0, 2], [0, 1]]
        expected_names = ["Hadamard", "RZ"] * 3 + ["MultiRZ"] * len(pattern)
        expected_wires = [[0], [0], [1], [1], [2], [2], *pattern]
        op = qp.IQPEmbedding(features, wires=range(3), pattern=pattern)
        gates = first_applicable_decomposition(op)
        assert [gate.name for gate in gates] == expected_names
        assert [gate.wires.tolist() for gate in gates] == expected_wires

    def test_map_wires_preserves_pattern_indices(self):
        """Pattern stores indices into wires, so map_wires remaps wires only."""

        op = qp.IQPEmbedding([1.0, 2.0, 3.0], wires=[0, 1, 2], pattern=[[0, 2], [1, 2]])
        mapped = op.map_wires({0: 7, 1: 5, 2: 6})

        assert mapped.wires.labels == (7, 5, 6)
        assert qp.math.allclose(mapped.arguments["pattern"], ((0, 2), (1, 2)))

        tape = qp.tape.QuantumScript(first_applicable_decomposition(mapped))
        multi_rz_wires = [gate.wires.labels for gate in tape.operations if gate.name == "MultiRZ"]
        assert multi_rz_wires == [(7, 6), (5, 6)]

    def test_custom_pattern_uses_indices_into_wires(self):
        """A custom pattern addresses positions in wires, not wire labels."""

        op = qp.IQPEmbedding([1.0, 2.0, 3.0], wires=[7, 5, 6], pattern=[[0, 2]])
        tape = qp.tape.QuantumScript(first_applicable_decomposition(op))
        multi_rz_wires = [gate.wires.labels for gate in tape.operations if gate.name == "MultiRZ"]
        assert multi_rz_wires == [(7, 6)]

    DECOMP_PARAMS = [
        ([1.0, 2.0], [1, 2], 2, [[0, 1], [0, 1]]),
        ([1.0, 2.0, 3.0, 4.0], [1, 2, 3, 4], 3, [[1, 0], [0, 1]]),
        pytest.param(
            [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0]],
            [1, 2, 3],
            4,
            [[1, 0], [0, 2]],
            marks=pytest.mark.pl2do(reason="PL 2.0: Parameter broadcasting will be re-visited."),
        ),
    ]

    @pytest.mark.usefixtures("enable_and_disable_capture")
    @pytest.mark.parametrize(("features", "wires", "num_repeats", "pattern"), DECOMP_PARAMS)
    def test_decomposition_new(self, features, wires, num_repeats, pattern):
        op = qp.IQPEmbedding(features, wires, n_repeats=num_repeats, pattern=pattern)

        assert_decomposable(op)


class TestInputs:
    """Test inputs and pre-processing."""

    @pytest.mark.parametrize(
        "features", [[1.0, 2.0], [1.0, 2.0, 3.0, 4.0], [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]]
    )
    def test_exception_wrong_number_of_features(self, features):
        """Verifies that an exception is raised if 'features' has the wrong trailing dimension."""

        dev = qp.device("default.qubit", wires=3)

        @qp.qnode(dev)
        def circuit(f=None):
            qp.IQPEmbedding(features=f, wires=range(3))
            return [qp.expval(qp.PauliZ(w)) for w in range(3)]

        with pytest.raises(ValueError, match="Features must be of length"):
            circuit(f=features)

    @pytest.mark.parametrize("shape", [(2, 3, 4), ()])
    def test_exception_wrong_ndim(self, shape):
        """Verifies that an exception is raised if 'features' has the wrong number of dimensions."""

        dev = qp.device("default.qubit", wires=3)

        @qp.qnode(dev)
        def circuit(f=None):
            qp.IQPEmbedding(features=f, wires=range(3))
            return [qp.expval(qp.PauliZ(w)) for w in range(3)]

        features = np.ones(shape)

        with pytest.raises(ValueError, match="Features must be a one-dimensional"):
            circuit(f=features)

    @pytest.mark.parametrize("wires", [Wire[3], [7, 5, 6]])
    def test_default_pattern_is_indices(self, wires):
        """Default pattern is all pairs of indices into wires."""

        op = qp.IQPEmbedding([1.0, 2.0, 3.0], wires=wires)
        assert qp.math.allclose(op.arguments["pattern"], ((0, 1), (0, 2), (1, 2)))

    def test_bind_new_parameters_updates_features_and_pattern(self):
        """Dynamic features and pattern can be rebound even though wires sits between them."""

        op = qp.IQPEmbedding([1.0, 2.0, 3.0], wires=[0, 1, 2], pattern=[[0, 2]])
        new = qp.ops.functions.bind_new_parameters(
            op, ([0.0, 0.0, 0.0], np.array([[0, 1], [1, 2]]))
        )
        assert qp.math.allclose(new.arguments["features"], [0.0, 0.0, 0.0])
        assert qp.math.allclose(new.arguments["pattern"], [[0, 1], [1, 2]])
        assert new.wires.labels == (0, 1, 2)


def circuit_template(features):
    qp.IQPEmbedding(features, range(2))
    return qp.expval(qp.PauliZ(0))


def circuit_decomposed_lists(features):
    qp.Hadamard(wires=0)
    qp.RZ(features[0], wires=0)
    qp.Hadamard(wires=1)
    qp.RZ(features[1], wires=1)
    qp.MultiRZ(features[0] * features[1], wires=[0, 1])
    return qp.expval(qp.PauliZ(0))


def circuit_decomposed(features):
    qp.Hadamard(wires=0)
    qp.RZ(features[..., 0], wires=0)
    qp.Hadamard(wires=1)
    qp.RZ(features[..., 1], wires=1)
    qp.MultiRZ(features[..., 0] * features[..., 1], wires=[0, 1])
    return qp.expval(qp.PauliZ(0))


class TestInterfaces:
    """Tests that the template is compatible with all interfaces, including the computation
    of gradients."""

    @pytest.mark.parametrize(
        "features",
        [[0.1, -1.3], [np.array([0.5, 2.0]), np.array([1.2, 0.6]), np.array([-0.7, 0.3])]],
    )
    def test_list_and_tuples(self, tol, features):
        """Tests common iterables as inputs."""

        dev = qp.device("default.qubit", wires=2)

        circuit = qp.QNode(circuit_template, dev)
        res = circuit(features)
        if isinstance(features[0], np.ndarray):
            circuit2 = qp.QNode(circuit_decomposed, dev)
            features = np.array(features)  # circuit_decomposed does not work with broadcasting
        else:
            circuit2 = qp.QNode(circuit_decomposed_lists, dev)

        res2 = circuit2(features)
        assert qp.math.allclose(res, res2, atol=tol, rtol=0)

        res = circuit(tuple(features))
        assert qp.math.allclose(res, res2, atol=tol, rtol=0)

    @pytest.mark.jax
    @pytest.mark.parametrize("features", [[0.1, -1.3], [[0.5, 2.0], [1.2, 0.6], [-0.7, 0.3]]])
    def test_jax(self, tol, features):
        """Tests the jax interface."""

        import jax
        import jax.numpy as jnp

        features = jnp.array(features)

        dev = qp.device("default.qubit", wires=2)

        circuit = qp.QNode(circuit_template, dev)
        circuit2 = qp.QNode(circuit_decomposed, dev)

        res = circuit(features)
        res2 = circuit2(features)
        assert qp.math.allclose(res, res2, atol=tol, rtol=0)

        grad_fn = jax.jacobian(circuit)
        grads = grad_fn(features)

        grad_fn2 = jax.jacobian(circuit2)
        grads2 = grad_fn2(features)

        assert np.allclose(grads[0], grads2[0], atol=tol, rtol=0)

    @pytest.mark.jax
    @pytest.mark.parametrize("features", [[0.1, -1.3], [[0.5, 2.0], [1.2, 0.6], [-0.7, 0.3]]])
    def test_jax_jit(self, tol, features):
        """Tests the jax interface."""

        import jax
        import jax.numpy as jnp

        features = jnp.array(features)

        dev = qp.device("default.qubit", wires=2)

        circuit = qp.QNode(circuit_template, dev)
        circuit2 = jax.jit(circuit)

        res = circuit(features)
        res2 = circuit2(features)
        assert qp.math.allclose(res, res2, atol=tol, rtol=0)

        grad_fn = jax.jacobian(circuit)
        grads = grad_fn(features)

        grad_fn2 = jax.jacobian(circuit2)
        grads2 = grad_fn2(features)

        assert qp.math.allclose(grads, grads2, atol=tol, rtol=0)

    @pytest.mark.torch
    @pytest.mark.parametrize("features", [[0.1, -1.3], [[0.5, 2.0], [1.2, 0.6], [-0.7, 0.3]]])
    def test_torch(self, tol, features):
        """Tests the torch interface."""

        import torch

        features = torch.tensor(features, requires_grad=True)

        dev = qp.device("default.qubit", wires=2)

        circuit = qp.QNode(circuit_template, dev)
        circuit2 = qp.QNode(circuit_decomposed, dev)

        res = circuit(features)
        res2 = circuit2(features)
        assert qp.math.allclose(res, res2, atol=tol, rtol=0)

        grads = torch.autograd.functional.jacobian(circuit, features)

        grads2 = torch.autograd.functional.jacobian(circuit2, features)

        assert np.allclose(grads[0], grads2[0], atol=tol, rtol=0)
