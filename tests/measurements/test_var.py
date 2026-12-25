# Copyright 2018-2020 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for the var module"""

import numpy as np
import pytest

import pennylane2 as qp
from pennylane2.measurements import VarianceMP


class TestVar:
    """Tests for the var function"""

    @pytest.mark.parametrize("shots", [None, 5000, [5000, 5000]])
    def test_value(self, tol, shots):
        """Test that the var function works"""

        dev = qp.device("default.qubit", wires=2)

        @qp.set_shots(shots)
        @qp.qnode(dev, diff_method="parameter-shift")
        def circuit(x):
            qp.RX(x, wires=0)
            return qp.var(qp.PauliZ(0))

        x = 0.54
        res = circuit(x)
        expected = [np.sin(x) ** 2, np.sin(x) ** 2] if isinstance(shots, list) else np.sin(x) ** 2
        atol = tol if shots is None else 0.05
        rtol = 0 if shots is None else 0.05

        assert np.allclose(res, expected, atol=atol, rtol=rtol)
        r_dtype = np.float64
        if isinstance(res, tuple):
            assert res[0].dtype == r_dtype
            assert res[1].dtype == r_dtype
        else:
            assert res.dtype == r_dtype

    @pytest.mark.parametrize("shots", [None, 1111, [1111, 1111]])
    @pytest.mark.parametrize("phi", np.arange(0, 2 * np.pi, np.pi / 3))
    def test_observable_is_measurement_value(self, shots, phi, tol, tol_stochastic):
        """Test that variances for mid-circuit measurement values
        are correct for a single measurement value."""
        dev = qp.device("default.qubit", wires=2)

        @qp.set_shots(shots)
        @qp.qnode(dev)
        def circuit(phi):
            qp.RX(phi, 0)
            m0 = qp.measure(0)
            return qp.var(m0)

        atol = tol if shots is None else tol_stochastic
        expected = np.sin(phi / 2) ** 2 - np.sin(phi / 2) ** 4
        for func in [circuit, qp.defer_measurements(circuit)]:
            res = func(phi)
            assert np.allclose(np.array(res), expected, atol=atol, rtol=0)

    @pytest.mark.parametrize("shots", [None, 5555, [5555, 5555]])
    @pytest.mark.parametrize("phi", np.arange(0, 2 * np.pi, np.pi / 3))
    def test_observable_is_composite_measurement_value(self, shots, phi, tol, tol_stochastic, seed):
        """Test that expectation values for mid-circuit measurement values
        are correct for a composite measurement value."""
        dev = qp.device("default.qubit", seed=seed)

        @qp.set_shots(shots=shots)
        @qp.qnode(dev)
        def circuit(phi):
            qp.RX(phi, 0)
            m0 = qp.measure(0)
            qp.RX(0.5 * phi, 1)
            m1 = qp.measure(1)
            qp.RX(2 * phi, 2)
            m2 = qp.measure(2)
            return qp.var(m0 - 2 * m1 + m2)

        @qp.qnode(dev)
        def expected_circuit(phi):
            qp.RX(phi, 0)
            qp.RX(0.5 * phi, 1)
            qp.RX(2 * phi, 2)
            return qp.probs()

        probs = expected_circuit(phi)
        # List of possible outcomes by applying the formula to the binary repr of the indices
        outcomes = np.array([0.0, 1.0, -2.0, -1.0, 1.0, 2.0, -1.0, 0.0])
        expected = (
            sum(probs[i] * outcomes[i] ** 2 for i in range(len(probs)))
            - sum(probs[i] * outcomes[i] for i in range(len(probs))) ** 2
        )

        atol = tol if shots is None else tol_stochastic
        for func in [circuit, qp.defer_measurements(circuit)]:
            res = func(phi)
            assert np.allclose(np.array(res), expected, atol=atol, rtol=0)

    def test_eigvals_instead_of_observable(self, seed):
        """Tests process samples with eigvals instead of observables"""

        shots = 100
        rng = np.random.default_rng(seed)
        samples = rng.choice([0, 1], size=(shots, 2)).astype(np.int64)
        expected = qp.var(qp.PauliZ(0)).process_samples(samples, [0, 1])
        assert VarianceMP(eigvals=[1, -1], wires=[0]).process_samples(samples, [0, 1]) == expected

    def test_measurement_value_list_not_allowed(self):
        """Test that measuring a list of measurement values raises an error."""
        m0 = qp.measure(0)
        m1 = qp.measure(1)

        with pytest.raises(
            ValueError, match="qp.var does not support measuring sequences of measurements"
        ):
            _ = qp.var([m0, m1])

    @pytest.mark.parametrize(
        "obs",
        [qp.PauliZ(0), qp.Hermitian(np.diag([1, 2]), 0), qp.Hermitian(np.diag([1.0, 2.0]), 0)],
    )
    def test_numeric_type(self, obs):
        """Test that the numeric type is correct."""
        res = qp.var(obs)
        assert res.numeric_type is float

    @pytest.mark.parametrize(
        "obs",
        [qp.PauliZ(0), qp.Hermitian(np.diag([1, 2]), 0), qp.Hermitian(np.diag([1.0, 2.0]), 0)],
    )
    def test_shape(self, obs):
        """Test that the shape is correct."""
        res = qp.var(obs)
        assert res.shape(None, 1) == ()
        assert res.shape(100, 1) == ()

    @pytest.mark.parametrize("state", [np.array([0, 0, 0]), np.array([1, 0, 0, 0, 0, 0, 0, 0])])
    @pytest.mark.parametrize("shots", [None, 1000, [1000, 1111]])
    def test_projector_var(self, state, shots):
        """Tests that the variance of a ``Projector`` object is computed correctly."""
        dev = qp.device("default.qubit", wires=3)

        @qp.set_shots(shots)
        @qp.qnode(dev)
        def circuit():
            qp.Hadamard(0)
            return qp.var(qp.Projector(state, wires=range(3)))

        res = circuit()
        expected = [0.25, 0.25] if isinstance(shots, list) else 0.25

        assert np.allclose(res, expected, atol=0.02, rtol=0.02)

    def test_permuted_wires(self):
        """Test that the variance of an operator with permuted wires is the same."""
        obs = qp.prod(qp.PauliZ(8), qp.s_prod(2, qp.PauliZ(10)), qp.s_prod(3, qp.PauliZ(5)))
        obs_2 = qp.prod(qp.s_prod(3, qp.PauliZ(5)), qp.PauliZ(8), qp.s_prod(2, qp.PauliZ(10)))

        dev = qp.device("default.qubit", wires=[5, 8, 10])

        @qp.qnode(dev)
        def circuit():
            qp.RX(1.23, wires=[5])
            qp.RY(2.34, wires=[8])
            return qp.var(obs)

        @qp.qnode(dev)
        def circuit2():
            qp.RX(1.23, wires=[5])
            qp.RY(2.34, wires=[8])
            return qp.var(obs_2)

        assert circuit() == circuit2()

    @pytest.mark.parametrize(
        "wire, expected",
        [
            (0, 1.0),
            (1, 0.0),
        ],
    )
    def test_estimate_variance_with_counts(self, wire, expected):
        """Test that the variance of an observable is estimated correctly using counts."""
        counts = {"000": 100, "100": 100}

        wire_order = qp.wires.Wires((0, 1, 2))

        res = qp.var(qp.Z(wire)).process_counts(counts=counts, wire_order=wire_order)

        assert np.allclose(res, expected)

    @pytest.mark.all_interfaces
    @pytest.mark.parametrize("interface", ["numpy", "jax", "torch"])
    def test_process_density_matrix_basic(self, interface):
        """Test that process_density_matrix returns correct probabilities from a maximum mixed density matrix."""
        dm = qp.math.array([[0.5, 0], [0, 0.5]], like=interface)
        dm = qp.math.cast(dm, "float64")  # Ensure dm is float64s
        wires = qp.wires.Wires(range(1))
        expected = qp.math.array([0.0], like=interface)
        expected = qp.math.cast(expected, "float64")
        var = qp.var(qp.I(0)).process_density_matrix(dm, wires)
        var = qp.math.cast(var, "float64")
        atol = 1.0e-7 if interface == "torch" else 1.0e-8
        assert qp.math.allclose(var, expected, atol=atol), f"Expected {expected}, got {var}"

    @pytest.mark.all_interfaces
    @pytest.mark.parametrize("interface", ["numpy", "jax", "torch"])
    @pytest.mark.parametrize(
        "subset_wires, expected_var",
        [
            ([0], 1.0),  # Variance of Z on first qubit
            ([1], 0.75),  # Variance of Z on second qubit
            ([0, 1], 0.99),  # Variance of ZZ (should be zero for this state)
        ],
    )
    def test_process_density_matrix_var_subsets(self, interface, subset_wires, expected_var):
        """Test variance calculation of density matrix with subsets of wires."""
        # Define a non-trivial two-qubit density matrix
        dm = qp.math.array(
            [[0.15, 0, 0.1, 0], [0, 0.35, 0, 0.4], [0.1, 0, 0.1, 0], [0, 0.4, 0, 0.4]],
            like=interface,
        )
        dm = qp.math.cast(dm, "float64")  # Ensure dm is float64s
        expected = qp.math.array(expected_var, like=interface)
        expected = qp.math.cast(expected, "float64")
        wires = qp.wires.Wires(range(2))

        # Calculate variance for the subset of wires
        if len(subset_wires) == 1:
            var = qp.var(qp.PauliZ(subset_wires[0])).process_density_matrix(dm, wires)
        else:
            var = qp.var(
                qp.PauliZ(subset_wires[0]) @ qp.PauliZ(subset_wires[1])
            ).process_density_matrix(dm, wires)
        var = qp.math.cast(var, "float64")

        # Set tolerance based on interface
        atol = 1.0e-7 if interface == "torch" else 1.0e-8

        assert qp.math.allclose(var, expected, atol=atol), f"Expected {expected}, got {var}"

    @pytest.mark.parametrize("shots", [None, 100])
    @pytest.mark.parametrize("obs", [qp.Identity(), 2.0 * qp.Identity()])
    @pytest.mark.parametrize("phi", [0.5, np.array([0.1, 1.2, 2.3])])
    def test_observable_without_wires(self, phi, obs, shots):
        """Test that the variance of a multiple of the identity without wires is 0 (#10803)."""

        @qp.qnode(qp.device("default.qubit", wires=1), shots=shots)
        def circuit(phi):
            qp.RX(phi, 0)
            return qp.var(obs)

        res = circuit(phi)
        assert qp.math.shape(res) == qp.math.shape(phi)
        assert qp.math.allclose(res, 0.0)

    @pytest.mark.parametrize("batch", [(), (3,)])
    def test_process_methods_without_wires(self, batch):
        """Test that the results for an observable without wires are 0, and have the same shape as
        for an observable with wires (#10803)."""
        wire_order = qp.wires.Wires([0])
        state = np.broadcast_to(np.array([0.6, 0.8]), batch + (2,))
        density_matrix = np.broadcast_to(np.eye(2) / 2, batch + (2, 2))
        samples = np.broadcast_to(np.array([[0], [1], [1], [0], [1], [0]]), batch + (6, 1))

        def results(obs):
            mp = qp.var(obs)
            return [
                mp.process_state(state, wire_order),
                mp.process_density_matrix(density_matrix, wire_order),
                mp.process_samples(samples, wire_order),
                mp.process_samples(samples, wire_order, bin_size=2),
                mp.process_samples(samples, wire_order, shot_range=(0, 4), bin_size=2),
                mp.process_counts({"0": 40, "1": 60}, wire_order),
            ]

        for actual, reference in zip(results(qp.Identity()), results(qp.Z(0)), strict=True):
            assert np.shape(actual) == np.shape(reference)
            assert np.allclose(actual, 0.0)

    def test_eigvals_without_wires_raises(self):
        """Test that eigenvalues without wires are not mistaken for a multiple of the identity."""
        mp = VarianceMP(eigvals=[1.0, -1.0])
        with pytest.raises(ValueError, match="Cannot set an empty list of wires"):
            mp.process_state(np.array([0.6, 0.8]), qp.wires.Wires([0]))
