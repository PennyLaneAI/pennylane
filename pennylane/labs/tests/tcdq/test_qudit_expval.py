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
"""Reference and regression tests for the qudit IQP expectation estimator."""

# pylint: disable=too-many-arguments,too-few-public-methods


import itertools
from dataclasses import replace
from functools import reduce

import numpy as np
import pytest
from scipy.linalg import expm

import pennylane as qp
from pennylane.labs.tcdq import qudit_expval_functions
from pennylane.labs.tcdq.qudit_expval_functions import (
    _BYTES_PER_GB,
    QuditCircuitConfig,
    _build_gate_phase_fn,
    _dims_to_numpy,
    _parse_qudit_gate_dict,
    _qudit_phase_block_size,
    _qudit_phase_bytes_per_gate,
    build_qudit_expval_func,
)

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

NUM_SAMPLES = 10000


def _dense_generators(gates, n_qudits):
    """Expand the sparse ``gates`` dict into dense generator rows plus a parameter map.

    Test-only reference: deliberately does not reuse the estimator's gate parser.
    Powers are summed per qudit and not reduced mod ``d``; the reference's cosines are
    periodic in the power, so reduction and dropped identity gates make no difference.
    """
    rows, param_map = [], []
    for param_idx in sorted(gates):
        for gate in gates[param_idx]:
            row = np.zeros(n_qudits, dtype=int)
            for qudit, power in gate.items():
                row[qudit] += power
            rows.append(row)
            param_map.append(param_idx)
    return np.array(rows, dtype=int).reshape(-1, n_qudits), np.array(param_map, dtype=int)


def _build_qudit_expval_func_exact(config):
    """Build a brute-force reference evaluator by summing over all basis states."""
    dims = _dims_to_numpy(config.dims, config.n_qudits)  # (n_qudits,)
    dims_f = jnp.asarray(dims, dtype=jnp.float32)  # (n_qudits,)
    generators, param_map = _dense_generators(config.gates, config.n_qudits)
    generators, param_map = jnp.array(generators), jnp.array(param_map)

    all_states = jnp.array(
        list(itertools.product(*(range(int(d_j)) for d_j in dims))),
        dtype=jnp.int32,
    )  # (prod(dims), n_qudits)

    l_vecs = jnp.array(config.observables[0], dtype=jnp.int32)
    m_vecs = jnp.array(config.observables[1], dtype=jnp.int32)

    d_n = int(np.prod(dims))
    n_obs = l_vecs.shape[0]
    d_col = dims_f[jnp.newaxis, :, jnp.newaxis]

    g_f = generators.astype(jnp.float32)
    s_f = all_states.astype(jnp.float32)
    outer = g_f[:, :, jnp.newaxis] * s_f.T[jnp.newaxis, :, :]
    per_qudit_vals = jnp.sqrt(2.0) * jnp.cos(2 * jnp.pi * outer / d_col + jnp.pi / 4)
    val_k = jnp.prod(per_qudit_vals, axis=1)  # (n_gates, prod(dims))

    def qudit_expval(gates_params):
        expanded_params = jnp.asarray(gates_params)[param_map]

        def single_obs(l, m):
            k_shifted = (all_states - l[jnp.newaxis, :]) % dims[jnp.newaxis, :]
            ks_f = k_shifted.astype(jnp.float32)
            m_f = m.astype(jnp.float32)
            l_f = l.astype(jnp.float32)
            obs_phase_scalar = jnp.exp(1j * jnp.pi * jnp.sum(m_f * l_f / dims_f))
            obs_state_phase = jnp.exp(1j * 2 * jnp.pi * (ks_f @ (m_f / dims_f)))
            obs_phase = obs_phase_scalar * obs_state_phase
            outer_shifted = g_f[:, :, jnp.newaxis] * ks_f.T[jnp.newaxis, :, :]
            val_k_shifted = jnp.prod(
                jnp.sqrt(2.0) * jnp.cos(2 * jnp.pi * outer_shifted / d_col + jnp.pi / 4),
                axis=1,
            )
            gate_phase_sum = jnp.sum(
                expanded_params[:, jnp.newaxis] * (val_k - val_k_shifted), axis=0
            )
            gate_phase = jnp.exp(1j * gate_phase_sum)
            return jnp.sum(obs_phase * gate_phase) / d_n

        expvals = jax.vmap(single_obs)(l_vecs, m_vecs)
        return expvals, jnp.zeros(n_obs), jnp.zeros(n_obs)

    return qudit_expval


def _shift_operator(d):
    """Return the single-qudit shift operator used by the dense reference code."""
    X = np.zeros((d, d), dtype=complex)
    for j in range(d):
        X[(j + 1) % d, j] = 1.0
    return X


def _clock_operator(d):
    """Return the single-qudit clock operator used by the dense reference code."""
    return np.diag([np.exp(2j * np.pi * j / d) for j in range(d)])


def _displacement_operator(l, m, d):
    """Return one dense Heisenberg-Weyl displacement operator."""
    Z = _clock_operator(d)
    X = _shift_operator(d)
    Z_l = np.linalg.matrix_power(Z, int(l % d))
    X_m = np.linalg.matrix_power(X, int(m % d))
    phase = np.exp(-1j * np.pi * l * m / d)
    return phase * (Z_l @ X_m)


def _hermitian_observable(l, m, d):
    """Return the Hermitian observable used by the dense reference circuit."""
    chi = (1 + 1j) / 2
    O = _displacement_operator(l, m, d)
    return chi * O + np.conj(chi) * O.conj().T


def _dft_matrix(d):
    """Return the single-qudit discrete Fourier transform matrix."""
    j = np.arange(d)
    return np.exp(2j * np.pi * np.outer(j, j) / d) / np.sqrt(d)


def _kron_n(mats):
    """Return the Kronecker product of a sequence of matrices."""
    return reduce(np.kron, mats)


def qudit_expectation_brute_force(
    n, d, gates, thetas, l_vec, m_vec, init_state_elems=None, init_state_amps=None, phase_diag=None
):
    """Compute one exact expectation value with a dense-matrix reference path.

    This helper mirrors the mathematical definition of the circuit and is used
    only in tests where full enumeration is still feasible.

    Args:
        n: Number of qudits.
        d: Local dimension(s). Either a scalar broadcast to all qudits or a
            per-qudit sequence of length ``n`` for non-uniform dimensions.
        gates: Sequence of gate vectors.
        thetas: Sequence of gate angles.
        l_vec: Observable frequency indices.
        m_vec: Observable shift indices.
        init_state_elems: Optional sparse support of the input state.
        init_state_amps: Optional amplitudes for ``init_state_elems``.
        phase_diag: Optional phase layer for ``phase_fn``.

    Returns:
        complex: Exact expectation value of the requested observable.
    """
    dims = _dims_to_numpy(d, n)  # (n,)
    dims = [int(d_j) for d_j in dims]
    dim = int(np.prod(dims))

    # F^{otimes n}, each factor sized by its qudit's dimension.
    F_n = _kron_n([_dft_matrix(dims[i]) for i in range(n)])

    # D(theta) = prod_g exp(i theta_g Q_g)  [eqn 43]
    D = np.eye(dim, dtype=complex)
    for g, theta in zip(gates, thetas):
        Q_g = _kron_n([_hermitian_observable(g[i], 0, dims[i]) for i in range(n)])
        D = expm(1j * theta * Q_g) @ D

    if phase_diag is not None:
        D = np.diag(np.exp(1j * np.asarray(phase_diag, dtype=complex))) @ D

    # U(theta) = (F^{otimes n})^dag  D(theta)  F^{otimes n}  [eqn 44]
    U = F_n.conj().T @ D @ F_n

    # O(l, m) = bigotimes_i O(l_i, m_i)  [eqn 36, 46]
    O = _kron_n([_displacement_operator(l_vec[i], m_vec[i], dims[i]) for i in range(n)])

    if init_state_elems is None or init_state_amps is None:
        psi0 = np.zeros(dim, dtype=complex)
        psi0[0] = 1.0
    else:
        psi0 = np.zeros(dim, dtype=complex)
        for elem, amp in zip(init_state_elems, init_state_amps):
            idx = 0
            for i, e in enumerate(elem):
                idx = idx * dims[i] + int(e)
            psi0[idx] += amp

    # <psi_in| U^dag O U |psi_in>
    U_psi = U @ psi0
    return U_psi.conj() @ O @ U_psi


def _pennylane_qubit_expval(generators_list, thetas_list, l_vec, m_vec):
    """Use ``default.qubit`` as a ``d=2`` reference implementation."""
    n = len(l_vec)

    def pauli_map(l, m, n):
        if (l, m) == (0, 1):
            return qp.X(n)

        if (l, m) == (1, 0):
            return qp.Z(n)

        if (l, m) == (1, 1):
            return qp.Y(n)

        return qp.I(n)

    obs_list = []
    for j in range(n):
        l, m = int(l_vec[j]), int(m_vec[j])
        obs_list.append(pauli_map(l, m, j))

    obs = qp.prod(*obs_list) if len(obs_list) > 1 else obs_list[0]
    dev = qp.device("default.qubit", wires=n)

    @qp.qnode(dev)
    def circuit():
        for i in range(n):
            qp.Hadamard(i)

        for theta, gen in zip(thetas_list, generators_list):
            active = [i for i, g in enumerate(gen) if g == 1]
            if active:
                qp.MultiRZ(2 * -theta, wires=active)

        for i in range(n):
            qp.Hadamard(i)

        return qp.expval(obs)

    return float(circuit())


def _dense_rows_to_sparse(generators_array):
    """Convert dense generator rows into the sparse ``{qudit: power}`` gate format."""
    return {
        i: [{j: int(p) for j, p in enumerate(gen) if int(p) != 0}]
        for i, gen in enumerate(generators_array)
    }


def _sparse_gates_to_rows(gates, n_qudits):
    """Expand a list of sparse ``{qudit: power}`` gates into dense generator rows."""
    rows = np.zeros((len(gates), n_qudits), dtype=int)
    for i, gate in enumerate(gates):
        for qudit, power in gate.items():
            rows[i, qudit] = power
    return rows


def _make_config_one_param_per_gate(
    d, n, generators_array, thetas, l_vecs, m_vecs, n_samples=NUM_SAMPLES, key=None
):
    """Build a QuditCircuitConfig with one unique parameter per gate."""
    if key is None:
        key = jax.random.PRNGKey(0)
    gates = _dense_rows_to_sparse(generators_array)
    return QuditCircuitConfig(
        dims=d,
        n_qudits=n,
        gates=gates,
        observables=(np.array(l_vecs), np.array(m_vecs)),
        n_samples=n_samples,
        key=key,
    ), np.array(thetas)


class TestQuditExpvalVsPennyLane:
    """For d=2 the qudit framework must match the qubit PennyLane simulation."""

    @pytest.mark.parametrize(
        "n, generators, thetas, l_vecs, m_vecs",
        [
            # Single qubit, X observable
            (1, [{0: 1}], [0.37], [[1]], [[0]]),
            # Single qubit, Z observable
            (1, [{0: 1}], [0.7], [[0]], [[1]]),
            # Single qubit, Y observable (D(1,1) = Y)
            (1, [{0: 1}], [0.5], [[1]], [[1]]),
            # Single qubit, identity observable
            (1, [{0: 1}], [0.9], [[0]], [[0]]),
            # Two qubits, X0 X1
            (2, [{0: 1}, {0: 1, 1: 1}], [0.5, 0.2], [[1, 1]], [[0, 0]]),
            # Two qubits, X0 Z1
            (2, [{0: 1}, {1: 1}], [0.3, 0.6], [[1, 0]], [[0, 1]]),
            # Two qubits, Y0 Y1 (sign = +1 since (-1)^2 = +1)
            (2, [{0: 1, 1: 1}], [0.4], [[1, 1]], [[1, 1]]),
            # Two qubits, Z0 Z1; two-body gate
            (2, [{0: 1, 1: 1}], [0.2], [[0, 0]], [[1, 1]]),
            # Three qubits, batch of observables
            (
                3,
                [{0: 1}, {1: 1}, {2: 1}],
                [0.1, 0.2, 0.3],
                [[1, 0, 0], [0, 1, 0], [1, 1, 0]],
                [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
            ),
        ],
    )
    def test_matches_pennylane(self, n, generators, thetas, l_vecs, m_vecs):
        """Qudit expectation values must match exact PennyLane simulation for d=2."""
        generators_arr = _sparse_gates_to_rows(generators, n)
        thetas_arr = np.array(thetas)
        l_arr = np.array(l_vecs)
        m_arr = np.array(m_vecs)

        config, params = _make_config_one_param_per_gate(
            2, n, generators_arr, thetas_arr, l_arr, m_arr
        )
        expval_fn = _build_qudit_expval_func_exact(config)
        our_vals, *_ = expval_fn(jnp.array(params))

        for i, (l, m) in enumerate(zip(l_arr, m_arr)):
            pl_val = _pennylane_qubit_expval(generators_arr.tolist(), thetas_arr.tolist(), l, m)
            assert np.isclose(our_vals[i], pl_val, atol=1e-6), (
                f"Observable {i} (l={l}, m={m}): got {our_vals[i]:.8f}, "
                f"PennyLane gives {pl_val:.8f}"
            )


@pytest.mark.parametrize(
    "circuit_def, n_qudits, dims, expected_groups",
    [
        # one weight-2 gate
        ({0: [{0: 1, 2: 2}]}, 3, 3, {2: ([[0, 2]], [[1, 2]], [0])}),
        # mixed weights, shared parameter, dict keys given out of order
        (
            {0: [{0: 1}], 1: [{1: 2}, {1: 1, 0: 1}]},
            2,
            3,
            {1: ([[0], [1]], [[1], [2]], [0, 1]), 2: ([[0, 1]], [[1, 1]], [1])},
        ),
        # empty circuit
        ({}, 2, 3, {}),
        # parameter keys sorted, not insertion order
        ({3: [{1: 1}], 0: [{0: 2}]}, 2, 3, {1: ([[0], [1]], [[2], [1]], [0, 3])}),
        # powers reduced modulo the local dimension; zero-power entries dropped
        ({0: [{0: 4, 1: 3}]}, 2, 3, {1: ([[0]], [[1]], [0])}),
        # identity gate (all powers vanish mod d) is dropped entirely
        ({0: [{0: 3}], 1: [{1: 1}]}, 2, 3, {1: ([[1]], [[1]], [1])}),
        # per-qudit dimensions
        ({0: [{0: 1, 1: 5}]}, 2, [2, 5], {1: ([[0]], [[1]], [0])}),
    ],
)
def test_parse_qudit_gate_dict(circuit_def, n_qudits, dims, expected_groups):
    """_parse_qudit_gate_dict should bucket gates by weight with sorted sparse supports."""
    groups = _parse_qudit_gate_dict(circuit_def, n_qudits, _dims_to_numpy(dims, n_qudits))

    assert [g.omega for g in groups] == sorted(expected_groups)
    for group in groups:
        exp_supports, exp_powers, exp_pidx = expected_groups[group.omega]
        assert isinstance(group.supports, np.ndarray)
        assert isinstance(group.powers, np.ndarray)
        assert isinstance(group.param_indices, jnp.ndarray)
        assert group.supports.shape == (len(exp_pidx), group.omega)
        assert group.powers.shape == (len(exp_pidx), group.omega)
        np.testing.assert_array_equal(group.supports, np.array(exp_supports))
        np.testing.assert_array_equal(group.powers, np.array(exp_powers))
        np.testing.assert_array_equal(group.param_indices, np.array(exp_pidx))


def test_parse_qudit_gate_dict_rejects_dense_vectors():
    """A dense length-n_qudits list is no longer a valid gate."""
    with pytest.raises(TypeError, match="dict mapping qudit index"):
        _parse_qudit_gate_dict({0: [[1, 0, 2]]}, 3, _dims_to_numpy(3, 3))


def test_gate_phase_fn_matches_direct_phase_differences():
    """Check phases and their Jacobian for shared gates on qudits of different dimensions."""
    dims = np.array([3, 4])
    config = QuditCircuitConfig(
        dims=dims, n_qudits=2, gates={0: [{0: 1}, {0: 1, 1: 2}], 1: [{1: 2}]}
    )
    gate_phase_fn = _build_gate_phase_fn(config, dims)
    samples = jnp.array([[0, 0], [1, 2], [2, 3]])
    shifts = jnp.array([[1, 0], [2, 3]])
    params = jnp.array([0.25, -0.75])

    def coefficients(states):
        """Evaluate the diagonal generators directly at each dit-string."""
        angles = 2 * np.pi * np.asarray(states) * [1, 2] / dims
        factors = np.sqrt(2) * np.cos(angles + np.pi / 4)
        first, second = factors[..., 0], factors[..., 1]
        return np.stack([first + first * second, second], axis=-1)

    shifted = (samples[None, :, :] - shifts[:, None, :]) % dims
    expected_jacobian = coefficients(samples) - coefficients(shifted)
    np.testing.assert_allclose(
        gate_phase_fn(params, samples, shifts), expected_jacobian @ params, atol=1e-5
    )
    np.testing.assert_allclose(
        jax.jacrev(gate_phase_fn)(params, samples, shifts), expected_jacobian, atol=1e-5
    )


@pytest.mark.parametrize("bad_index", [3, 7, -4])
def test_parse_qudit_gate_dict_index_out_of_range(bad_index):
    """Qudit indices outside [-n_qudits, n_qudits) raise IndexError."""
    with pytest.raises(IndexError, match="out of range"):
        _parse_qudit_gate_dict({0: [{bad_index: 1}]}, 3, _dims_to_numpy(3, 3))


def test_build_qudit_expval_func_rejects_dense_gates():
    """The public entry point surfaces the TypeError for dense gates."""
    config = QuditCircuitConfig(
        dims=3,
        n_qudits=2,
        gates={0: [[1, 0]]},
        observables=(np.array([[1, 0]]), np.array([[0, 0]])),
        n_samples=16,
        key=jax.random.PRNGKey(0),
    )
    with pytest.raises(TypeError, match="dict mapping qudit index"):
        build_qudit_expval_func(config)


@pytest.mark.parametrize(
    "n, thetas, generators, l, m",
    [
        # Single qubit, Z observable
        (1, [0.7], [{0: 1}], [0], [1]),
        # Single qubit, X observable
        (1, [0.37], [{0: 1}], [1], [0]),
        # Two qubits, two gates, X0 Z1
        (2, [0.3, 0.6], [{0: 1}, {1: 1}], [1, 0], [0, 1]),
        # Two qubits, entangling gate, Y0 Y1
        (2, [0.4], [{0: 1, 1: 1}], [1, 1], [1, 1]),
        # Three qubits, three gates, Z0 I1 X2
        (3, [0.1, 0.2, 0.3], [{0: 1}, {1: 1}, {2: 1}], [0, 0, 1], [1, 0, 0]),
    ],
)
def test_qudit_expval_exact_matches_pennylane(n, thetas, generators, l, m):
    """Test _build_qudit_expval_func_exact against PennyLane for d=2."""
    generators = _sparse_gates_to_rows(generators, n)
    thetas = np.array(thetas)
    l_vecs = np.array([l])
    m_vecs = np.array([m])

    config, gate_params = _make_config_one_param_per_gate(2, n, generators, thetas, l_vecs, m_vecs)
    expval_fn = _build_qudit_expval_func_exact(config)
    our_vals, *_ = expval_fn(jnp.array(gate_params))

    pl_val = _pennylane_qubit_expval(generators.tolist(), thetas.tolist(), l, m)

    assert np.isclose(
        our_vals[0], pl_val, atol=1e-5
    ), f"Mismatch: _build_qudit_expval_func_exact={our_vals[0]}, PennyLane={pl_val}"


class TestQuditExpvalBatchedVsExact:
    """Test that the batched Monte Carlo version converges to the exact result."""

    @pytest.mark.parametrize(
        "d, n, generators, thetas, l_vecs, m_vecs",
        [
            (2, 1, [{0: 1}], [0.5], [[1]], [[0]]),
            (2, 1, [{0: 1}], [0.3], [[0]], [[1]]),
            (2, 2, [{0: 1}, {0: 1, 1: 1}], [0.5, 0.2], [[1, 1]], [[0, 0]]),
            (
                2,
                2,
                [{0: 1}, {1: 1}],
                [0.4, 0.6],
                [[1, 0], [0, 1], [1, 1]],
                [[0, 0], [0, 0], [0, 0]],
            ),
            (3, 1, [{0: 1}], [0.42], [[1]], [[0]]),
            (3, 1, [{0: 2}], [0.3], [[1]], [[1]]),
            (3, 2, [{0: 1}, {1: 2}], [0.5, 0.2], [[1, 1]], [[0, 1]]),
            (4, 2, [{0: 1, 1: 2}, {0: 3, 1: 1}], [0.3, 0.7], [[0, 0]], [[0, 0]]),
        ],
    )
    def test_matches_exact(self, d, n, generators, thetas, l_vecs, m_vecs):
        """Batched Monte Carlo must agree with the exact qudit expval within sampling noise."""
        generators_arr = _sparse_gates_to_rows(generators, n)
        thetas_arr = np.array(thetas)
        l_arr = np.array(l_vecs)
        m_arr = np.array(m_vecs)

        config, params = _make_config_one_param_per_gate(
            d,
            n,
            generators_arr,
            thetas_arr,
            l_arr,
            m_arr,
            n_samples=NUM_SAMPLES,
            key=jax.random.PRNGKey(42),
        )
        exact_fn = _build_qudit_expval_func_exact(config)
        exact_vals, *_ = exact_fn(jnp.array(params))

        batched_fn = build_qudit_expval_func(config)
        mc_vals, mc_cov = batched_fn(jnp.array(params))

        assert mc_vals.shape == exact_vals.shape
        assert mc_cov.shape == exact_vals.shape + (2, 2)

        np.testing.assert_allclose(mc_vals, exact_vals, atol=3.5 / np.sqrt(NUM_SAMPLES))


class TestQuditExpvalBatchedVsMatrix:
    """Test that the batched Monte Carlo version matches the brute-force matrix reference."""

    @pytest.mark.parametrize(
        "d, n, generators, thetas, l_vecs, m_vecs",
        [
            (2, 2, [{0: 1}, {1: 1}], [0.3, 0.6], [[1, 0]], [[0, 1]]),
            (3, 2, [{0: 1}, {1: 2}], [0.5, 0.2], [[1, 1]], [[2, 1]]),
            (3, 2, [{0: 1, 1: 2}, {1: 2}], [0.1, 0.8], [[1, 1]], [[1, 2]]),
            (3, 1, [{0: 2}], [0.3], [[1]], [[1]]),
        ],
    )
    def test_matches_matrix_reference(self, d, n, generators, thetas, l_vecs, m_vecs):
        """Batched Monte Carlo must agree with the dense matrix reference."""
        generators_arr = _sparse_gates_to_rows(generators, n)
        thetas_arr = np.array(thetas)
        l_arr = np.array(l_vecs)
        m_arr = np.array(m_vecs)

        config, params = _make_config_one_param_per_gate(
            d,
            n,
            generators_arr,
            thetas_arr,
            l_arr,
            m_arr,
            n_samples=NUM_SAMPLES,
            key=jax.random.PRNGKey(123),
        )
        batched_fn = build_qudit_expval_func(config)
        mc_vals, *_ = batched_fn(jnp.array(params))

        for i, (l, m) in enumerate(zip(l_arr, m_arr)):
            ref = qudit_expectation_brute_force(n, d, generators_arr, thetas_arr, l, m)
            assert np.isclose(
                mc_vals[i], ref, atol=3.5 / np.sqrt(NUM_SAMPLES)
            ), f"Observable {i} (l={l}, m={m}): got {mc_vals[i]}, expected {ref}"


class TestQuditExpvalNonUniformDims:
    """Systems of qudits with non-uniform local dimensions.

    ``d`` is passed as a per-qudit sequence, and every generator / observable
    entry stays within its own qudit's ``{0, ..., d_j - 1}`` range.
    """

    @pytest.mark.parametrize(
        "dims, n, generators, thetas, l_vecs, m_vecs",
        [
            # qubit x qutrit
            (
                [2, 3],
                2,
                [{0: 1}, {1: 2}, {0: 1, 1: 1}],
                [0.5, 0.2, 0.3],
                [[1, 1], [0, 2]],
                [[0, 1], [1, 0]],
            ),
            # qutrit x ququart
            (
                [3, 4],
                2,
                [{0: 1}, {1: 3}, {0: 2, 1: 1}],
                [0.4, 0.7, 0.1],
                [[2, 3], [1, 0]],
                [[1, 2], [0, 1]],
            ),
            # qubit x qutrit x ququart, batch of observables
            (
                [2, 3, 4],
                3,
                [{0: 1}, {1: 1}, {2: 1}, {0: 1, 1: 2, 2: 3}],
                [0.2, 0.5, 0.3, 0.15],
                [[1, 0, 0], [0, 2, 3], [1, 1, 1]],
                [[0, 0, 0], [1, 1, 2], [0, 2, 1]],
            ),
        ],
    )
    def test_matches_exact_and_matrix(self, dims, n, generators, thetas, l_vecs, m_vecs):
        """Batched MC must agree with both the exact and dense-matrix references."""
        generators_arr = _sparse_gates_to_rows(generators, n)
        thetas_arr = np.array(thetas)
        l_arr = np.array(l_vecs)
        m_arr = np.array(m_vecs)

        config, params = _make_config_one_param_per_gate(
            dims,
            n,
            generators_arr,
            thetas_arr,
            l_arr,
            m_arr,
            n_samples=NUM_SAMPLES,
            key=jax.random.PRNGKey(2024),
        )
        exact_fn = _build_qudit_expval_func_exact(config)
        exact_vals, *_ = exact_fn(jnp.array(params))

        batched_fn = build_qudit_expval_func(config)
        mc_vals, mc_cov = batched_fn(jnp.array(params))

        assert mc_vals.shape == exact_vals.shape
        assert mc_cov.shape == exact_vals.shape + (2, 2)
        np.testing.assert_allclose(mc_vals, exact_vals, atol=3.5 / np.sqrt(NUM_SAMPLES))

        for i, (l, m) in enumerate(zip(l_arr, m_arr)):
            ref = qudit_expectation_brute_force(n, dims, generators_arr, thetas_arr, l, m)
            assert np.isclose(
                mc_vals[i], ref, atol=3.5 / np.sqrt(NUM_SAMPLES)
            ), f"Observable {i} (l={l}, m={m}): got {mc_vals[i]}, expected {ref}"

    def test_scalar_and_broadcast_sequence_agree(self):
        """A scalar ``d`` and the equivalent constant sequence must match exactly."""
        n = 2
        generators = np.array([[1, 0], [0, 2], [1, 1]])
        thetas = np.array([0.5, 0.2, 0.3])
        l_vecs = np.array([[1, 2], [0, 1]])
        m_vecs = np.array([[0, 1], [2, 0]])

        config_scalar, params = _make_config_one_param_per_gate(
            3, n, generators, thetas, l_vecs, m_vecs, key=jax.random.PRNGKey(5)
        )
        config_seq, _ = _make_config_one_param_per_gate(
            [3, 3], n, generators, thetas, l_vecs, m_vecs, key=jax.random.PRNGKey(5)
        )

        vals_scalar, *_ = build_qudit_expval_func(config_scalar)(jnp.array(params))
        vals_seq, *_ = build_qudit_expval_func(config_seq)(jnp.array(params))
        np.testing.assert_allclose(vals_scalar, vals_seq, atol=1e-6)

    def test_non_uniform_dims_with_init_state(self):
        """Non-uniform dims combined with a sparse custom initial state."""
        dims, n = [2, 3], 2
        generators = np.array([[1, 0], [0, 1]])
        thetas = np.array([0.4, 0.6])
        l_vecs = np.array([[1, 2]])
        m_vecs = np.array([[0, 1]])
        elems = np.array([[0, 0], [1, 2]])
        amps = np.array([1 / np.sqrt(2), 1j / np.sqrt(2)], dtype=complex)

        config, params = _make_config_one_param_per_gate(
            dims,
            n,
            generators,
            thetas,
            l_vecs,
            m_vecs,
            n_samples=NUM_SAMPLES_INIT_STATE,
            key=jax.random.PRNGKey(42),
        )
        batched_fn = build_qudit_expval_func(config)
        mc_vals, mc_cov = batched_fn(
            jnp.array(params),
            init_state_elems=jnp.array(elems),
            init_state_amps=jnp.array(amps),
        )
        mc_err_re = np.sqrt(mc_cov[:, 0, 0])
        mc_err_im = np.sqrt(mc_cov[:, 1, 1])

        ref = qudit_expectation_brute_force(
            n,
            dims,
            generators,
            thetas,
            l_vecs[0],
            m_vecs[0],
            init_state_elems=elems,
            init_state_amps=amps,
        )
        tol = max(3.5 * float(mc_err_re[0]), 3.5 * float(mc_err_im[0]), 1e-5)
        assert np.isclose(mc_vals[0], ref, atol=tol)


class TestQuditExpvalBatchedEdgeCases:
    """Edge cases and structural tests for the batched Monte Carlo function."""

    def test_identity_observable_gives_one(self):
        """D(0, 0) = identity, so its expectation value is always 1."""
        d, n = 3, 2
        generators = np.array([[1, 2], [0, 1]])
        thetas = np.array([0.8, 0.3])
        l_vecs = np.array([[0, 0]])
        m_vecs = np.array([[0, 0]])

        config, params = _make_config_one_param_per_gate(
            d,
            n,
            generators,
            thetas,
            l_vecs,
            m_vecs,
            n_samples=NUM_SAMPLES,
            key=jax.random.PRNGKey(0),
        )
        batched_fn = build_qudit_expval_func(config)
        mc_vals, *_ = batched_fn(jnp.array(params))

        assert np.isclose(mc_vals[0], 1.0, atol=3.5 / np.sqrt(NUM_SAMPLES))

    def test_zero_params_matches_exact(self):
        """All-zero parameters reduce gates to identity."""
        d, n = 2, 2
        generators = np.array([[1, 0], [1, 1]])
        thetas = np.zeros(2)
        l_vecs = np.array([[1, 1]])
        m_vecs = np.array([[0, 0]])

        config, params = _make_config_one_param_per_gate(
            d,
            n,
            generators,
            thetas,
            l_vecs,
            m_vecs,
            n_samples=NUM_SAMPLES,
            key=jax.random.PRNGKey(7),
        )
        exact_fn = _build_qudit_expval_func_exact(config)
        exact_vals, *_ = exact_fn(jnp.array(params))

        batched_fn = build_qudit_expval_func(config)
        mc_vals, *_ = batched_fn(jnp.array(params))

        np.testing.assert_allclose(mc_vals, exact_vals, atol=3.5 / np.sqrt(NUM_SAMPLES))

    def test_empty_gates(self):
        """Circuit with no gates should give the free-evolution expval."""
        d, n = 2, 2
        l_vecs = np.array([[1, 0]])
        m_vecs = np.array([[0, 0]])
        config = QuditCircuitConfig(
            dims=d,
            n_qudits=n,
            gates={},
            observables=(l_vecs, m_vecs),
            n_samples=NUM_SAMPLES,
            key=jax.random.PRNGKey(99),
        )
        exact_fn = _build_qudit_expval_func_exact(config)
        exact_vals, *_ = exact_fn(jnp.array([]))

        batched_fn = build_qudit_expval_func(config)
        mc_vals, *_ = batched_fn(jnp.array([]))

        np.testing.assert_allclose(mc_vals, exact_vals, atol=3.5 / np.sqrt(NUM_SAMPLES))

    def test_parameter_broadcasting(self):
        """Multiple gates sharing a parameter index should all use the same theta."""
        d, n = 2, 3
        gates = {0: [{0: 1}, {1: 1}], 1: [{2: 1}]}
        thetas_unique = np.array([0.5, 0.3])
        l_vecs = np.array([[1, 0, 0]])
        m_vecs = np.array([[0, 0, 0]])

        config = QuditCircuitConfig(
            dims=d,
            n_qudits=n,
            gates=gates,
            observables=(l_vecs, m_vecs),
            n_samples=NUM_SAMPLES,
            key=jax.random.PRNGKey(55),
        )
        exact_fn = _build_qudit_expval_func_exact(config)
        exact_vals, *_ = exact_fn(jnp.array(thetas_unique))

        batched_fn = build_qudit_expval_func(config)
        mc_vals, *_ = batched_fn(jnp.array(thetas_unique))

        np.testing.assert_allclose(mc_vals, exact_vals, atol=3.5 / np.sqrt(NUM_SAMPLES))

    def test_covariance_is_valid(self):
        """Covariance matrices returned by the batched function must be valid."""
        d, n = 3, 2
        generators = np.array([[1, 0], [0, 2]])
        thetas = np.array([0.5, 0.2])
        l_vecs = np.array([[1, 1], [0, 1]])
        m_vecs = np.array([[0, 1], [1, 0]])

        config, params = _make_config_one_param_per_gate(
            d,
            n,
            generators,
            thetas,
            l_vecs,
            m_vecs,
            n_samples=5000,
            key=jax.random.PRNGKey(11),
        )
        batched_fn = build_qudit_expval_func(config)
        _, mc_cov = batched_fn(jnp.array(params))

        # Symmetric.
        np.testing.assert_allclose(mc_cov, np.swapaxes(mc_cov, -1, -2), atol=1e-7)
        # Non-negative variances on the diagonal.
        assert np.all(mc_cov[:, 0, 0] >= 0)
        assert np.all(mc_cov[:, 1, 1] >= 0)
        # Positive semi-definite: non-negative determinant.
        dets = mc_cov[:, 0, 0] * mc_cov[:, 1, 1] - mc_cov[:, 0, 1] * mc_cov[:, 1, 0]
        assert np.all(dets >= -1e-12)

    def test_covariance_decreases_with_more_samples(self):
        """Covariance of the mean should decrease when we use more samples."""
        d, n = 2, 2
        generators = np.array([[1, 0], [0, 1]])
        thetas = np.array([0.4, 0.6])
        l_vecs = np.array([[1, 0]])
        m_vecs = np.array([[0, 1]])

        config, params = _make_config_one_param_per_gate(d, n, generators, thetas, l_vecs, m_vecs)
        batched_fn = build_qudit_expval_func(config)
        _, cov_lo = batched_fn(jnp.array(params), n_samples=1_000, key=jax.random.PRNGKey(0))
        _, cov_hi = batched_fn(jnp.array(params), n_samples=100_000, key=jax.random.PRNGKey(0))

        assert np.all(cov_hi[:, 0, 0] < cov_lo[:, 0, 0])
        assert np.all(cov_hi[:, 1, 1] < cov_lo[:, 1, 1])

    def test_jit_compatible(self):
        """The batched function should be JIT-compilable."""
        d, n = 2, 2
        generators = np.array([[1, 0], [0, 1]])
        thetas = np.array([0.4, 0.6])
        l_vecs = np.array([[1, 0]])
        m_vecs = np.array([[0, 0]])

        config, params = _make_config_one_param_per_gate(
            d,
            n,
            generators,
            thetas,
            l_vecs,
            m_vecs,
            n_samples=10_000,
            key=jax.random.PRNGKey(42),
        )
        batched_fn = build_qudit_expval_func(config)
        jitted = jax.jit(batched_fn)
        mc_vals, mc_cov = jitted(jnp.array(params))
        mc_vals_nojit, mc_cov_nojit = batched_fn(jnp.array(params))

        np.testing.assert_allclose(mc_vals, mc_vals_nojit, atol=1e-6)
        np.testing.assert_allclose(mc_cov, mc_cov_nojit, atol=1e-6)

    @pytest.mark.parametrize(
        "overrides",
        [
            {"key": jax.random.PRNGKey(7)},
            {"n_samples": 31},
            {"observables": ([[1, 2]], [[2, 1]])},
        ],
    )
    def test_observable_phase_cache(self, overrides, mocker):
        """Overriding samples or observables refreshes the phase matrix only for that call."""
        config = QuditCircuitConfig(
            dims=[3, 4],
            n_qudits=2,
            gates={0: [{0: 1, 1: 2}]},
            key=jax.random.PRNGKey(3),
            n_samples=16,
            observables=([[1, 2]], [[1, 3]]),
        )
        params = jnp.array([0.37])
        estimate = build_qudit_expval_func(config)
        expected, expected_cov = build_qudit_expval_func(replace(config, **overrides))(params)
        phase_matrix = mocker.spy(qudit_expval_functions, "_obs_phase_matrix")

        defaults, default_cov = estimate(params)
        phase_matrix.assert_not_called()
        actual, cov = estimate(params, **overrides)
        np.testing.assert_allclose(actual, expected)
        np.testing.assert_allclose(cov, expected_cov)

        restored, restored_cov = estimate(params)
        phase_matrix.assert_called_once()
        np.testing.assert_allclose(restored, defaults)
        np.testing.assert_allclose(restored_cov, default_cov)

    def test_observables_override_matches_exact(self):
        """Overridden observables should match the exact brute-force computation."""
        d, n = 2, 2
        generators = np.array([[1, 0], [0, 1]])
        thetas = np.array([0.4, 0.6])

        default_l = np.array([[0, 0]])
        default_m = np.array([[0, 0]])

        override_l = np.array([[1, 0], [0, 1], [1, 1]])
        override_m = np.array([[0, 0], [0, 0], [0, 0]])

        key = jax.random.PRNGKey(7)

        config, params = _make_config_one_param_per_gate(
            d,
            n,
            generators,
            thetas,
            default_l,
            default_m,
            n_samples=NUM_SAMPLES,
            key=key,
        )
        batched_fn = build_qudit_expval_func(config)
        mc_vals, _ = batched_fn(
            jnp.array(params),
            observables=(override_l, override_m),
        )

        exact_config, _ = _make_config_one_param_per_gate(
            d,
            n,
            generators,
            thetas,
            override_l,
            override_m,
            n_samples=NUM_SAMPLES,
            key=key,
        )
        exact_fn = _build_qudit_expval_func_exact(exact_config)
        exact_vals, *_ = exact_fn(jnp.array(params))

        np.testing.assert_allclose(mc_vals, exact_vals, atol=3.5 / np.sqrt(NUM_SAMPLES))

    def test_differentiable(self):
        """The batched function should be differentiable via JAX grad."""
        d, n = 2, 2
        generators = np.array([[1, 0], [0, 1]])
        thetas = np.array([0.4, 0.6])
        l_vecs = np.array([[1, 0]])
        m_vecs = np.array([[0, 0]])

        config, params = _make_config_one_param_per_gate(
            d,
            n,
            generators,
            thetas,
            l_vecs,
            m_vecs,
            n_samples=10_000,
            key=jax.random.PRNGKey(42),
        )
        batched_fn = build_qudit_expval_func(config)

        def loss(p):
            vals, *_ = batched_fn(p)
            return jnp.real(jnp.sum(vals))

        grad_fn = jax.grad(loss)
        grads = grad_fn(jnp.array(params))
        assert grads.shape == (len(thetas),)
        assert np.all(np.isfinite(grads))


@pytest.mark.parametrize(
    "d, n, thetas, generators, l, m",
    [
        # d=2, single qubit, single gate
        (2, 1, [0.5], [{0: 1}], [1], [0]),
        # d=2, two qubits, two-body gate
        (2, 2, [0.4], [{0: 1, 1: 1}], [1, 1], [0, 0]),
        # d=3, single qutrit, single gate
        (3, 1, [0.7], [{0: 2}], [1], [2]),
        # d=3, two qutrits, two gates
        (3, 2, [0.3, 0.6], [{0: 1}, {1: 2}], [2, 1], [1, 0]),
        # d=4, single ququart
        (4, 1, [1.1], [{0: 3}], [2], [1]),
    ],
)
def test_qudit_expval_batched_matches_exact(d, n, thetas, generators, l, m):
    """Test build_qudit_expval_func against the exact version for various dimensions."""
    generators = _sparse_gates_to_rows(generators, n)
    thetas = np.array(thetas)
    l_vecs = np.array([l])
    m_vecs = np.array([m])

    config, gate_params = _make_config_one_param_per_gate(
        d,
        n,
        generators,
        thetas,
        l_vecs,
        m_vecs,
        n_samples=NUM_SAMPLES,
        key=jax.random.PRNGKey(0),
    )
    exact_fn = _build_qudit_expval_func_exact(config)
    exact_vals, *_ = exact_fn(jnp.array(gate_params))

    batched_fn = build_qudit_expval_func(config)
    mc_vals, mc_cov = batched_fn(jnp.array(gate_params))

    assert np.isclose(
        mc_vals[0], exact_vals[0], atol=3.5 / np.sqrt(NUM_SAMPLES)
    ), f"Mismatch: batched={mc_vals[0]}, exact={exact_vals[0]}"
    assert mc_cov[0, 0, 0] >= 0
    assert mc_cov[0, 1, 1] >= 0


NUM_SAMPLES_INIT_STATE = 50000


class TestQuditExpvalBatchedWithInitState:
    """Test batched Monte Carlo with general initial states against brute-force reference."""

    @pytest.mark.parametrize(
        "d, n, generators, thetas, l_vecs, m_vecs, state_elems, state_amps",
        [
            # d=2, single computational basis state |1>
            (2, 1, [{0: 1}], [0.5], [[1]], [[0]], [[1]], [1.0]),
            # d=2, n=2, computational basis state |10>
            (2, 2, [{0: 1}, {1: 1}], [0.4, 0.6], [[1, 0]], [[0, 0]], [[1, 0]], [1.0]),
            # d=2, n=2, equal superposition (|00> + |11>)/sqrt(2), multiple observables
            (
                2,
                2,
                [{0: 1}, {1: 1}],
                [0.3, 0.5],
                [[1, 0], [0, 1], [1, 1]],
                [[0, 0], [0, 0], [0, 0]],
                [[0, 0], [1, 1]],
                [1 / np.sqrt(2), 1 / np.sqrt(2)],
            ),
            # d=2, n=2, m != 0, multi-element state
            (
                2,
                2,
                [{0: 1}, {0: 1, 1: 1}],
                [0.4, 0.2],
                [[1, 1]],
                [[1, 0]],
                [[0, 0], [1, 0]],
                [1 / np.sqrt(2), 1 / np.sqrt(2)],
            ),
            # d=3, single qutrit, basis state |2>
            (3, 1, [{0: 1}], [0.42], [[1]], [[0]], [[2]], [1.0]),
            # d=3, n=2, basis state |1, 2>
            (3, 2, [{0: 1}, {1: 2}], [0.5, 0.2], [[1, 1]], [[0, 1]], [[1, 2]], [1.0]),
            # d=3, n=2, equal superposition (|00> + |12> + |21>)/sqrt(3)
            (
                3,
                2,
                [{0: 1}, {1: 1}],
                [0.3, 0.4],
                [[1, 0], [0, 1]],
                [[0, 0], [0, 0]],
                [[0, 0], [1, 2], [2, 1]],
                [1 / np.sqrt(3), 1 / np.sqrt(3), 1 / np.sqrt(3)],
            ),
            # d=3, n=2, complex amplitudes
            (
                3,
                2,
                [{0: 1}],
                [0.5],
                [[1, 0]],
                [[0, 0]],
                [[0, 0], [1, 1]],
                [1 / np.sqrt(2), 1j / np.sqrt(2)],
            ),
            # d=2, n=2, displacement observable (m != 0), superposition
            (
                2,
                2,
                [{0: 1}, {1: 1}],
                [0.3, 0.5],
                [[1, 1]],
                [[1, 1]],
                [[0, 0], [1, 1]],
                [1 / np.sqrt(2), 1 / np.sqrt(2)],
            ),
            # d=3, n=2, m != 0, multi-element state
            (
                3,
                2,
                [{0: 1}, {1: 1}],
                [0.3, 0.4],
                [[1, 2], [0, 1]],
                [[2, 1], [0, 0]],
                [[0, 0], [1, 2]],
                [1 / np.sqrt(2), 1 / np.sqrt(2)],
            ),
            # d=4, n=2, basis state
            (4, 2, [{0: 1, 1: 2}, {0: 3, 1: 1}], [0.3, 0.7], [[1, 0]], [[0, 0]], [[0, 1]], [1.0]),
            # d=4, n=1, complex amplitudes with m != 0
            (4, 1, [{0: 2}], [0.5], [[1]], [[2]], [[0], [3]], [1 / np.sqrt(2), 1j / np.sqrt(2)]),
        ],
    )
    def test_matches_matrix_reference(
        self, d, n, generators, thetas, l_vecs, m_vecs, state_elems, state_amps
    ):
        """Batched Monte Carlo with init state must agree with dense matrix reference."""
        generators_arr = _sparse_gates_to_rows(generators, n)
        thetas_arr = np.array(thetas)
        l_arr = np.array(l_vecs)
        m_arr = np.array(m_vecs)
        elems_arr = np.array(state_elems)
        amps_arr = np.array(state_amps, dtype=complex)

        config, params = _make_config_one_param_per_gate(
            d,
            n,
            generators_arr,
            thetas_arr,
            l_arr,
            m_arr,
            n_samples=NUM_SAMPLES_INIT_STATE,
            key=jax.random.PRNGKey(42),
        )
        batched_fn = build_qudit_expval_func(config)
        mc_vals, mc_cov = batched_fn(
            jnp.array(params),
            init_state_elems=jnp.array(elems_arr),
            init_state_amps=jnp.array(amps_arr),
        )
        mc_err_re = np.sqrt(mc_cov[:, 0, 0])
        mc_err_im = np.sqrt(mc_cov[:, 1, 1])

        for i, (l, m) in enumerate(zip(l_arr, m_arr)):
            ref = qudit_expectation_brute_force(
                n,
                d,
                generators_arr,
                thetas_arr,
                l,
                m,
                init_state_elems=elems_arr,
                init_state_amps=amps_arr,
            )
            tol = max(3.5 * float(mc_err_re[i]), 3.5 * float(mc_err_im[i]), 1e-5)
            assert np.isclose(mc_vals[i], ref, atol=tol), (
                f"Observable {i} (l={l}, m={m}): got {mc_vals[i]}, "
                f"expected {ref}, tol={tol:.2e}"
            )
        assert np.all(mc_err_re >= 0)
        assert np.all(mc_err_im >= 0)

    def test_default_state_matches_no_state(self):
        """When |0> is explicitly passed, results must match the default (no state) exactly."""
        d, n = 3, 2
        generators = np.array([[1, 0], [0, 2]])
        thetas = np.array([0.5, 0.2])
        l_vecs = np.array([[1, 1]])
        m_vecs = np.array([[0, 1]])

        config, params = _make_config_one_param_per_gate(
            d,
            n,
            generators,
            thetas,
            l_vecs,
            m_vecs,
            n_samples=NUM_SAMPLES_INIT_STATE,
            key=jax.random.PRNGKey(99),
        )
        batched_fn = build_qudit_expval_func(config)

        vals_default, *_ = batched_fn(jnp.array(params))
        vals_explicit, *_ = batched_fn(
            jnp.array(params),
            init_state_elems=jnp.array([[0, 0]]),
            init_state_amps=jnp.array([1.0 + 0j]),
        )

        # Both calls use the same fixed PRNG key; H = 1 exactly for |0> because
        # all X=0 makes all omega phases trivially 1. Results agree to float precision.
        np.testing.assert_allclose(vals_explicit, vals_default, atol=1e-5)

    def test_config_init_state(self):
        """Init state set in config should be used without runtime overrides."""
        d, n = 2, 2
        generators = np.array([[1, 0], [0, 1]])
        thetas = np.array([0.4, 0.6])
        l_vecs = np.array([[1, 0]])
        m_vecs = np.array([[0, 0]])
        elems = np.array([[0, 0], [1, 1]])
        amps = np.array([1 / np.sqrt(2), 1 / np.sqrt(2)], dtype=complex)

        gates = _dense_rows_to_sparse(generators)
        config = QuditCircuitConfig(
            dims=d,
            n_qudits=n,
            gates=gates,
            observables=(l_vecs, m_vecs),
            init_state_elems=elems,
            init_state_amps=amps,
            n_samples=NUM_SAMPLES_INIT_STATE,
            key=jax.random.PRNGKey(42),
        )

        batched_fn = build_qudit_expval_func(config)
        mc_vals, mc_cov = batched_fn(jnp.array(thetas))
        mc_err_re = np.sqrt(mc_cov[:, 0, 0])
        mc_err_im = np.sqrt(mc_cov[:, 1, 1])

        ref = qudit_expectation_brute_force(
            n,
            d,
            generators,
            thetas,
            l_vecs[0],
            m_vecs[0],
            init_state_elems=elems,
            init_state_amps=amps,
        )
        tol = max(3.5 * float(mc_err_re[0]), 3.5 * float(mc_err_im[0]), 1e-5)
        assert np.isclose(mc_vals[0], ref, atol=tol)

    def test_runtime_override_takes_precedence(self):
        """Runtime init state should override the config init state."""
        d, n = 2, 2
        generators = np.array([[1, 0], [0, 1]])
        thetas = np.array([0.3, 0.5])
        l_vecs = np.array([[1, 0]])
        m_vecs = np.array([[0, 0]])

        config_elems = np.array([[0, 0]])
        config_amps = np.array([1.0 + 0j])
        runtime_elems = np.array([[1, 1]])
        runtime_amps = np.array([1.0 + 0j])

        gates = _dense_rows_to_sparse(generators)
        config = QuditCircuitConfig(
            dims=d,
            n_qudits=n,
            gates=gates,
            observables=(l_vecs, m_vecs),
            init_state_elems=config_elems,
            init_state_amps=config_amps,
            n_samples=NUM_SAMPLES_INIT_STATE,
            key=jax.random.PRNGKey(42),
        )

        batched_fn = build_qudit_expval_func(config)
        mc_vals, mc_cov = batched_fn(
            jnp.array(thetas),
            init_state_elems=jnp.array(runtime_elems),
            init_state_amps=jnp.array(runtime_amps),
        )
        mc_err_re = np.sqrt(mc_cov[:, 0, 0])
        mc_err_im = np.sqrt(mc_cov[:, 1, 1])

        runtime_ref = qudit_expectation_brute_force(
            n,
            d,
            generators,
            thetas,
            l_vecs[0],
            m_vecs[0],
            init_state_elems=runtime_elems,
            init_state_amps=runtime_amps,
        )
        config_ref = qudit_expectation_brute_force(
            n,
            d,
            generators,
            thetas,
            l_vecs[0],
            m_vecs[0],
            init_state_elems=config_elems,
            init_state_amps=config_amps,
        )

        # Ensure the two states give different expectation values (non-vacuous test).
        assert not np.isclose(
            runtime_ref, config_ref, atol=1e-4
        ), "Config and runtime refs are too close; choose states with different expvals"

        tol = max(3.5 * float(mc_err_re[0]), 3.5 * float(mc_err_im[0]), 1e-5)
        assert np.isclose(mc_vals[0], runtime_ref, atol=tol)

    def test_jit_compatible_with_init_state(self):
        """The batched function should be JIT-compilable with an init state."""
        d, n = 2, 2
        generators = np.array([[1, 0], [0, 1]])
        thetas = np.array([0.4, 0.6])
        l_vecs = np.array([[1, 0]])
        m_vecs = np.array([[0, 0]])

        config, params = _make_config_one_param_per_gate(
            d,
            n,
            generators,
            thetas,
            l_vecs,
            m_vecs,
            n_samples=10_000,
            key=jax.random.PRNGKey(42),
        )
        batched_fn = build_qudit_expval_func(config)

        elems = jnp.array([[0, 0], [1, 1]])
        amps = jnp.array([1 / np.sqrt(2), 1 / np.sqrt(2)], dtype=complex)

        def fn_with_state(p):
            return batched_fn(p, init_state_elems=elems, init_state_amps=amps)

        jitted = jax.jit(fn_with_state)
        mc_vals, mc_cov = jitted(jnp.array(params))
        mc_vals_nojit, mc_cov_nojit = fn_with_state(jnp.array(params))

        np.testing.assert_allclose(mc_vals, mc_vals_nojit, atol=1e-6)
        np.testing.assert_allclose(mc_cov, mc_cov_nojit, atol=1e-6)

    def test_complex_expval_with_init_state(self):
        """Non-Hermitian observable with complex-amplitude state gives complex expval."""
        d, n = 3, 2
        generators = np.array([[1, 0], [0, 1]])
        thetas = np.array([0.4, 0.6])
        l_vecs = np.array([[1, 2]])
        m_vecs = np.array([[2, 1]])
        elems = np.array([[0, 0], [1, 2]])
        amps = np.array([1 / np.sqrt(2), 1j / np.sqrt(2)], dtype=complex)

        config, params = _make_config_one_param_per_gate(
            d,
            n,
            generators,
            thetas,
            l_vecs,
            m_vecs,
            n_samples=NUM_SAMPLES_INIT_STATE,
            key=jax.random.PRNGKey(42),
        )
        batched_fn = build_qudit_expval_func(config)
        mc_vals, mc_cov = batched_fn(
            jnp.array(params),
            init_state_elems=jnp.array(elems),
            init_state_amps=jnp.array(amps),
        )
        mc_err_re = np.sqrt(mc_cov[:, 0, 0])
        mc_err_im = np.sqrt(mc_cov[:, 1, 1])

        ref = qudit_expectation_brute_force(
            n,
            d,
            generators,
            thetas,
            l_vecs[0],
            m_vecs[0],
            init_state_elems=elems,
            init_state_amps=amps,
        )

        assert np.abs(np.imag(ref)) > 1e-3, (
            f"Reference imaginary part too small ({np.imag(ref):.6f}); "
            "choose parameters that produce a genuinely complex expectation"
        )
        assert mc_err_re[0] > 0
        assert mc_err_im[0] > 0

        tol = max(3.5 * float(mc_err_re[0]), 3.5 * float(mc_err_im[0]), 1e-5)
        assert np.isclose(
            mc_vals[0], ref, atol=tol
        ), f"got {mc_vals[0]}, expected {ref}, tol={tol:.2e}"

    def test_unnormalized_state_scales_quadratically(self):
        """Scaling state amplitudes by c scales expectation values by |c|^2."""
        d, n = 2, 2
        generators = np.array([[1, 0], [0, 1]])
        thetas = np.array([0.4, 0.6])
        l_vecs = np.array([[1, 0]])
        m_vecs = np.array([[0, 0]])

        config, params = _make_config_one_param_per_gate(
            d,
            n,
            generators,
            thetas,
            l_vecs,
            m_vecs,
            n_samples=NUM_SAMPLES_INIT_STATE,
            key=jax.random.PRNGKey(42),
        )
        batched_fn = build_qudit_expval_func(config)

        elems = jnp.array([[0, 0], [1, 1]])
        amps_norm = jnp.array([1 / np.sqrt(2), 1 / np.sqrt(2)], dtype=complex)
        scale = 3.0
        amps_unnorm = amps_norm * scale

        vals_norm, *_ = batched_fn(
            jnp.array(params), init_state_elems=elems, init_state_amps=amps_norm
        )
        vals_unnorm, *_ = batched_fn(
            jnp.array(params), init_state_elems=elems, init_state_amps=amps_unnorm
        )

        # Both calls use the same fixed PRNG key, so the H ∝ |c|^2 scaling
        # holds to float precision without any Monte Carlo noise.
        np.testing.assert_allclose(vals_unnorm, scale**2 * vals_norm, atol=1e-5)

    def test_differentiable_with_init_state(self):
        """JAX gradients must match finite differences for circuits with an init state."""
        d, n = 2, 2
        generators = np.array([[1, 0], [0, 1]])
        thetas = np.array([0.4, 0.6])
        l_vecs = np.array([[1, 0]])
        m_vecs = np.array([[0, 0]])

        config, params = _make_config_one_param_per_gate(
            d,
            n,
            generators,
            thetas,
            l_vecs,
            m_vecs,
            n_samples=100_000,
            key=jax.random.PRNGKey(42),
        )
        batched_fn = build_qudit_expval_func(config)

        elems = jnp.array([[0, 0], [1, 1]])
        amps = jnp.array([1 / np.sqrt(2), 1 / np.sqrt(2)], dtype=complex)

        def loss(p):
            vals, *_ = batched_fn(p, init_state_elems=elems, init_state_amps=amps)
            return jnp.real(jnp.sum(vals))

        grad_fn = jax.grad(loss)
        grads = grad_fn(jnp.array(params))
        assert grads.shape == (len(thetas),)
        assert np.all(np.isfinite(grads))

        # Finite-difference check: same PRNG key means same samples, so Monte Carlo noise
        # cancels and only O(eps^2) truncation error remains.
        eps = 1e-3
        p = np.array(params, dtype=float)
        fd_grads = np.zeros_like(p)
        for k in range(len(p)):
            p_plus = p.copy()
            p_plus[k] += eps
            p_minus = p.copy()
            p_minus[k] -= eps
            fd_grads[k] = (loss(jnp.array(p_plus)) - loss(jnp.array(p_minus))) / (2 * eps)

        np.testing.assert_allclose(np.array(grads), fd_grads, atol=1e-3)


@pytest.mark.parametrize(
    "d, n, thetas, generators, l, m, state_elems, state_amps",
    [
        # d=2, single qubit, computational basis |1>
        (2, 1, [0.5], [{0: 1}], [1], [0], [[1]], [1.0]),
        # d=2, two qubits, |10>
        (2, 2, [0.4, 0.6], [{0: 1}, {1: 1}], [1, 0], [0, 0], [[1, 0]], [1.0]),
        # d=2, two qubits, superposition (|00> + |11>)/sqrt(2)
        (
            2,
            2,
            [0.3, 0.5],
            [{0: 1}, {1: 1}],
            [1, 0],
            [0, 0],
            [[0, 0], [1, 1]],
            [1 / np.sqrt(2), 1 / np.sqrt(2)],
        ),
        # d=3, single qutrit, |2> with complex amplitude
        (3, 1, [0.7], [{0: 2}], [1], [2], [[2]], [1.0 + 0j]),
        # d=3, two qutrits, superposition (|01> + i|20>)/sqrt(2)
        (
            3,
            2,
            [0.3],
            [{0: 1, 1: 2}],
            [2, 1],
            [1, 0],
            [[0, 1], [2, 0]],
            [1 / np.sqrt(2), 1j / np.sqrt(2)],
        ),
    ],
)
def test_qudit_expval_batched_init_state_matches_brute_force(
    d, n, thetas, generators, l, m, state_elems, state_amps
):
    """Test build_qudit_expval_func with init_state against the dense matrix reference."""
    generators = _sparse_gates_to_rows(generators, n)
    thetas = np.array(thetas)
    state_elems = np.array(state_elems)
    state_amps = np.array(state_amps, dtype=complex)

    l_vecs = np.array([l])
    m_vecs = np.array([m])

    config, gate_params = _make_config_one_param_per_gate(
        d, n, generators, thetas, l_vecs, m_vecs, n_samples=20_000, key=jax.random.PRNGKey(0)
    )
    batched_fn = build_qudit_expval_func(config)
    mc_vals, mc_cov = batched_fn(
        jnp.array(gate_params),
        init_state_elems=jnp.array(state_elems),
        init_state_amps=jnp.array(state_amps),
    )
    mc_err_re = np.sqrt(mc_cov[:, 0, 0])
    mc_err_im = np.sqrt(mc_cov[:, 1, 1])

    ref = qudit_expectation_brute_force(
        n,
        d,
        generators,
        thetas,
        l,
        m,
        init_state_elems=state_elems,
        init_state_amps=state_amps,
    )
    tol = max(3.5 * float(mc_err_re[0]), 3.5 * float(mc_err_im[0]), 1e-4)
    assert np.isclose(
        mc_vals[0], ref, atol=tol
    ), f"Mismatch: batched={mc_vals[0]}, matrix={ref}, tol={tol:.2e}"


class TestQuditExpvalWithPhaseLayer:
    """Test batched Monte Carlo with a custom phase layer against brute-force reference."""

    @staticmethod
    def _phase_fn(params, z):
        """Polynomial in normalised mean of z: f(params, z) = sum_t params[t] * (mean(z)/d)^t."""
        x = jnp.mean(z.astype(jnp.float32)) / 3.0
        powers = jnp.array([x**t for t in range(len(params))])
        return jnp.sum(params * powers)

    @staticmethod
    def _build_phase_diag(phase_fn, phase_params, d, n):
        """Evaluate phase_fn at every z in Z_d^n to build the diagonal vector."""
        all_states = list(itertools.product(range(d), repeat=n))
        return np.array([float(phase_fn(phase_params, jnp.array(z))) for z in all_states])

    def test_phase_layer_default_state(self):
        """Phase layer with default |0> input, d=3, nonzero l, nontrivial params."""
        d, n = 3, 2
        generators = np.array([[1, 0], [0, 2], [1, 2]])
        thetas = np.array([0.5, 0.3, 0.7])
        l_vecs = np.array([[2, 1], [0, 1], [1, 0]])
        m_vecs = np.array([[0, 0], [0, 0], [0, 0]])
        phase_params = jnp.array([0.1, 0.5, 2.0, 1.0])
        n_samples = 80000

        gates = _dense_rows_to_sparse(generators)
        config = QuditCircuitConfig(
            dims=d,
            n_qudits=n,
            gates=gates,
            observables=(l_vecs, m_vecs),
            n_samples=n_samples,
            key=jax.random.PRNGKey(42),
            phase_fn=self._phase_fn,
        )

        batched_fn = build_qudit_expval_func(config)
        mc_vals, mc_cov = batched_fn(jnp.array(thetas), phase_params)
        mc_err_re = np.sqrt(mc_cov[:, 0, 0])
        mc_err_im = np.sqrt(mc_cov[:, 1, 1])

        phase_diag = self._build_phase_diag(self._phase_fn, phase_params, d, n)

        for i, (l, m) in enumerate(zip(l_vecs, m_vecs)):
            ref = qudit_expectation_brute_force(
                n,
                d,
                generators,
                thetas,
                l,
                m,
                phase_diag=phase_diag,
            )
            tol = max(3.5 * float(mc_err_re[i]), 3.5 * float(mc_err_im[i]), 1e-5)
            assert np.isclose(mc_vals[i], ref, atol=tol), (
                f"Observable {i} (l={l}, m={m}): got {mc_vals[i]}, "
                f"expected {ref}, tol={tol:.2e}"
            )

    def test_phase_layer_with_init_state(self):
        """Phase layer combined with a sparse initial state."""
        d, n = 3, 2
        generators = np.array([[1, 0], [0, 1]])
        thetas = np.array([0.4, 0.6])
        l_vecs = np.array([[1, 2], [2, 0]])
        m_vecs = np.array([[0, 0], [0, 0]])
        phase_params = jnp.array([0.2, 1.5, -0.3])
        state_elems = np.array([[0, 0], [1, 2], [2, 1]])
        state_amps = np.array([1 / np.sqrt(3), 1 / np.sqrt(3), 1 / np.sqrt(3)], dtype=complex)
        n_samples = 80000

        gates = _dense_rows_to_sparse(generators)
        config = QuditCircuitConfig(
            dims=d,
            n_qudits=n,
            gates=gates,
            observables=(l_vecs, m_vecs),
            n_samples=n_samples,
            key=jax.random.PRNGKey(99),
            phase_fn=self._phase_fn,
        )

        batched_fn = build_qudit_expval_func(config)
        mc_vals, mc_cov = batched_fn(
            jnp.array(thetas),
            phase_params,
            init_state_elems=jnp.array(state_elems),
            init_state_amps=jnp.array(state_amps),
        )
        mc_err_re = np.sqrt(mc_cov[:, 0, 0])
        mc_err_im = np.sqrt(mc_cov[:, 1, 1])

        phase_diag = self._build_phase_diag(self._phase_fn, phase_params, d, n)

        for i, (l, m) in enumerate(zip(l_vecs, m_vecs)):
            ref = qudit_expectation_brute_force(
                n,
                d,
                generators,
                thetas,
                l,
                m,
                init_state_elems=state_elems,
                init_state_amps=state_amps,
                phase_diag=phase_diag,
            )
            tol = max(3.5 * float(mc_err_re[i]), 3.5 * float(mc_err_im[i]), 1e-5)
            assert np.isclose(mc_vals[i], ref, atol=tol), (
                f"Observable {i} (l={l}, m={m}): got {mc_vals[i]}, "
                f"expected {ref}, tol={tol:.2e}"
            )

    def test_phase_layer_grad(self):
        """Verify gradients flow through phase_fn_params."""
        d, n = 3, 2
        generators = np.array([[1, 0], [0, 2]])
        thetas = np.array([0.5, 0.3])
        l_vecs = np.array([[2, 1]])
        m_vecs = np.array([[0, 0]])
        phase_params = jnp.array([0.1, 0.5, 2.0])

        gates = _dense_rows_to_sparse(generators)
        config = QuditCircuitConfig(
            dims=d,
            n_qudits=n,
            gates=gates,
            observables=(l_vecs, m_vecs),
            n_samples=5000,
            key=jax.random.PRNGKey(0),
            phase_fn=self._phase_fn,
        )

        batched_fn = build_qudit_expval_func(config)

        def loss(p_params):
            vals, _ = batched_fn(jnp.array(thetas), p_params)
            return jnp.sum(jnp.real(vals) ** 2)

        grad_val = jax.grad(loss)(phase_params)
        assert grad_val.shape == phase_params.shape
        assert not jnp.allclose(grad_val, 0.0)


class TestQuditPhaseBlocking:
    """The memory-bounded blocked phase computation must match the single-block result."""

    @staticmethod
    def _random_gates(n_qudits, n_gates, dims, seed):
        rng = np.random.default_rng(seed)
        gates = {}
        for i in range(n_gates):
            weight = int(rng.integers(1, 4))
            support = sorted(int(q) for q in rng.choice(n_qudits, size=weight, replace=False))
            gates[i] = [{q: int(rng.integers(1, dims[q])) for q in support}]
        gates[0].append({0: 1, 1: 1})  # two gates sharing one parameter
        return gates

    def test_block_size_helper(self):
        """Block size is at least one and shrinks with weight, samples and observables."""
        budget = 10 * _qudit_phase_bytes_per_gate(2, 100, 50)
        assert _qudit_phase_block_size(budget, 2, 100, 50) == 10
        assert _qudit_phase_block_size(budget, 1, 100, 50) > 10
        assert _qudit_phase_block_size(budget, 3, 100, 50) < 10
        assert _qudit_phase_block_size(budget, 2, 1000, 50) < 10
        assert _qudit_phase_block_size(1, 4, 10_000, 10_000) == 1

    @pytest.mark.parametrize("dims", [[3] * 6, [2, 3, 4, 5, 3, 2]])
    def test_blocked_matches_single_block(self, dims):
        """Forcing many small blocks (with padding) reproduces the single-block values and gradients."""
        n_qudits, n_gates, n_samples, n_obs = len(dims), 23, 256, 7
        gates = self._random_gates(n_qudits, n_gates, dims, seed=0)
        rng = np.random.default_rng(1)
        dims_np = _dims_to_numpy(dims, n_qudits)
        l_vecs = np.stack([rng.integers(0, dims_np) for _ in range(n_obs)])
        m_vecs = np.stack([rng.integers(0, dims_np) for _ in range(n_obs)])
        elems = np.stack([rng.integers(0, dims_np) for _ in range(3)])
        amps = rng.normal(size=3) + 1j * rng.normal(size=3)
        amps = amps / np.linalg.norm(amps)

        def phase_fn(p, z):
            return jnp.sum(p[:n_qudits] * z.astype(jnp.float32)) + p[-1]

        common = {
            "dims": dims,
            "n_qudits": n_qudits,
            "gates": gates,
            "observables": (l_vecs, m_vecs),
            "n_samples": n_samples,
            "key": jax.random.PRNGKey(7),
            "init_state_elems": elems,
            "init_state_amps": amps,
            "phase_fn": phase_fn,
        }
        # block_size 2 for weight-1 gates and 1 for heavier gates: scan path with padding
        tiny = 2.5 * _qudit_phase_bytes_per_gate(1, n_samples, n_obs) / _BYTES_PER_GB
        fn_single = build_qudit_expval_func(QuditCircuitConfig(max_memory=1.0, **common))
        fn_blocked = build_qudit_expval_func(QuditCircuitConfig(max_memory=tiny, **common))

        params = jnp.array(rng.normal(size=n_gates))
        phase_params = jnp.array(rng.normal(size=n_qudits + 1))

        for call_kwargs in [
            {},
            {"key": jax.random.PRNGKey(3), "n_samples": 128},
            {"observables": (l_vecs[:2], m_vecs[:2])},
        ]:
            ev_s, cov_s = fn_single(params, phase_params, **call_kwargs)
            ev_b, cov_b = fn_blocked(params, phase_params, **call_kwargs)
            np.testing.assert_allclose(ev_b, ev_s, atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(cov_b, cov_s, atol=1e-6, rtol=1e-4)

        def loss(fn):
            return lambda p, q: jnp.real(jnp.sum(fn(p, q)[0]))

        grad_s = jax.grad(loss(fn_single), argnums=(0, 1))(params, phase_params)
        grad_b = jax.grad(loss(fn_blocked), argnums=(0, 1))(params, phase_params)
        for g_s, g_b in zip(grad_s, grad_b):
            np.testing.assert_allclose(g_b, g_s, atol=1e-5, rtol=1e-5)

    def test_blocked_matches_exact(self):
        """The blocked estimator still agrees with the brute-force reference within MC error."""
        d, n = 3, 3
        generators = np.array([[1, 0, 2], [0, 2, 1], [1, 1, 0], [2, 0, 0], [0, 1, 1]])
        thetas = np.array([0.4, -0.3, 0.7, 0.2, -0.5])
        l_vecs = np.array([[1, 0, 2], [0, 1, 0]])
        m_vecs = np.array([[0, 1, 0], [2, 0, 1]])
        gates = _dense_rows_to_sparse(generators)
        tiny = 1.0 * _qudit_phase_bytes_per_gate(1, NUM_SAMPLES, 2) / _BYTES_PER_GB
        config = QuditCircuitConfig(
            dims=d,
            n_qudits=n,
            gates=gates,
            observables=(l_vecs, m_vecs),
            n_samples=NUM_SAMPLES,
            key=jax.random.PRNGKey(5),
            max_memory=tiny,
        )
        mc_vals, mc_cov = build_qudit_expval_func(config)(jnp.array(thetas))
        for i, (l, m) in enumerate(zip(l_vecs, m_vecs)):
            ref = qudit_expectation_brute_force(n, d, generators, thetas, l, m)
            tol = max(
                3.5 * float(np.sqrt(mc_cov[i, 0, 0])), 3.5 * float(np.sqrt(mc_cov[i, 1, 1])), 1e-5
            )
            assert np.isclose(mc_vals[i], ref, atol=tol)
