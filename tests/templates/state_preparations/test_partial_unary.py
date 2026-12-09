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
"""
Unit tests for the PartialUnaryStatePreparation template.
"""

from collections import Counter

import hint_helpers
import jax
import numpy as np
import pytest

import pennylane2 as qp
from pennylane2.decomposition import list_decomps
from pennylane2.decomposition_rules.templates.state_preparations.partial_unary import (
    _find_affine_subspace_isometry,
    _is_affine_subspace,
    _partial_unary_dense_state,
    _partial_unary_state_prep_core,
    _partial_unary_state_prep_standard_resources,
    _select_isometry,
)
from pennylane2.math import binary_matrix_rank, ceil_log2
from pennylane2.templates.state_preparations.partial_unary import (
    PartialUnaryStatePreparation,
    PUIsometryFinder,
)
from pennylane2.testing import assert_valid, assert_valid_decomp_rule
from pennylane2.typing import Complex, Float, Wire
from pennylane2.wires import Wires


def random_distinct_integers(high, size, rng):
    if high < 2**25:
        return rng.choice(high, size=size, replace=False)

    samples = set()
    if high < 2**64:
        while len(samples) < size:
            samples.add(int(rng.integers(high)))
    else:
        # This works but it sacrifices uniformity of the distribution and only work for powers of 2
        assert high.bit_count() == 1
        split = 2 ** (high.bit_length() // 2)
        smaller_0 = random_distinct_integers(split, size=size, rng=rng).astype(object)
        smaller_1 = random_distinct_integers(high // split, size=size, rng=rng).astype(object)
        return smaller_0 + smaller_1 * split

    return np.array(list(samples), dtype=int)


class TestPUIsometryFinder:
    """Tests for the isometry finding algorithm in PUIsometryFinder."""

    def test_error_for_duplicate_basis_states(self):
        """Test that an error is raised if there are duplicate basis states."""
        match = "must be unique, got 3 basis states but just 2 distinct"
        with pytest.raises(ValueError, match=match):
            PUIsometryFinder([125012, 9251, 9251], 100)

    def test_error_for_too_few_states(self):
        """Test that an error is raised if there are less than two basis states."""
        match = "At least two basis states are required"
        with pytest.raises(ValueError, match=match):
            PUIsometryFinder([125012], 100)

    def test_error_for_too_few_qubits(self):
        """Test that an error is raised if there are zero or less qubits."""
        match = "n_qubits must be a positive integer"
        with pytest.raises(ValueError, match=match):
            PUIsometryFinder([125012, 2, 9, 9251], 0)
        with pytest.raises(ValueError, match=match):
            PUIsometryFinder([125012, 2, 9, 9251], -20)
        with pytest.raises(ValueError, match=match):
            PUIsometryFinder([125012, 2, 9, 9251], 20.0)

    @pytest.mark.parametrize(
        "num_entries, n, expected",
        [
            # num_entries, n, [n, n_subspace, n_r, m, len(tableau), _packed_dtype, _word]
            (2, 2, [2, 1, 1, 1, 2, np.uint64, np.uint64]),
            (2, 8, [8, 1, 7, 2, 2, np.uint64, np.uint64]),
            (2, 65, [65, 1, 64, 2, 2, object, int]),
            (100, 71, [71, 7, 64, 64, 100, object, int]),
            (3, 3, [3, 2, 1, 1, 3, np.uint64, np.uint64]),
            (4, 8, [8, 2, 6, 4, 4, np.uint64, np.uint64]),
            (15, 5, [5, 4, 1, 1, 15, np.uint64, np.uint64]),
            (23, 29, [29, 5, 24, 16, 23, np.uint64, np.uint64]),
            (7, 65, [65, 3, 62, 7, 7, object, int]),
            (112563, 100, [100, 17, 83, 64, 112563, object, int]),
        ],
    )
    def test_sizes(self, num_entries, n, expected, seed):
        """Test that the qubit count, subspace register size, remainder register size,
        target/max batch size, tableau size and data types are all initialized correctly."""
        rng = np.random.default_rng(seed)
        states = random_distinct_integers(2**n, num_entries, rng)
        iso_finder = PUIsometryFinder(states, n)
        specs = [
            getattr(iso_finder, attr)
            for attr in ["n", "n_subspace", "n_r", "m", "_packed_dtype", "_word"]
        ]
        specs.insert(-2, len(iso_finder.tableau))
        assert specs == expected

    @pytest.mark.parametrize("num_entries, n", [(2, 1), (3, 2), (4, 2), (7, 3), (4097, 13)])
    def test_sizes_many_states(self, num_entries, n, seed):
        """Test that the qubit count, subspace register size, remainder register size,
        target/max batch size, tableau size and data types are all initialized correctly."""
        rng = np.random.default_rng(seed)
        states = np.arange(2**n)
        rng.shuffle(states)
        states = states[:num_entries]
        iso_finder = PUIsometryFinder(states, n)
        specs = [
            getattr(iso_finder, attr)
            for attr in ["n", "n_subspace", "n_r", "m", "_packed_dtype", "_word"]
        ]
        specs.insert(-2, len(iso_finder.tableau))
        assert specs == [n, n, 0, 0, num_entries, np.uint64, np.uint64]

    def _validate_circuit_structure(self, circuit, fanout_bits, iso_finder, num_entries):
        """Validate that the structure of a circuit returned by ``find_isometry`` is correct."""
        n_subspace, n, m = iso_finder.n_subspace, iso_finder.n, iso_finder.m
        batch_size = 0
        seen_fanouts = 0
        for _type, *data in circuit:

            if _type == 0:
                assert len(data) == 4
                assert all(isinstance(d, int) for d in data)
                assert data[2:] == [0, 0]  # Dummy values
                k_start, k = data[:2]
                assert 0 <= k_start < k <= num_entries
                assert k - k_start == batch_size
                batch_size = 0

            elif _type == 1:
                assert len(data) == 4
                assert all(isinstance(d, int) for d in data)
                assert data[1] == seen_fanouts
                seen_fanouts += 1
                assert data[2:] == [0, 0]  # Dummy values
                assert n_subspace <= data[0] < n
                batch_size += 1
                assert batch_size <= m

            elif _type == 2:
                assert len(data) == 4
                assert all(isinstance(d, int) for d in data)
                assert all(n_subspace <= d < n for d in data[:2])
                assert data[2:] == [0, 0]  # Dummy values

            elif _type == 3:
                assert len(data) == 4
                assert all(isinstance(d, int) for d in data)
                assert all(n_subspace <= d < n for d in data[:3])
                assert 0 <= data[3] <= 1

            else:
                raise AssertionError(
                    "Expected the first entry in each circuit structure object to be an integer"
                    f"between 0 and 3 (incl.), but got {_type}"
                )

        assert np.shape(fanout_bits) == (seen_fanouts, n - 1)

    def _validate_circuit_ops(self, circuit, fanout_bits, iso_finder, basis_states):
        """Validate that the a circuit returned by ``find_isometry`` implements the right
        isometry."""
        n_subspace = iso_finder.n_subspace

        # Load the final states
        final_states = list(map(int, iso_finder.tableau))
        states = np.array(
            # pylint: disable-next=protected-access
            [[(val >> s) & iso_finder._one for s in iso_finder._shifts] for val in final_states]
        ).astype(np.int8)
        # Transform the final states back
        for _type, *data in reversed(circuit):
            if _type == 0:
                k_start, k = data[:2]
                batch = k - k_start
                control_bits = qp.math.int_to_binary(np.arange(k_start, k), n_subspace)
                # Broadcasted version of `apply_multi_controlled_x`.
                # A row is flipped iff all control bits match control_values
                match = np.all(states[None, :, :n_subspace] == control_bits[:, None, :], axis=2)
                states[:, np.arange(n_subspace, batch + n_subspace)] ^= match.astype(np.int8).T
            elif _type == 1:
                control, bit_pointer = data[:2]
                bits = fanout_bits[bit_pointer]
                ctrl_bits = states[:, control]  # rows where the control is active
                # Bit indices that need to be flipped. Need to take into account that ``bits`` does
                # not contain the control bit itself.
                target_bits = np.concatenate(
                    [np.where(bits[:control])[0], np.where(bits[control:])[0] + (control + 1)]
                )
                states[:, target_bits] ^= ctrl_bits[:, None]
            elif _type == 2:
                w0, w1 = data[:2]
                states[:, [w0, w1]] = states[:, [w1, w0]]

            elif _type == 3:
                *wires, second_ctrl_val = data
                control, target = np.array(wires[:2]), wires[2]
                # A row is flipped iff all control bits match control_values
                match = np.all(states[:, control] == np.array([1, second_ctrl_val]), axis=1)
                states[:, target] ^= match.astype(np.int8)

        # Compute target state bit tableau
        target_states = np.array(
            [
                # pylint: disable-next=protected-access
                [(int(val) >> s) & iso_finder._one for s in iso_finder._shifts]
                for val in basis_states
            ]
        ).astype(np.int8)
        assert np.allclose(target_states, states)

    @pytest.mark.parametrize(
        "num_entries, n",
        [(2, 2), (2, 8), (2, 65), (3, 3), (4, 8), (15, 5), (23, 29), (7, 65), (1563, 100)],
    )
    def test_find_isometry(self, num_entries, n, seed):
        """Test the main method ``find_isometry``."""
        # pylint: disable=protected-access
        rng = np.random.default_rng(seed)
        states = random_distinct_integers(2**n, num_entries, rng)
        iso_finder = PUIsometryFinder(states, n)
        circuit, fanout_bits, bijection = iso_finder.find_isometry()

        # Validate the internal tableau state:
        # All remainder qubits are zeroed everywhere
        assert np.all((iso_finder.tableau & iso_finder.rem_mask) == iso_finder._zero)
        # The cached version of this also is correct
        assert np.all(iso_finder._in_subspace)
        assert iso_finder._n_not_subspace == 0
        # The subspace qubits are enumerating the num_entries integers specified in the bijection
        assert np.allclose(
            (iso_finder.tableau >> iso_finder._nr_shift)[np.array(list(bijection.keys()))],
            np.array(list(bijection.values())),
        )

        # Validate circuit structure:
        self._validate_circuit_structure(circuit, fanout_bits, iso_finder, num_entries)
        self._validate_circuit_ops(circuit, fanout_bits, iso_finder, states)

    def test_find_isometry_without_remainder_register(self):
        """The identity isometry is returned when the subspace occupies the full register."""
        iso_finder = PUIsometryFinder([2, 0, 1], 2)

        circuit, fanout_bits, bijection = iso_finder.find_isometry()

        assert circuit == []
        assert fanout_bits.shape == (0, 1)
        assert bijection == {0: 2, 1: 0, 2: 1}

    def test_toffoli_may_use_subspace_control(self):
        """A fallback Toffoli may distinguish rows using a subspace qubit."""
        iso_finder = PUIsometryFinder([0b0010, 0b0110, 0b1000], 4)
        circuit, _, _ = iso_finder.find_isometry()
        toffolis = [data for op_type, *data in circuit if op_type == 3]

        assert toffolis
        assert any(data[1] < iso_finder.n_subspace for data in toffolis)


class TestAffineSubspaceIsometry:
    """Tests for the Clifford-only affine-support fast path."""

    @staticmethod
    def _apply_circuit(states, circuit, n):
        states = list(map(int, states))
        for op_type, *data in circuit:
            if op_type == "X":
                mask = 1 << (n - 1 - data[0])
                states = [state ^ mask for state in states]
            elif op_type == "CNOT":
                control, target = data
                control_mask = 1 << (n - 1 - control)
                target_mask = 1 << (n - 1 - target)
                states = [
                    state ^ target_mask if state & control_mask else state for state in states
                ]
            else:
                w0, w1 = data[0]
                mask0, mask1 = 1 << (n - 1 - w0), 1 << (n - 1 - w1)
                states = [
                    state ^ mask0 ^ mask1 if bool(state & mask0) != bool(state & mask1) else state
                    for state in states
                ]
        return states

    def test_affine_support_maps_to_subspace(self):
        """An affine support of minimal dimension maps into the subspace using Clifford gates."""
        n, n_subspace = 8, 3
        anchor = 0b10110110
        basis = (0b11001001, 0b00110111, 0b01011100)
        states = []
        for mask in range(2**n_subspace):
            state = anchor
            for j, vector in enumerate(basis):
                if (mask >> j) & 1:
                    state ^= vector
            states.append(state)

        circuit, bijection = _find_affine_subspace_isometry(states, n, n_subspace)
        assert all(op_type in {"X", "CNOT", "SWAP"} for op_type, *_ in circuit)

        mapped = self._apply_circuit(states, circuit, n)
        assert all((state & ((1 << (n - n_subspace)) - 1)) == 0 for state in mapped)
        assert [state >> (n - n_subspace) for state in mapped] == [
            bijection[i] for i in range(len(states))
        ]

    def test_non_affine_support_falls_back(self):
        """Support with affine rank above the subspace width does not use the fast path."""
        assert _find_affine_subspace_isometry([0, 1, 2, 4], 4, 2) is None

    def test_affine_decomposition_omits_qrom_and_toffoli(self):
        """The decomposition emits no non-Clifford isometry operations for affine support."""
        coefficients = np.ones(4) / 2
        indices = (0b1010, 0b0110, 0b1001, 0b0101)

        with qp.queuing.AnnotatedQueue() as queue:
            _partial_unary_state_prep_core(coefficients, range(4), indices, work_wires=[4])

        ops = [wrapped.obj for wrapped in queue]
        assert not any(isinstance(op, (qp.QROM, qp.MultiControlledX)) for op in ops)
        assert any(isinstance(op, qp.CNOT) for op in ops)

    def test_resource_model_caps_batches_and_accounts_for_excess_wires(self):
        """Resource heuristics cap QROM widths and account for the enlarged register."""
        # Four states with affine rank 3, so the generic (non-Clifford) resource model applies.
        indices = (0, 1, 2, 4)
        coefficients = np.ones(4) / 2
        base = _partial_unary_state_prep_standard_resources(
            coefficients, range(4), indices, work_wires=[4]
        )
        excess = _partial_unary_state_prep_standard_resources(
            coefficients, range(4), indices, work_wires=range(4, 9)
        )

        assert len(base) == 8
        assert len(excess) == 10
        assert {len(rep.target_wires) for rep in base if isinstance(rep, qp.QROM)} == {1, 2}
        assert {len(rep.target_wires) for rep in excess if isinstance(rep, qp.QROM)} == {1, 2, 3, 4}
        assert base[qp.SWAP] == 4
        assert excess[qp.SWAP] == 8

    def test_affine_resource_params_avoid_dynamic_allocation(self):
        """Affine support requests no dynamically allocated work wires."""
        op = PartialUnaryStatePreparation(
            np.ones(4) / 2,
            wires=range(4),
            indices=(0b0000, 0b0011, 0b1100, 0b1111),
            work_wires=(),
        )
        [rule] = list_decomps(PartialUnaryStatePreparation)

        assert _is_affine_subspace(op.indices, 2)
        assert rule.is_applicable(**op.arguments)
        assert rule.get_work_wire_spec(**op.arguments).total == 0


def _is_binary(x: np.ndarray) -> bool:
    """Return whether all entries of a numpy array are binary."""
    return set(x.flat).issubset({0, 1})


def _random_regular_matrix(n, random_ops, seed: int):
    """Create a random regular (=non-singular) binary matrix.
    This is done by performing random row additions on the identity matrix, preserving
    the regularity of the identity matrix itself.

    In the picture of quantum circuits, we are computing the parity matrix of a random CNOT
    circuit.
    """
    rng = np.random.default_rng(seed)
    P = np.eye(n, dtype=int)
    for _ in range(random_ops):
        i, j = random_distinct_integers(n, 2, rng)  # Random pair of rows
        P[i] += P[j]  # Add second sampled row to first sampled row
    return P % 2  # Make into binary matrix


def random_distinct_bitstrings(num_bits, num_strings, seed, full_rank=False):
    """Create a numpy array of ``num_strings`` distinct bit strings of
    length ``num_bits``. The output size is ``(num_bits, num_strings)``,
    i.e. the bit strings are stored as columns.
    If ``full_rank=True`` is specified in addition, make sure that the bits span the full
    space of ``num_bits`` bit strings.

    """
    rng = np.random.default_rng(seed)

    # Sample fewer unconstrained bit strings if we want full rank. We will insert a regular random
    # matrix to ensure the full rank.
    num_samples = num_strings - num_bits if full_rank else num_strings
    # Sample random integers
    ints = random_distinct_integers(2**num_bits, num_samples, rng)
    # Convert integers to bitstrings
    bitstrings = ((ints[:, None] >> np.arange(num_bits - 1, -1, -1)[None, :]) % 2).T

    if full_rank:
        # If we want full rank, we sample a random regular matrix and shuffle it into the
        # unconstrained random samples from above
        assert num_strings >= num_bits
        regular_part = _random_regular_matrix(num_bits, random_ops=num_bits**2, seed=seed)
        bitstrings = np.concatenate([regular_part, bitstrings], axis=1)
        rng.shuffle(bitstrings, axis=1)

    if full_rank:
        assert binary_matrix_rank(bitstrings) == num_bits
    return bitstrings


def assert_pui_correctness(rule, coefficients, indices, wire_specs):
    """Run a correctness test for PartialUnaryStatePreparation that checks that the correct
    state is being prepared."""
    wires, work_wires, num_device_wires = wire_specs
    num_wires = len(wires)
    num_work_wires = len(work_wires)

    @qp.qnode(qp.device("lightning.qubit", wires=num_device_wires))
    @qp.transforms.resolve_dynamic_wires(min_int=num_wires + num_work_wires)
    def func():
        # Make sure that the output state length is at least 2**num_wires
        rule(coefficients, wires=wires, indices=indices, work_wires=work_wires)
        return qp.state()

    # run test once with qjit, once without
    for _qjit in [False, True]:
        if _qjit:
            from catalyst.device.decomposition import catalyst_decompose

            gate_set = {
                "MultiplexerStatePreparation",
                "ForLoop",
                "Cond",
                "CNOT",
                "PauliX",
                "MultiControlledX",
                "QROM",
            }
            func = qp.qjit(
                catalyst_decompose(func, capabilities=None, target_gates=gate_set), capture=False
            )

        out_state = func()
        # We infer the total and aux wire counts from the state shape, because small-scale
        # edge cases often have fewer work wires than the general case.
        num_all_used_wires = ceil_log2(out_state.shape[0])
        num_aux_wires = num_all_used_wires - num_wires
        for _ in range(num_aux_wires):
            assert np.allclose(out_state[1::2], 0.0)
            out_state = out_state[::2]
        # Arrange state vector for the custom randomized target wire ordering
        out_state = qp.math.expand_vector(out_state, range(num_wires), wires)
        assert np.allclose([out_state[key] for key in indices], coefficients)


class TestPartialUnaryStatePreparation:
    """Test the quantum template ``PartialUnaryStatePreparation``."""

    def make_random_data(self, num_wires, num_entries, seed):
        """Produce some random input data for ``PartialUnaryStatePreparation`` with given specs."""
        rng = np.random.default_rng(seed)
        coefficients = rng.random(num_entries)
        coefficients /= np.linalg.norm(coefficients)
        indices = tuple(rng.choice(2**num_wires, size=num_entries, replace=False))
        return coefficients, indices

    def test_complex_coefficients_on_non_affine_support(self):
        """The generic PUI path preserves arbitrary relative phases."""
        indices = (0, 3, 7, 17, 25)
        coefficients = np.array([1, 1j, -2, -2j, 3], dtype=complex)
        coefficients /= np.linalg.norm(coefficients)
        assert _find_affine_subspace_isometry(indices, 5, 3) is None

        dev = qp.device("default.qubit", wires=7)

        @qp.qnode(dev)
        def circuit():
            PartialUnaryStatePreparation(coefficients, range(5), indices, [5, 6])
            return qp.state()

        target = np.zeros(32, dtype=complex)
        target[list(indices)] = coefficients
        assert np.allclose(circuit()[::4], target)

    @pytest.mark.parametrize("coefficient", [1.0, -1.0, 1j, np.exp(0.7j)])
    def test_single_index_global_phase(self, coefficient):
        """Test that the phase of the coefficient is applied for a single index."""
        coefficients = np.array([coefficient])
        dev = qp.device("default.qubit", wires=3)

        @qp.qnode(dev)
        def circuit():
            PartialUnaryStatePreparation(coefficients, range(3), (5,), [])
            return qp.state()

        target = np.zeros(8, dtype=complex)
        target[5] = coefficient
        assert np.allclose(circuit(), target)

    def test_isometry_is_cached(self):
        """Test that the isometry is found only once when the decomposition of the same
        operator is applied repeatedly, and found again for a different operator."""
        coefficients, indices = np.ones(5) / np.sqrt(5), (0, 3, 7, 17, 25)
        [rule] = list_decomps(PartialUnaryStatePreparation)
        _select_isometry.cache_clear()

        queues = []
        for _ in range(2):
            with qp.queuing.AnnotatedQueue() as q:
                rule(coefficients, wires=range(5), indices=indices, work_wires=[5, 6])
            queues.append(q.queue)

        info = _select_isometry.cache_info()
        assert info.misses == 1 and info.hits >= 1
        assert len(queues[0]) == len(queues[1])
        assert all(qp.equal(op0, op1) for op0, op1 in zip(*queues))

        rule(coefficients, wires=range(5), indices=(0, 3, 7, 17, 26), work_wires=[5, 6])
        assert _select_isometry.cache_info().misses == 2
        # The same indices on a different number of wires require a different isometry
        rule(coefficients, wires=range(6), indices=indices, work_wires=[6, 7])
        assert _select_isometry.cache_info().misses == 3

        for num_wires in [5, 6]:
            cached = _select_isometry(indices, num_wires, 3)
            fresh = _select_isometry.__wrapped__(indices, num_wires, 3)
            assert all(np.array_equal(c, f) for c, f in zip(cached, fresh, strict=True))

        circuit, fanout_bits, bijection, _ = _select_isometry(indices, 5, 3)
        assert circuit.shape[1] == 5
        assert not circuit.flags.writeable
        assert not fanout_bits.flags.writeable
        assert bijection.shape == (len(indices),)
        assert not bijection.flags.writeable

    @pytest.mark.catalyst
    def test_on_demand_decomposition_with_list_indices(self):
        """Test that on-demand rules accept indices reconstructed from MLIR as a list."""
        indices = (0, 3, 7, 17, 25)
        coefficients = np.arange(1, 6) / np.sqrt(55)

        @qp.qjit(collect_decomp_rules=False)
        @qp.qnode(qp.device("lightning.qubit", wires=7))
        def circuit(values):
            PartialUnaryStatePreparation(values, range(5), indices, work_wires=(5, 6))
            return qp.state()

        expected = np.zeros(128)
        expected[np.array(indices) << 2] = coefficients
        assert qp.math.allclose(circuit(coefficients), expected)

    @pytest.mark.parametrize(
        "coefficients, state_type",
        [
            (np.array([1, -1, 2, -2, 3]) / np.sqrt(19), Float),
            (np.array([1, 1, 2, 2, 3]), Float),
            (np.array([1, 1j, -2, -2j, 3]) / np.sqrt(19), Complex),
        ],
    )
    def test_multiplexer_dtype_follows_coefficients(self, coefficients, state_type):
        """Test that the MultiplexerStatePreparation in the decomposition is real-valued
        for real-valued coefficients and complex-valued for complex-valued coefficients."""
        op = PartialUnaryStatePreparation(coefficients, range(5), (0, 3, 7, 17, 25), [5, 6])
        [rule] = list_decomps(PartialUnaryStatePreparation)
        resources = rule.compute_resources(**op.arguments).gate_counts
        assert qp.MultiplexerStatePreparation(state_type[8], wires=Wire[3]) in resources
        assert_valid_decomp_rule(op, rule)

    @pytest.mark.parametrize(
        "bijection, expected",
        [
            ({0: 1, 1: 0}, [2, 1]),
            ({0: 2, 1: 0, 2: 1}, [2, 3, 1, 0]),
            ({0: 4, 1: 0, 2: 2, 3: 6, 4: 1}, [2, 5, 3, 0, 1, 0, 4, 0]),
        ],
    )
    @pytest.mark.parametrize("complex_coefficients", [False, True])
    @pytest.mark.catalyst
    def test_dense_state_gather(self, bijection, expected, complex_coefficients):
        """Gather places coefficients at their mapped positions and fills unused positions with zero."""
        catalyst = pytest.importorskip("catalyst")
        n_subspace = ceil_log2(len(expected))
        coefficients = jax.numpy.arange(1, len(bijection) + 1, dtype=float)
        expected = jax.numpy.array(expected, dtype=float)
        if complex_coefficients:
            coefficients = coefficients * (1 + 1j)
            expected = expected * (1 + 1j)

        def dense_state(values):
            return _partial_unary_dense_state(values, bijection, n_subspace)

        compiled = catalyst.qjit(dense_state, capture=True)

        assert qp.math.allclose(dense_state(coefficients), expected)
        assert qp.math.allclose(compiled(coefficients), expected)

    @pytest.mark.jax
    @pytest.mark.usefixtures("enable_and_disable_capture")
    @pytest.mark.parametrize("provide_work_wires", [False, True])
    @pytest.mark.parametrize(
        "num_wires, num_entries",
        [(2, 1), (2, 2), (2, 4), (4, 3), (4, 6), (10, 3), (10, 10), (10, 137), (13, 1421)],
    )
    def test_standard_validity(self, num_wires, num_entries, seed, provide_work_wires):
        """Test that PartialUnaryStatePreparation is a valid PennyLane operator."""
        coefficients, indices = self.make_random_data(num_wires, num_entries, seed)
        wires = list(range(num_wires))
        if provide_work_wires:
            num_work_wires = max(qp.math.ceil_log2(num_entries) - 1, 1)
            work_wires = tuple(range(num_wires, num_wires + num_work_wires))
        else:
            work_wires = ()

        op = PartialUnaryStatePreparation(
            coefficients, wires, indices=indices, work_wires=work_wires
        )
        assert_valid(op, skip_differentiation=True)

    @pytest.mark.parametrize(
        "coeffs", [Complex[15], Float[15], np.arange(15) / np.linalg.norm(np.arange(15))]
    )
    @pytest.mark.parametrize("wires", [Wire[9], Wires(range(9))])
    @pytest.mark.parametrize("work_wires", [Wire[0], Wire[4], (), Wires(range(10, 14))])
    def test_abstract_init(self, coeffs, wires, work_wires):
        """Test that PartialUnaryStatePreparation can be initialized with abstract inputs."""
        indices = tuple(range(15))
        op = PartialUnaryStatePreparation(coeffs, wires, indices=indices, work_wires=work_wires)
        assert len(op.wires) == 9
        assert len(op.coefficients) == 15
        assert len(op.indices) == 15

    @pytest.mark.capture
    @pytest.mark.parametrize("num_wires, num_entries", [(5, 6), (6, 11), (8, 20), (10, 137)])
    def test_branch_prob_hints(self, num_wires, num_entries, seed):
        """Test that the conditionals in the isometry loop carry ``branch-prob`` hints that
        reproduce the number of operations of each type, and of partial unary iterators of each
        batch size."""

        coefficients, indices = self.make_random_data(num_wires, num_entries, seed)
        num_work_wires = max(ceil_log2(num_entries) - 1, 1)
        work_wires = list(range(num_wires, num_wires + num_work_wires))
        plxpr = jax.make_jaxpr(
            lambda: _partial_unary_state_prep_core(
                coefficients, range(num_wires), indices, work_wires
            )
        )()
        ops = qp.testing.plxpr_to_tape(plxpr.jaxpr, plxpr.consts).operations

        qroms = [op for op in ops if isinstance(op, qp.QROM)]
        type_counts = np.array(
            [
                len(qroms),
                sum(isinstance(getattr(op, "base", None), qp.MultiX) for op in ops),
                sum(isinstance(op, qp.SWAP) for op in ops),
                sum(isinstance(op, qp.MultiControlledX) for op in ops),
            ]
        )
        batch_counts = Counter(len(op.target_wires) for op in qroms)
        # Branches are registered in ascending batch-size order; keep that pairing so a swap
        # of probabilities between sizes fails the test.
        expected_batch_probs = tuple(batch_counts[b] / len(qroms) for b in sorted(batch_counts))

        hints = hint_helpers.cond_hints(plxpr.jaxpr)
        assert len(hints) == 2
        assert hints[0] == pytest.approx((*(type_counts / np.sum(type_counts)), 0.0))
        # Last entry is the empty otherwise branch
        assert hints[1][:-1] == pytest.approx(expected_batch_probs)
        assert hints[1][-1] == 0.0

    @pytest.mark.catalyst
    @pytest.mark.parametrize(
        "provide_work_wires",
        [
            pytest.param(
                False,
                marks=pytest.mark.pl2do(
                    reason="Dynamic wire allocation together with for_loop iteration (used in QROM) is not supported yet. See epic [sc-130789]"
                ),
            ),
            True,
        ],
    )
    @pytest.mark.parametrize(
        "num_wires,num_entries",
        [
            (3, 1),
            (3, 2),
            (3, 3),
            (4, 3),
            (4, 15),
            (5, 4),
            (5, 21),
            (7, 63),
            (8, 32),
            (12, 128),
            (14, 16),
        ],
    )
    def test_decomposition_prepares_state(self, num_wires, num_entries, seed, provide_work_wires):
        """Test that the decomposition of PartialUnaryStatePreparation actually prepares the desired state."""
        coefficients, indices = self.make_random_data(num_wires, num_entries, seed=seed)
        needed_work_wires = max(qp.math.ceil_log2(num_entries) - 1, 1)
        if provide_work_wires:
            num_work_wires = needed_work_wires
        else:
            num_work_wires = 0

        wires = list(range(num_wires))
        rng = np.random.default_rng(seed)
        rng.shuffle(wires)

        work_wires = list(range(num_wires, num_wires + num_work_wires))
        rng.shuffle(work_wires)
        op = PartialUnaryStatePreparation(coefficients, wires, indices, work_wires)
        [rule] = list_decomps(PartialUnaryStatePreparation)
        assert rule.is_applicable(**op.arguments)

        wire_specs = wires, work_wires, num_wires + needed_work_wires
        assert_pui_correctness(rule, coefficients, indices, wire_specs)

    @pytest.mark.catalyst
    @pytest.mark.parametrize(
        "num_wires, num_entries, num_work_wires", [(7, 5, 15), (3, 2, 6), (4, 14, 8)]
    )
    def test_decomposition_correct_many_work(self, num_wires, num_entries, num_work_wires, seed):
        """Test that the decomposition of PartialUnaryStatePreparation actually
        prepares the desired state, also for too many work wires."""

        coefficients, indices = self.make_random_data(num_wires, num_entries, seed=seed)
        wires = list(range(num_wires))
        rng = np.random.default_rng(seed)
        rng.shuffle(wires)

        work_wires = list(range(num_wires, num_wires + num_work_wires))
        rng.shuffle(work_wires)
        op = PartialUnaryStatePreparation(coefficients, wires, indices, work_wires)

        [rule] = list_decomps(PartialUnaryStatePreparation)
        assert rule.is_applicable(**op.arguments)

        wire_specs = wires, work_wires, num_wires + num_work_wires
        assert_pui_correctness(rule, coefficients, indices, wire_specs)

    def test_input_validation(self):
        """Test that validation errors are raise for invalid inputs."""
        non_unique_indices = (0, 4, 1, 2, 0, 6, 4)
        coeffs = np.ones(len(non_unique_indices))
        wires = [0, 1, 2, 3]
        with pytest.raises(ValueError, match="must be unique"):
            PartialUnaryStatePreparation(coeffs, wires, non_unique_indices, [])

        unique_indices = (0, 4, 1, 2, 3, 6, 8)
        too_many_coeffs = np.ones(len(unique_indices) + 1)
        with pytest.raises(ValueError, match="number of coefficients and the number of state"):
            PartialUnaryStatePreparation(too_many_coeffs, wires, unique_indices, [])

        unique_indices = (0, 4, 1, 2, 3, 6, 63)
        with pytest.raises(ValueError, match=r"must be smaller than 2\*\*len\(wires\)=16"):
            PartialUnaryStatePreparation(coeffs, wires, unique_indices, [])

        unique_indices = (0, -4, 1, 2, 3, 6, 10)
        with pytest.raises(ValueError, match=r"must be positive"):
            PartialUnaryStatePreparation(coeffs, wires, unique_indices, [])

        with pytest.raises(ValueError, match="At least one state index"):
            PartialUnaryStatePreparation(np.array([]), wires, (), [])

        with pytest.raises(TypeError, match="must be integers"):
            PartialUnaryStatePreparation(np.ones(2) / np.sqrt(2), wires, (0, 1.5), [])

        with pytest.raises(ValueError, match="must not overlap"):
            PartialUnaryStatePreparation(np.ones(2) / np.sqrt(2), wires, (0, 1), [3, 4])

        with pytest.raises(ValueError, match="indices must be a tuple of ints"):
            PartialUnaryStatePreparation(np.ones(2) / np.sqrt(2), wires, [0, 1], [])

        with pytest.raises(ValueError, match="indices must be a tuple of ints"):
            PartialUnaryStatePreparation(np.ones(2) / np.sqrt(2), wires, np.array([0, 1]), [])
