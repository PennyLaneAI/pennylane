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
Unit tests for the SumOfSlatersPrep template.
"""

import copy
from itertools import combinations, product

import hint_helpers
import jax
import numpy as np
import pytest
from jax import numpy as jnp

import pennylane2 as qp
from pennylane2 import math
from pennylane2.decomposition import list_decomps
from pennylane2.decomposition_rules.templates.state_preparations.sum_of_slaters import (
    _sos_state_prep_with_wires,
    sos_state_prep_standard,
)
from pennylane2.math import binary_matrix_rank, ceil_log2
from pennylane2.templates.state_preparations.sum_of_slaters import (
    SumOfSlatersPrep,
    _columns_differ,
    _find_ell,
    _find_single_w,
    _preprocess,
    _select_sos_row_ids,
    _select_sos_row_ids_cached,
    _sos_encoding_size,
    compute_sos_encoding,
    select_sos_rows,
)
from pennylane2.testing import assert_valid, assert_valid_decomp_rule
from pennylane2.typing import Complex, Float, Int, Wire
from pennylane2.wires import Wires


def _is_binary(x: np.ndarray) -> bool:
    """Return whether all entries of a numpy array are binary."""
    return set(x.flat).issubset({0, 1})


def random_distinct_integers(high, size, rng):

    if high < 2**25:
        return rng.choice(high, size=size, replace=False)

    samples = set()
    while len(samples) < size:
        samples.add(int(rng.integers(high)))
    return np.array(list(samples), dtype=int)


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

    assert _columns_differ(bitstrings)  # Validate that columns are distinct

    if full_rank:
        assert binary_matrix_rank(bitstrings) == num_bits
    return bitstrings


class TestHelperFunctions:

    @pytest.mark.parametrize(
        "bits, expected",
        [
            (np.eye(2, dtype=int), True),
            (np.array([[0, 1], [1, 1]]), True),
            (np.array([[0, 1], [0, 1]]), True),
            (np.array([[0, 0], [1, 1]]), False),
            (np.array([[0, 0, 0], [0, 0, 1], [0, 1, 1]]), True),
            (np.eye(64, dtype=int), True),
            (np.eye(65, dtype=int), True),
        ],
    )
    def test_columns_differ(self, bits, expected):
        """Test the _columns_differ helper function."""
        assert _columns_differ(bits) is expected

    @pytest.mark.parametrize(
        "bits ",
        [
            np.array([[0, 0, 1, 1], [0, 1, 0, 1]]),
            np.array([[0, 0, 1], [0, 1, 0]]),
            np.array([[0, 0, 1, 1], [0, 0, 1, 0], [0, 1, 1, 1]]),
        ],
    )
    def test_select_sos_rows_need_all_rows(self, bits):
        """Test that select_sos_rows correctly selects all rows if they are all needed to
        discrimnate the columns of the input"""
        selectors, new_bits = select_sos_rows(bits)
        assert set(selectors) == set(range(len(bits)))  # all rows are needed
        assert np.allclose(new_bits, bits)

    @pytest.mark.parametrize(
        "bits, skip_rows",
        [
            (np.array([[1], [0], [1], [1]]), [1, 2, 3]),
            (np.array([[1, 0], [1, 1]]), [1]),
            (np.array([[0, 0, 1, 1], [0, 1, 1, 1], [0, 1, 0, 1]]), [1]),
            (np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]]), [2]),
            (np.array([[0, 0, 1, 1], [0, 0, 1, 0], [0, 1, 1, 0]]), [1]),
            (
                np.array(
                    [
                        [0, 0, 0, 0, 1, 1, 1, 1],
                        [0, 0, 1, 1, 0, 0, 1, 1],
                        [0, 1, 0, 1, 0, 1, 0, 1],
                        [0, 1, 1, 1, 1, 1, 1, 1],
                    ]
                ),
                [3],
            ),
            (
                np.array(
                    [
                        [0, 0, 1, 1],
                        [0, 1, 1, 1],
                        [1, 1, 1, 1],
                        [0, 0, 0, 1],
                        [1, 0, 1, 0],
                        [0, 0, 1, 1],
                    ]
                ),
                [1, 2, 3, 5],
            ),
            (
                np.array(
                    [
                        [0, 0, 1, 1],
                        [1, 0, 1, 0],
                        [0, 1, 1, 1],
                        [1, 1, 1, 1],
                        [0, 0, 0, 1],
                        [0, 0, 1, 1],
                        [0, 0, 0, 1],
                    ]
                ),
                [2, 3, 4, 5, 6],
            ),
            (
                np.array(
                    [
                        [0, 1, 1, 1],
                        [1, 1, 1, 1],
                        [0, 0, 0, 1],
                        [0, 0, 1, 1],
                        [0, 0, 1, 1],
                        [1, 0, 1, 0],
                        [0, 0, 0, 1],
                    ]
                ),
                [0, 1, 2, 4, 6],
            ),
        ],
    )
    def test_select_sos_rows_need_only_few_rows(self, bits, skip_rows):
        """Test that select_sos_rows correctly selects a subset of rows if they are not all needed to
        discrimnate the columns of the input"""
        selectors, new_bits = select_sos_rows(bits)
        assert set(selectors) == set(range(len(bits))) - set(skip_rows)
        assert np.allclose(new_bits, bits[np.array(selectors)])

    @pytest.mark.parametrize(
        "r, len_N, len_M, seed",
        [
            (5, 2, 4, 9214),
            (9, 10, 13, 214),
            (16, 8, 2, 1),
            (16, 0, 2, 10),
            (16, 31, 0, 12),
        ],
    )
    def test_find_ell(self, r, len_N, len_M, seed):
        """Test that _find_ell can find a vector spanned by a given basis that is not colliding
        with any vector in a combination of two existing sets of bitstrings, set_M and set_N.

        set_M is supposed to consists of any distinct bitstrings that can be spanned by all but
        the last basis vector. set_N in turn consists of bitstrings that require the last basis
        vector in their decomposition.

        For example, we might have
        basis =
        | 1 0 0 0 |
        | 0 1 0 1 |
        | 0 0 0 1 |
        | 0 0 1 0 |

        as well as
        set_M =        set_N =
        | 1 1 0 1 |      | 1 |
        | 1 0 1 0 |      | 0 |
        | 0 0 0 0 |      | 1 |
        | 0 0 0 1 |      | 0 |

        We see that set_M consists of columns composed from the first two columns of basis.
        set_N however requires the last column of basis, which we call v_r.
        The task is then to produce a column composed of the first three basis vectors that does
        not match anything in set_M, any column in set_N + v_r (add v_r to each column) or any
        column in set_M + set_N + v_r (add each combination of set elements), as well as the
        zeros-column. That is, we need to dodge
        avoid =
        | 1 1 0 1   1    0 0 1 0  0 |    | 1 1 0 1 0 0 |
        | 1 0 1 0   1    0 1 0 1  0 | ≡  | 1 0 1 0 0 1 |
        | 0 0 0 0   0    0 0 0 0  0 |    | 0 0 0 0 0 0 |
        | 0 0 0 1   0    0 0 0 1  0 |    | 0 0 0 1 0 1 |
          ┕--M--┙ N+v_r ┕M+N+v_r┙ zeros

        A solution to this is the column
        ell =
        | 1 |
        | 1 |
        | 0 |
        | 1 |
        """
        # The following is a necessary condition for a vector ell with desired properties to exist
        # in the first place
        avoid_size = 1 + len_N + len_M + len_M * len_N
        assert avoid_size < 2 ** (r - 1), f"{avoid_size=}, {2**(r-1)=}"

        basis = _random_regular_matrix(r, r**2, seed=seed)
        set_M = random_distinct_bitstrings(r - 1, len_M, seed=seed + 8512)
        # Convert random bits to basis
        set_M = (basis[:, :-1] @ set_M) % 2

        set_N = random_distinct_bitstrings(r - 1, len_N, seed=seed + 52)
        # Convert random bits to basis and add last basis vector.
        set_N = (basis[:, :-1] @ set_N + basis[:, -1:]) % 2

        ell = _find_ell(basis, set_M, set_N)
        # Bitstrings that need to be avoided
        shifted_set_N = (set_N + basis[:, -1:]) % 2

        combs = np.array([a + b for a, b in product(set_M.T, shifted_set_N.T)]).T
        if len(combs) == 0:
            combs = combs.reshape((r, 0))
        avoid = (
            np.concatenate([set_M, shifted_set_N, np.zeros((r, 1), dtype=int), combs], axis=1) % 2
        )
        matches = avoid == ell[:, None]
        # Assert that the found vector ell is indeed different from all vectors to be avoided.
        assert not np.any(np.all(matches, axis=0))

    @pytest.mark.parametrize(
        "bits",
        [
            np.array([[1], [0]]),
            np.array([[1, 0], [0, 1], [1, 1]]),
            np.array([[1, 0], [0, 1], [1, 1]]),
            np.array([[1, 0, 0], [0, 1, 1], [1, 1, 0]]),
            np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]]),
            np.eye(65, dtype=int),
        ],
    )
    def test_find_single_w(self, bits):
        """Test _find_single_w."""
        bits_copy = bits.copy()
        W = _find_single_w(bits)
        assert np.allclose(bits, bits_copy)  # Input not altered
        assert isinstance(W, np.ndarray) and W.shape == (len(bits), 1)
        assert _is_binary(W)
        # Assert that the newly found vector indeed differs from the inputs
        assert _columns_differ(np.concatenate([bits, W], axis=1))
        # Assert that the newly found vector indeed differs from the differences of inputs
        assert not any(np.allclose((b0 + b1) % 2, W) for b0, b1 in combinations(bits.T, r=2))
        # Assert that the newly found vector is not the zero vector
        assert not np.allclose(W, 0)

    def test_preprocess_with_selector_ids(self):
        """Test that _preprocess gives the same result when the selected rows are passed in."""
        indices = (0, 3, 5, 6, 9, 12, 17, 30)
        v_bits = math.int_to_binary(np.array(indices), 5).T
        wires = ["a", "b", "c", "d", "e"]
        selected_wires, data = _preprocess(v_bits, wires, _select_sos_row_ids(indices, 5))
        exp_selected_wires, exp_data = _preprocess(v_bits, wires)

        assert selected_wires == exp_selected_wires
        assert all(np.array_equal(d, e) for d, e in zip(data, exp_data, strict=True))


class TestComputeSosEncoding:
    """Tests for ``compute_sos_encoding``."""

    @pytest.mark.parametrize("r, D", [(3, 3), (4, 5), (9, 17), (8, 32)])
    def test_trivial_case(self, r, D):
        """Test ``compute_sos_encoding`` for cases where the number ``D`` of
        input bit strings and their length ``r`` satisfies ``r<=2⌈log_2(D)⌉-1``.
        In this case, the encoding is the identity matrix.
        """
        assert r <= 2 * ceil_log2(D) - 1  # Test case input validation

        bits = random_distinct_bitstrings(r, D, 2519)
        U, b = compute_sos_encoding(bits)
        assert np.allclose(U, np.eye(r))
        assert np.allclose(b, bits)

    @pytest.mark.parametrize(
        "r, D",
        [
            (4, 4),
            (6, 6),
            (8, 16),
            (10, 17),
            (11, 17),
            (12, 18),
            (19, 20),
            (53, 53),
            (23, 1052),
            (22, 1521),
        ],
    )
    def test_nontrivial_case(self, r, D):
        """Test ``compute_sos_encoding`` for cases where the number ``D`` of
        input bit strings and their length ``r`` satisfies ``r>2⌈log_2(D)⌉-1``.
        """

        m = 2 * ceil_log2(D) - 1
        # Test case input validation: Want nontrivial case and need D>=r for full rank input
        assert D >= r > m
        # The algorithm assumes that we do not use more bits than there are linearly
        # independent bitstrings. We make sure this is true by passing full_rank=True
        bits = random_distinct_bitstrings(r, D, 519, full_rank=True)

        U, b = compute_sos_encoding(bits)
        assert U.shape == (m, r)
        assert _is_binary(U)
        assert b.shape == (m, D)
        assert _is_binary(b)
        assert np.allclose((U @ bits) % 2, b)
        assert _columns_differ(b)

    @pytest.mark.parametrize("r, D", [(22, 1800)])
    def test_memory_limit_falls_back_to_identity(self, r, D):
        """Test that compression falls back to identity when its estimated temporary memory
        exceeds the limit."""
        assert r > 2 * ceil_log2(D) - 1
        assert _sos_encoding_size(r, D) == r

        bits = random_distinct_bitstrings(r, D, 519, full_rank=True)
        U, b = compute_sos_encoding(bits)

        assert np.array_equal(U, np.eye(r, dtype=int))
        assert np.array_equal(b, bits)

    @pytest.mark.parametrize(
        "r, D",
        [
            (4, 4),
            (6, 6),
            (8, 16),
            (10, 17),
            (11, 17),
            (12, 18),
            (19, 20),
            (53, 53),
            (23, 1052),
            (22, 1521),
        ],
    )
    def test_integration_with_select_sos_rows(self, r, D, seed):
        """Test that compute_sos_encoding integrates with select_sos_rows as intended."""

        bits = random_distinct_bitstrings(r, D, seed)
        selector_ids, new_bits = select_sos_rows(bits)

        new_r = len(new_bits)
        assert len(selector_ids) == new_r

        U, b = compute_sos_encoding(new_bits)
        m = min(2 * ceil_log2(D) - 1, new_r)
        assert U.shape == (m, new_r)
        assert _is_binary(U)
        assert b.shape == (m, D)
        assert _is_binary(b)
        assert np.allclose((U @ new_bits) % 2, b)
        assert _columns_differ(b)


class TestSumOfSlatersPrep:
    """Test the quantum template ``SumOfSlatersPrep``."""

    @pytest.mark.parametrize(
        "enumeration_wires, identification_wires, qrom_work_wires, mcx_cache_wires, match",
        [
            # Valid: every work register supplied with its exact required size.
            ([7, 8, 9], [10, 11, 12, 13, 14], [15, 16], [17, 18, 19, 20], None),
            # Valid: the optional work registers may be left empty (the default).
            ((), (), (), (), None),
            # Each of the following provides a single work register with the wrong
            # (non-zero) size, triggering one of the register-size validations.
            ([7, 8], (), (), (), "does not match the required number of enumeration wires"),
            ((), [10, 11], (), (), "does not match the required number of identification wires"),
            ((), (), [15], (), "does not match the required number of qrom work wires"),
            ((), (), (), [17, 18], "does not match the required number of mcx cache wires"),
        ],
    )
    def test_init(
        self, enumeration_wires, identification_wires, qrom_work_wires, mcx_cache_wires, match
    ):
        """Test the initialization of ``SumOfSlatersPrep``, including the register-size
        validations performed in ``__init__``.

        A non-identity-encoding case is used (``indices=(32, 16, 8, 4, 2, 1, 0)`` on 7 target
        wires) so that every work register has a non-zero required size:
        ``{enumeration: 3, identification: 5, qrom_work: 2, mcx_cache: 4}``. This lets each
        validation be triggered with a wrong, non-zero register size.
        """
        coefficients = np.arange(1, 8) / np.linalg.norm(np.arange(1, 8))
        wires = list(range(7))
        indices = (32, 16, 8, 4, 2, 1, 0)

        if match is not None:
            with pytest.raises(ValueError, match=match):
                SumOfSlatersPrep(
                    coefficients,
                    wires,
                    indices=indices,
                    enumeration_wires=enumeration_wires,
                    identification_wires=identification_wires,
                    qrom_work_wires=qrom_work_wires,
                    mcx_cache_wires=mcx_cache_wires,
                )
            return

        op = SumOfSlatersPrep(
            coefficients,
            wires,
            indices=indices,
            enumeration_wires=enumeration_wires,
            identification_wires=identification_wires,
            qrom_work_wires=qrom_work_wires,
            mcx_cache_wires=mcx_cache_wires,
        )
        assert np.allclose(op.coefficients, coefficients)
        assert op.indices == indices
        assert op.enumeration_wires == Wires(enumeration_wires)
        assert op.identification_wires == Wires(identification_wires)
        assert op.qrom_work_wires == Wires(qrom_work_wires)
        assert op.mcx_cache_wires == Wires(mcx_cache_wires)
        # ``op.wires`` is the union of the target wires and all provided work registers.
        assert op.wires == Wires(
            wires
            + list(enumeration_wires)
            + list(identification_wires)
            + list(qrom_work_wires)
            + list(mcx_cache_wires)
        )

    def make_random_data(self, num_wires, num_entries, seed):
        """Produce some random input data for ``SumOfSlatersPrep`` with given specs."""
        rng = np.random.default_rng(seed)
        coefficients = rng.random(num_entries)
        coefficients /= np.linalg.norm(coefficients)
        indices = tuple(rng.choice(2**num_wires, size=num_entries, replace=False))
        return coefficients, indices

    @pytest.mark.xfail_if_capture(
        # not all of the configurations in the parametrization fail.
        reason="indexing into allocated wires not supported [sc-129521]",
        strict=False,
    )
    @pytest.mark.usefixtures("enable_and_disable_capture")
    @pytest.mark.parametrize(
        "num_wires, num_entries",
        [(2, 1), (2, 2), (2, 4), (4, 3), (4, 6), (10, 3), (10, 10), (10, 137), (13, 1421)],
    )
    def test_standard_validity(self, num_wires, num_entries, seed):
        """Test that SumOfSlatersPrep is a valid PennyLane operator."""
        coefficients, indices = self.make_random_data(num_wires, num_entries, seed)
        wires = list(range(num_wires))
        op = SumOfSlatersPrep(coefficients, wires, indices=indices)
        assert_valid(op, skip_differentiation=True)

    @pytest.mark.xfail_if_capture(reason="indexing into allocated wires not supported [sc-129521]")
    @pytest.mark.usefixtures("enable_and_disable_capture")
    @pytest.mark.parametrize("n", [7, 9, 15, 16, 17])
    def test_standard_validity_non_id_encoding(self, n, seed):
        """Test that SumOfSlatersPrep is a valid PennyLane operator for non-identity
        encoding scenario."""
        coefficients, _ = self.make_random_data(n, n, seed=seed)
        # Create bits that force a non-identity encoding
        bits = np.eye(n, dtype=int)[: n - 1]
        np.random.seed(seed)
        np.random.shuffle(bits)
        num_bits = n - 1
        indices = tuple(2 ** np.arange(num_bits - 1, -1, -1) @ bits)
        wires = list(range(n))
        op = SumOfSlatersPrep(coefficients, wires, indices=indices)
        assert_valid(op, skip_differentiation=True)

    @pytest.mark.parametrize("num_wires", [3, 4, 5])
    @pytest.mark.parametrize("num_entries", [1, 4, 5, 6])
    @pytest.mark.parametrize("num_bits", [4, 5, 6])
    def test_register_sizes(self, num_wires, num_entries, num_bits, seed):
        """Test for ``SumOfSlatersPrep.required_register_sizes`` and work wire spec of
        ``sos_state_prep_standard``."""

        coefficients, _ = self.make_random_data(num_wires, num_entries, seed=seed)

        # In this test we do a bit of gymnastics: We first create random distinct bitstrings,
        # then make them less redundant via select_sos_rows, and then create the `indices` to
        # be passed into SumOfSlatersPrep. The effective `num_bits` is then given by the length
        # of the less redundant bitstrings, rather than the test case input `num_bits`.
        bits = random_distinct_bitstrings(min(num_bits, num_wires), num_entries, seed)
        reduced_bits = select_sos_rows(bits)[1]
        new_num_bits = len(reduced_bits)
        indices = tuple(2 ** np.arange(new_num_bits - 1, -1, -1) @ reduced_bits)

        sizes = SumOfSlatersPrep.required_register_sizes(indices, num_wires)
        d = ceil_log2(num_entries)

        m = _sos_encoding_size(new_num_bits, num_entries)
        assert sizes["wires"] == num_wires
        assert sizes["enumeration_wires"] == d
        assert sizes["identification_wires"] == max((new_num_bits > m) * m, 0)
        assert sizes["qrom_work_wires"] == max(d - 1, 0)
        assert sizes["mcx_cache_wires"] == max(m - 1, 0)

        registered_work_wires = sos_state_prep_standard.get_work_wire_spec(
            coefficients, range(num_wires), indices
        )
        assert sum(sizes.values()) - num_wires == registered_work_wires.total

    @pytest.mark.parametrize("n", [7, 8, 9, 15, 16, 17])
    def test_register_sizes_non_id_encoding(self, n, seed):
        """Test for ``SumOfSlatersPrep.required_register_sizes`` and work wire spec of
        ``sos_state_prep_standard``. The test is the same as in ``test_register_sizes``, but with
        deterministic input data that triggers the ``identity_encoding=False`` scenario."""

        coefficients, _ = self.make_random_data(n, n, seed=seed)
        bits = np.eye(n, dtype=int)[: n - 1]
        np.random.seed(seed)
        np.random.shuffle(bits)
        num_bits = n - 1
        indices = tuple(2 ** np.arange(num_bits - 1, -1, -1) @ bits)

        sizes = SumOfSlatersPrep.required_register_sizes(indices, n)
        d = ceil_log2(n)
        m = _sos_encoding_size(num_bits, n)
        assert sizes["wires"] == n
        assert sizes["enumeration_wires"] == d
        assert sizes["identification_wires"] == max((num_bits > m) * m, 0)
        assert sizes["qrom_work_wires"] == max(d - 1, 0)
        assert sizes["mcx_cache_wires"] == m - 1

        registered_work_wires = sos_state_prep_standard.get_work_wire_spec(
            coefficients, range(n), indices
        )
        assert sum(sizes.values()) - n == registered_work_wires.total

    def test_register_sizes_memory_limit_fallback(self):
        """Test that register sizing uses the identity encoding above the memory limit."""
        assert _sos_encoding_size(34, 90102) == 34
        # pylint: disable-next=protected-access
        sizes = SumOfSlatersPrep._required_register_sizes_from_nums(
            num_entries=90102, num_bits=34, num_wires=36
        )

        assert sizes == {
            "wires": 36,
            "enumeration_wires": 17,
            "identification_wires": 0,
            "qrom_work_wires": 16,
            "mcx_cache_wires": 33,
        }

    @pytest.mark.parametrize(
        "num_entries, num_wires, expected",
        [
            (
                1,
                8,
                {
                    "wires": 8,
                    "enumeration_wires": 0,
                    "identification_wires": 0,
                    "qrom_work_wires": 0,
                    "mcx_cache_wires": 0,
                },
            ),
            (
                111,
                12,
                {
                    "wires": 12,
                    "enumeration_wires": 7,
                    "identification_wires": 0,
                    "qrom_work_wires": 6,
                    "mcx_cache_wires": 11,
                },
            ),
            (
                45,
                18,
                {
                    "wires": 18,
                    "enumeration_wires": 6,
                    "identification_wires": 11,
                    "qrom_work_wires": 5,
                    "mcx_cache_wires": 10,
                },
            ),
            (
                90102,
                36,
                {
                    "wires": 36,
                    "enumeration_wires": 17,
                    "identification_wires": 0,
                    "qrom_work_wires": 16,
                    "mcx_cache_wires": 35,
                },
            ),
        ],
    )
    def test_register_sizes_abstract(self, num_entries, num_wires, expected):
        """Test abstract register sizing in the identity, compression, and fallback regimes."""
        sizes = SumOfSlatersPrep.required_register_sizes(Int[num_entries], num_wires)

        assert sizes == expected

    @pytest.mark.parametrize("num_wires", [3, 4, 5])
    @pytest.mark.parametrize("num_entries", [2, 4, 5, 6])
    def test_register_sizes_abstract_is_upper_bound(self, num_wires, num_entries, seed):
        """Test that the abstract register sizes upper-bound the concrete ones for indices
        of the same length."""

        _, indices = self.make_random_data(num_wires, num_entries, seed)

        concrete = SumOfSlatersPrep.required_register_sizes(indices, num_wires)
        abstract = SumOfSlatersPrep.required_register_sizes(Int[num_entries], num_wires)

        assert concrete.keys() == abstract.keys()
        assert all(size <= abstract[key] for key, size in concrete.items())

    def test_resource_counts_are_python_integers(self):
        """Test that decomposition resource counts are Python integers."""
        indices = (0, 1, 2, 4, 8, 16, 32, 64)
        resources = sos_state_prep_standard.compute_resources(
            np.zeros(len(indices), dtype=complex), range(7), indices
        )

        # Ensure they are Python integers, not other (NumPy) integers.
        assert all(isinstance(count, int) for count in resources.gate_counts.values())

    @pytest.mark.parametrize(
        "coefficients, state_type",
        [
            (np.array([1, -1, 1, -1]) / 2, Float),
            (np.array([1, 1, 1, 1]), Float),
            (np.array([1, 1j, -1, -1j]) / 2, Complex),
        ],
    )
    def test_multiplexer_dtype_follows_coefficients(self, coefficients, state_type):
        """Test that the MultiplexerStatePreparation in the decomposition is real-valued
        for real-valued coefficients and complex-valued for complex-valued coefficients."""
        op = SumOfSlatersPrep(coefficients, range(3), indices=(0, 3, 5, 6))
        resources = sos_state_prep_standard.compute_resources(**op.arguments).gate_counts
        assert qp.MultiplexerStatePreparation(state_type[4], wires=Wire[2]) in resources
        assert_valid_decomp_rule(op, sos_state_prep_standard)

    @pytest.mark.parametrize(
        "num_wires,num_entries",
        [(3, 1), (3, 2), (3, 3), (4, 3), (4, 15), (5, 4), (5, 21), (7, 63)],
    )
    def test_decomposition_prepares_state(self, num_wires, num_entries, seed):
        """Test that the decomposition of SumOfSlatersPrep actually prepares the desired state."""

        coefficients, indices = self.make_random_data(num_wires, num_entries, seed=seed)

        v_bits = math.int_to_binary(np.array(indices), num_wires).T
        if num_entries != 1:
            _, data = _preprocess(v_bits, range(num_wires))
            num_bits = data.r
        else:
            selector_ids, _ = select_sos_rows(v_bits)
            num_bits = len(selector_ids)

        # pylint: disable-next=protected-access
        sizes = SumOfSlatersPrep._required_register_sizes_from_nums(
            num_entries, num_bits, num_wires
        )

        all_wires = {}

        def _assign_conditionally(size, name, start):
            if size == 0:
                all_wires[name] = []
            else:
                all_wires[name] = list(range(start, (start := start + size)))
            return start

        start = _assign_conditionally(sizes["enumeration_wires"], "enumeration_wires", num_wires)
        start = _assign_conditionally(sizes["identification_wires"], "identification_wires", start)
        start = _assign_conditionally(sizes["qrom_work_wires"], "qrom_work_wires", start)
        start = _assign_conditionally(sizes["mcx_cache_wires"], "mcx_cache_wires", start)

        for rule in list_decomps(SumOfSlatersPrep):

            for aux_reg in list(all_wires.keys()):

                # we want to see that we can remove any auxilliary register and it will be automatically allocated
                temp_wires = copy.deepcopy(all_wires)
                del temp_wires[aux_reg]

                @qp.qnode(qp.device("lightning.qubit"))
                def func():
                    # Make sure that the output state length is at least 2**num_wires
                    qp.Identity(range(num_wires))
                    # pylint: disable-next=cell-var-from-loop
                    rule(coefficients, wires=range(num_wires), indices=indices, **temp_wires)
                    return qp.state()

                out_state = func()

                # We infer the total and aux wire counts from the state shape, because small-scale
                # edge cases often have fewer work wires than the general case.
                num_all_wires = ceil_log2(out_state.shape[0])
                num_aux_wires = num_all_wires - num_wires
                for _ in range(num_aux_wires):
                    assert np.allclose(out_state[1::2], 0.0), "\n".join(
                        [
                            f"{a} : {b}"
                            for a, b in zip(np.where(out_state)[0], out_state[np.where(out_state)])
                        ]
                    )
                    out_state = out_state[::2]
                assert np.allclose([out_state[key] for key in indices], coefficients)

    @staticmethod
    def force_powers_of_two(indices: tuple, num_wires: int) -> tuple:
        """Force a set of indices to contain all powers of two from 1 to 2**num_wires."""
        # This implementation feels somewhat complicated, but it works. It likely scales terribly.
        powers = {2**i for i in range(num_wires)}
        power_ids = []
        for i, idx in enumerate(indices):
            if idx in powers:
                power_ids.append(i)
                powers.remove(idx)

        new_indices = list(indices)  # Make mutable, indices is a tuple
        k = 0
        # Iterate over powers of two that are not yet in indices
        for power in powers:
            # Search for an index where there is no power of two yet
            while k in power_ids:
                k += 1
            # Insert the power of two in a spot where there isn't one yet.
            new_indices[k] = power
            # Increment k so we don't overwrite the just inserted value in the next iteration
            k += 1

        return tuple(new_indices)

    @pytest.mark.parametrize("num_wires,num_entries", [(7, 7), (8, 10)])
    def test_decomposition_prepares_state_non_id_encoding(self, num_wires, num_entries, seed):
        """Test that the decomposition of SumOfSlatersPrep actually prepares the desired state."""

        coefficients, indices = self.make_random_data(num_wires, num_entries, seed=seed)
        # Add indices (powers of two) that force many bits to be required,
        # avoiding the identity encoding case
        indices = self.force_powers_of_two(indices, num_wires)

        # Currently just one rule is implemented, but this test should pass for all decompositions
        for rule in list_decomps(SumOfSlatersPrep):

            @qp.qnode(qp.device("lightning.qubit"))
            def func():
                # Make sure that the output state length is at least 2**num_wires
                qp.Identity(range(num_wires))
                # pylint: disable-next=cell-var-from-loop
                rule(coefficients, wires=range(num_wires), indices=indices)
                return qp.state()

            out_state = func()

            # We infer the total and aux wire counts from the state shape, because small-scale
            # edge cases often have fewer work wires than the general case.
            num_all_wires = ceil_log2(out_state.shape[0])
            num_aux_wires = num_all_wires - num_wires
            for _ in range(num_aux_wires):
                assert np.allclose(out_state[1::2], 0.0), "\n".join(
                    [
                        f"{a} : {b}"
                        for a, b in zip(np.where(out_state)[0], out_state[np.where(out_state)])
                    ]
                )
                out_state = out_state[::2]
            assert np.allclose([out_state[key] for key in indices], coefficients)

    @pytest.mark.capture
    def test_subroutine_with_dynamic_wires(self):
        """Test that the SumOfSlatersPrep subroutine supports dynamic wire arguments."""
        indices = (0, 1, 2, 4, 8, 16, 32, 64)
        num_wires = 7
        coefficients = np.zeros(len(indices), dtype=complex)
        v_bits = qp.math.int_to_binary(np.array(indices), num_wires).T
        selected_wires, *data = _preprocess(v_bits, range(num_wires))
        data = (coefficients, v_bits, *data)
        all_wires = qp.registers(SumOfSlatersPrep.required_register_sizes(indices, num_wires))
        all_wires["selected_wires"] = selected_wires

        @qp.capture.subroutine
        def subroutine(*wire_args):
            dynamic_wires = dict(zip(all_wires, wire_args, strict=True))
            _sos_state_prep_with_wires(data, **dynamic_wires)

        jaxpr = jax.make_jaxpr(subroutine)(*(jnp.asarray(wires) for wires in all_wires.values()))

        subroutine_eqn = jaxpr.eqns[0]
        assert subroutine_eqn.primitive == qp.capture.primitives.quantum_subroutine_prim

        subroutine_jaxpr = subroutine_eqn.params["jaxpr"]
        jaxpr_text = str(subroutine_jaxpr)
        assert "MultiplexerStatePreparation" in jaxpr_text
        assert "QROM" in jaxpr_text
        assert "TemporaryAND" in jaxpr_text

    @pytest.mark.capture
    @pytest.mark.parametrize("force_non_id_encoding", [False, True])
    @pytest.mark.parametrize("num_wires, num_entries", [(7, 7), (8, 10), (10, 37)])
    def test_branch_prob_hints(self, num_wires, num_entries, force_non_id_encoding, seed):
        """Test that the conditionals in the encoding and uncomputation loops carry
        ``branch-prob`` hints that reproduce the number of applied gates."""
        coefficients, indices = self.make_random_data(num_wires, num_entries, seed=seed)
        if force_non_id_encoding:
            indices = self.force_powers_of_two(indices, num_wires)
        v_bits = qp.math.int_to_binary(np.array(indices), num_wires).T
        _, sos_data = _preprocess(v_bits, range(num_wires))
        all_wires = qp.registers(SumOfSlatersPrep.required_register_sizes(indices, num_wires))

        plxpr = jax.make_jaxpr(
            lambda: sos_state_prep_standard(coefficients, indices=indices, **all_wires)
        )()
        ops = qp.testing.plxpr_to_tape(plxpr.jaxpr, plxpr.consts).operations

        def is_cnot_onto(op, register):
            return isinstance(op, qp.CNOT) and op.wires[1] in all_wires[register]

        num_id_cnots = sum(is_cnot_onto(op, "identification_wires") for op in ops)
        num_enum_cnots = sum(is_cnot_onto(op, "enumeration_wires") for op in ops)
        # The last flip comes after the last CNOT onto the enumeration register
        last_enum_cnot = max(i for i, op in enumerate(ops) if is_cnot_onto(op, "enumeration_wires"))
        num_last_x = sum(isinstance(op, qp.X) for op in ops[last_enum_cnot:])
        num_flip_x = sum(isinstance(op, qp.X) for op in ops) - num_last_x

        m, r, d = sos_data.m, sos_data.r, sos_data.d
        flip_prob = num_flip_x / ((num_entries - 1) * m)
        enum_cnot_prob = num_enum_cnots / ((num_entries - 1) * d)
        last_flip_prob = num_last_x / m
        expected = [pytest.approx((p, 1 - p)) for p in [flip_prob, enum_cnot_prob, last_flip_prob]]
        if r != m:
            # The encoding is applied before and after the uncomputation
            id_cnot_prob = num_id_cnots / (2 * m * r)
            id_cnot_hint = pytest.approx((id_cnot_prob, 1 - id_cnot_prob))
            expected = [id_cnot_hint, *expected, id_cnot_hint]
        assert hint_helpers.cond_hints(plxpr.jaxpr) == expected

    @pytest.mark.catalyst
    @pytest.mark.parametrize("force_non_id_encoding", (False, True))
    def test_qjit_on_subroutine(self, seed, force_non_id_encoding):
        """Test that the subroutine of the SumOfSlatersPrep decomposition
        that uses already allocated wires is qjit compatible."""

        seed += 1
        n = 8
        num_entries = 8
        wires = list(range(n))
        coefficients, indices = self.make_random_data(n, num_entries, seed=seed)
        if force_non_id_encoding:
            # Add indices (powers of two) that force many bits to be required,
            # avoiding the identity encoding case
            indices = self.force_powers_of_two(indices, n)

        v_bits = qp.math.int_to_binary(np.array(indices), n).T

        selected_wires, *data = _preprocess(v_bits, wires)
        sizes = SumOfSlatersPrep.required_register_sizes(indices, n)
        data = (coefficients, v_bits, *data)
        all_wires = qp.registers(sizes)
        all_wires["selected_wires"] = selected_wires

        @qp.qjit(capture=False)
        @qp.qnode(qp.device("lightning.qubit"))
        def func():
            _sos_state_prep_with_wires(data, **all_wires)
            return qp.probs(wires=wires)

        output = func()
        expected = np.zeros(2**n)
        for c, idx in zip(coefficients, indices, strict=True):
            expected[idx] = c**2

        assert np.allclose(output, expected)

    def test_indices_None(self):
        """Test that indices can be specified to None for the purposes of resource estimation."""

        op = qp.SumOfSlatersPrep(qp.typing.Float[8], qp.typing.Wire[7], indices=None)
        assert op.indices is None

        applicable_rules = [
            rule for rule in qp.list_decomps(op) if rule.is_applicable(**op.arguments)
        ]
        assert len(applicable_rules) == 0

        # runs without issue even without valid arguments
        # gets run during inspect_decomps even if rule isn't valid
        assert qp.list_decomps(op)[0].get_work_wire_spec(**op.arguments).total == 0


class TestRowSelectionCache:
    """Tests for the cached selection of bits in SumOfSlatersPrep."""

    indices = (0, 3, 5, 6, 9, 12)
    coefficients = np.ones(len(indices)) / np.sqrt(len(indices))

    def test_row_selection_is_cached(self):
        """Test that the bits are selected only once when the operator is constructed, its resources
        and work wires are computed and it is decomposed, and selected again for a different
        operator."""
        indices, coefficients = self.indices, self.coefficients
        _select_sos_row_ids_cached.cache_clear()

        SumOfSlatersPrep(coefficients, range(4), indices=indices)
        sos_state_prep_standard.compute_resources(coefficients, range(4), indices)
        sos_state_prep_standard.get_work_wire_spec(coefficients, range(4), indices)
        with qp.queuing.AnnotatedQueue():
            sos_state_prep_standard(coefficients, wires=range(4), indices=indices)

        info = _select_sos_row_ids_cached.cache_info()
        assert info.misses == 1 and info.hits >= 1
        v_bits = math.int_to_binary(np.array(indices), 4).T
        assert _select_sos_row_ids(indices, 4) == tuple(select_sos_rows(v_bits)[0])

        SumOfSlatersPrep(coefficients, range(4), indices=(0, 3, 5, 6, 9, 13))
        assert _select_sos_row_ids_cached.cache_info().misses == 2
        # The same indices on a different number of wires correspond to different bits
        SumOfSlatersPrep(coefficients, range(5), indices=indices)
        assert _select_sos_row_ids_cached.cache_info().misses == 3

        # Single basis states bypass the cache
        info = _select_sos_row_ids_cached.cache_info()
        sos_state_prep_standard.compute_resources(np.ones(1), range(4), (5,))
        assert _select_sos_row_ids_cached.cache_info() == info

    def test_cached_row_selection_rejects_float_indices(self):
        """Test that float indices are rejected even if the selection for the integer indices
        with the same values is cached."""
        SumOfSlatersPrep(self.coefficients, range(4), indices=self.indices)

        float_indices = tuple(float(idx) for idx in self.indices)
        with pytest.raises(TypeError, match="State indices must be integers"):
            SumOfSlatersPrep(self.coefficients, range(4), indices=float_indices)
        with pytest.raises(TypeError, match="State indices must be integers"):
            SumOfSlatersPrep.required_register_sizes(float_indices, 4)
        with pytest.raises(TypeError, match="State indices must be integers"):
            SumOfSlatersPrep.required_register_sizes(np.array(float_indices), 4)

    def test_row_selection_with_indices_beyond_int64(self):
        """Test that indices that exceed int64, for more than 63 wires, are supported, and that
        non-integer indices are rejected in this case as well."""
        indices = (0, 2**64 + 1, 5)
        v_bits = math.int_to_binary(np.array(indices), 66).T
        num_bits = len(select_sos_rows(v_bits)[0])
        # pylint: disable-next=protected-access
        expected = SumOfSlatersPrep._required_register_sizes_from_nums(3, num_bits, 66)
        assert SumOfSlatersPrep.required_register_sizes(indices, 66) == expected

        with pytest.raises(TypeError, match="State indices must be integers"):
            SumOfSlatersPrep.required_register_sizes((0, 2**64 + 1, 5.0), 66)

    @pytest.mark.jax
    def test_row_selection_with_jax_array_indices(self):
        """Test that concrete JAX arrays are supported as indices."""
        expected = SumOfSlatersPrep.required_register_sizes(self.indices, 4)
        jax_indices = jnp.array(self.indices)

        assert SumOfSlatersPrep.required_register_sizes(jax_indices, 4) == expected
        SumOfSlatersPrep(self.coefficients, range(4), indices=jax_indices)

    @pytest.mark.catalyst
    def test_on_demand_decomposition_with_list_indices(self):
        """Test that on-demand rules accept indices reconstructed from MLIR as a list."""
        indices = self.indices
        coefficients = np.arange(1, 7) / np.sqrt(91)
        sizes = SumOfSlatersPrep.required_register_sizes(indices, 4)
        registers = qp.registers(sizes)

        @qp.qjit(collect_decomp_rules=False)
        @qp.qnode(qp.device("lightning.qubit", wires=sum(sizes.values())))
        def circuit(values):
            SumOfSlatersPrep(values, indices=indices, **registers)
            return qp.probs(wires=registers["wires"])

        expected = np.zeros(16)
        expected[list(indices)] = coefficients**2
        assert qp.math.allclose(circuit(coefficients), expected)
