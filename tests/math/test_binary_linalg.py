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
"""Unit tests for binary linear algebra functions in qp.math"""

import numpy as np
import pytest

from pennylane2 import math

jnp = pytest.importorskip("jax.numpy")


def _is_binary(x: np.ndarray) -> bool:
    """Return whether all entries of a numpy array are binary."""
    return set(x.flat).issubset({0, 1})


def _is_row_echelon(x: np.ndarray) -> bool:
    """Check whether a matrix ``x`` is in row echelon form."""
    for i, row in enumerate(x):
        if np.any(row[:i]):
            return False
    return True


def _is_reduced_row_echelon(x: np.ndarray) -> bool:
    """Check whether a matrix ``x`` is in reduced row echelon form."""
    num_rows = len(x)
    for i, row in enumerate(x):
        if np.any(row[:i]) or np.any(row[i + 1 : num_rows]):
            return False
    return True


def _make_random_regular_matrix(n, random_ops, seed, force_not_ref=False):
    """Create a random regular (=non-singular) binary matrix.
    This is done by performing random row additions on the identity matrix, preserving
    the regularity of the identity matrix itself.

    In the picture of quantum circuits, we are computing the parity matrix of a random CNOT
    circuit.
    """
    if force_not_ref:
        is_ref_already = True
        while is_ref_already:
            P = _make_random_regular_matrix(n, random_ops, seed)
            is_ref_already = _is_row_echelon(P)
            seed = seed + 1
        return P
    rng = np.random.default_rng(seed)
    P = np.eye(n, dtype=int)
    for _ in range(random_ops):
        i, j = rng.choice(n, size=2, replace=False)  # Random pair of rows
        P[i] += P[j]  # Add second sampled row to first sampled row
    return P % 2  # Make into binary matrix


class TestIntToBinary:
    """Tests for ``int_to_binary``."""

    @pytest.mark.parametrize(
        "x, n, expected",
        [
            (0, 1, np.array([0])),
            (1, 1, np.array([1])),
            (1, 2, np.array([0, 1])),
            (2, 2, np.array([1, 0])),
            (2, 10, np.eye(10)[-2]),
            (3, 5, np.array([0, 0, 0, 1, 1])),
            (7, 3, np.array([1, 1, 1])),
            (13, 4, np.array([1, 1, 0, 1])),
            (129, 8, np.array([1, 0, 0, 0, 0, 0, 0, 1])),
        ],
    )
    def test_with_int(self, x, n, expected):
        """Test that ``int_to_binary`` returns the correct bitstring for a single integer input."""
        # Input validation
        assert (expected @ 2 ** np.arange(n - 1, -1, -1)) == x
        assert _is_binary(expected)

        out = math.int_to_binary(x, n)
        assert _is_binary(out)
        assert np.allclose(out, expected)

    @pytest.mark.parametrize(
        "x, n, expected",
        [
            # One-dimensional inputs
            (np.array([0]), 1, np.array([0])),
            (np.array([0, 1]), 1, np.array([[0], [1]])),
            (np.array([0, 1, 7]), 3, np.array([[0, 0, 0], [0, 0, 1], [1, 1, 1]])),
            (
                np.array([8, 3, 6, 2, 1]),
                4,
                np.array([[1, 0, 0, 0], [0, 0, 1, 1], [0, 1, 1, 0], [0, 0, 1, 0], [0, 0, 0, 1]]),
            ),
            # Two-dimensional inputs
            (
                np.array([[0, 1, 3], [7, 5, 2]]),
                3,
                np.array([[[0, 0, 0], [0, 0, 1], [0, 1, 1]], [[1, 1, 1], [1, 0, 1], [0, 1, 0]]]),
            ),
            (np.array([[0, 1, 3]]), 3, np.array([[[0, 0, 0], [0, 0, 1], [0, 1, 1]]])),
        ],
    )
    def test_with_array(self, x, n, expected):
        """Test that ``int_to_binary`` returns the correct bitstrings for an array of integers."""
        # Input validation
        assert np.allclose((expected @ 2 ** np.arange(n - 1, -1, -1)), x)
        assert _is_binary(expected)

        out = math.int_to_binary(x, width=n)
        assert _is_binary(out)
        assert out.shape == (*x.shape, n)
        assert np.allclose(out, expected)


class TestBinaryDecimals:
    """Test ``qp.math.binary_decimals``."""

    @pytest.mark.parametrize(
        "phi, p, expected, unit",
        [
            (1 / 2, 2, [1, 0], 1),
            (1 / 2 * 4 * np.pi, 2, [1, 0], 4 * np.pi),
            (1 / 2, 3, [1, 0, 0], 1.0),
            (1 / 2 * 7.0, 3, [1, 0, 0], 7.0),
            ((1 / 2 + 1 / 8 + 1 / 16 + 1 / 32), 2, [1, 1], 1.0),
            ((1 / 2 + 1 / 8 + 1 / 16 + 1 / 32), 3, [1, 1, 0], 1.0),
            ((1 / 2 + 1 / 8 + 1 / 16 + 1 / 32), 5, [1, 0, 1, 1, 1], 1.0),
        ],
    )
    def test_binary_decimals_scalar(self, phi, p, expected, unit):
        """Test that the binary representation or approximation of the angle is correct"""

        assert np.array_equal(expected, math.binary_decimals(phi, p, unit))

    @pytest.mark.parametrize(
        "phi, p, expected",
        [
            (np.array([1 / 2, 1 / 2 + 1 / 4, 1 / 4]), 2, [[1, 0], [1, 1], [0, 1]]),
            (np.array([1 / 2, 1 / 8, 1 / 4 + 1 / 8]), 3, [[1, 0, 0], [0, 0, 1], [0, 1, 1]]),
            (
                np.array(
                    [
                        1 / 2 + 1 / 4 + 0 / 8 + 1 / 16 + 1 / 32,
                        1 / 2 + 1 / 4 + 1 / 8 + 1 / 16 + 1 / 32,
                        1 / 2 + 0 / 4 + 1 / 8 + 0 / 16 + 1 / 32,
                        0 / 2 + 1 / 4 + 1 / 8 + 0 / 16 + 1 / 32,
                        0 / 2 + 0 / 4 + 0 / 8 + 0 / 16 + 1 / 32,
                        1 / 2 + 0 / 4 + 1 / 8 + 1 / 16 + 1 / 32,
                    ]
                ),
                2,
                [[1, 1], [0, 0], [1, 1], [1, 0], [0, 0], [1, 1]],
            ),
        ],
    )
    def test_binary_decimals_array(self, phi, p, expected):
        """Test that the binary representation or approximation of the angle is correct"""
        out = math.binary_decimals(phi, p)
        assert np.array_equal(expected, out), f"\n{expected}\n{out}"

    @pytest.mark.jax
    @pytest.mark.parametrize(
        "phi, p, expected",
        [
            (jnp.array([1 / 2, 1 / 2 + 1 / 4, 1 / 4]), 2, jnp.array([[1, 0], [1, 1], [0, 1]])),
            (
                jnp.array([1 / 2, 1 / 8, 1 / 4 + 1 / 8]),
                3,
                jnp.array([[1, 0, 0], [0, 0, 1], [0, 1, 1]]),
            ),
            (
                jnp.array(
                    [
                        1 / 2 + 1 / 4 + 0 / 8 + 1 / 16 + 1 / 32,
                        1 / 2 + 1 / 4 + 1 / 8 + 1 / 16 + 1 / 32,
                        1 / 2 + 0 / 4 + 1 / 8 + 0 / 16 + 1 / 32,
                        0 / 2 + 1 / 4 + 1 / 8 + 0 / 16 + 1 / 32,
                        0 / 2 + 0 / 4 + 0 / 8 + 0 / 16 + 1 / 32,
                        1 / 2 + 0 / 4 + 1 / 8 + 1 / 16 + 1 / 32,
                    ]
                ),
                2,
                jnp.array([[1, 1], [0, 0], [1, 1], [1, 0], [0, 0], [1, 1]]),
            ),
        ],
    )
    def test_binary_decimals_jax(self, phi, p, expected):
        """Test that the binary representation or approximation of the angle is correct for jax arrays"""
        import jax

        out = jax.jit(math.binary_decimals, static_argnums=[1])(phi, p, unit=1.0)
        assert jnp.array_equal(expected, out), f"\n{expected}\n{out}"


class TestBinaryFiniteReducedRowEchelon:
    """Tests for ``binary_finite_reduced_row_echelon``."""

    def test_input_not_modified_by_default(self, seed):
        """Test that the input is not modified if ``inplace`` is not specified explicitly."""
        binary_matrix = _make_random_regular_matrix(5, 30, seed, force_not_ref=True)
        copy = binary_matrix.copy()
        rref_bin_mat = math.binary_finite_reduced_row_echelon(binary_matrix)
        assert not np.allclose(rref_bin_mat, binary_matrix)
        assert np.allclose(copy, binary_matrix)

    @pytest.mark.parametrize("inplace", [False, True])
    @pytest.mark.parametrize("n", [3, 5, 10, 31, 109])
    def test_correctness_random(self, n, inplace, seed):
        """Test that the input is not modified if ``inplace`` is not specified explicitly."""
        binary_matrix = _make_random_regular_matrix(n, n**2, seed, force_not_ref=True)
        copy = binary_matrix.copy()
        rref_bin_mat = math.binary_finite_reduced_row_echelon(binary_matrix, inplace=inplace)
        assert _is_reduced_row_echelon(rref_bin_mat)
        assert np.allclose(rref_bin_mat, binary_matrix) is inplace
        assert np.allclose(copy, binary_matrix) is not inplace

    @pytest.mark.parametrize("inplace", [False, True])
    @pytest.mark.parametrize(
        ("binary_matrix", "result"),
        [
            (
                np.array(
                    [
                        [0, 0, 0, 0, 0, 0, 0, 0],
                        [1, 0, 0, 0, 0, 0, 0, 0],
                        [0, 1, 0, 0, 0, 0, 0, 0],
                        [0, 0, 1, 0, 0, 0, 0, 0],
                        [0, 0, 0, 1, 0, 0, 0, 0],
                        [1, 1, 0, 0, 0, 0, 0, 0],
                        [1, 0, 0, 1, 1, 1, 1, 1],
                        [1, 1, 0, 0, 1, 1, 1, 1],
                        [0, 0, 1, 1, 1, 1, 1, 1],
                        [0, 1, 1, 0, 1, 1, 1, 1],
                        [1, 0, 1, 0, 0, 0, 0, 0],
                        [1, 0, 0, 1, 0, 0, 0, 0],
                        [0, 1, 1, 0, 0, 0, 0, 0],
                        [0, 1, 0, 1, 0, 0, 0, 0],
                        [0, 0, 1, 1, 0, 0, 0, 0],
                    ]
                ),
                np.array(
                    [
                        [1, 0, 0, 0, 0, 0, 0, 0],
                        [0, 1, 0, 0, 0, 0, 0, 0],
                        [0, 0, 1, 0, 0, 0, 0, 0],
                        [0, 0, 0, 1, 0, 0, 0, 0],
                        [0, 0, 0, 0, 1, 1, 1, 1],
                        [0, 0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0],
                    ]
                ),
            ),
        ],
    )
    def test_reduced_row_echelon(self, binary_matrix, result, inplace):
        r"""Test that ``binary_finite_reduced_row_echelon`` returns the correct hardcoded
        result."""

        # get reduced row echelon form from the implemented function
        input_copy = binary_matrix.copy()
        rref_bin_mat = math.binary_finite_reduced_row_echelon(binary_matrix, inplace=inplace)

        assert rref_bin_mat.shape == binary_matrix.shape
        assert _is_binary(rref_bin_mat)
        assert np.array_equal(rref_bin_mat, result)
        assert np.allclose(rref_bin_mat, binary_matrix) is inplace
        assert np.allclose(input_copy, binary_matrix) is not inplace


class TestBinaryRank:

    @pytest.mark.parametrize(
        "binary_matrix, expected",
        [
            (np.eye(2, dtype=int), 2),
            (np.eye(3, dtype=int), 3),
            (np.eye(17, dtype=int), 17),
            (np.array([[0, 1], [1, 1]]), 2),
            (np.array([[0, 1], [0, 1]]), 1),
            (np.array([[0, 0], [1, 1]]), 1),
            (np.array([[0, 0, 1], [0, 1, 1], [0, 1, 0]]), 2),
            (np.array([[0, 0, 0], [0, 1, 1], [0, 1, 0]]), 2),
            (np.eye(100, dtype=int)[:63], 63),
            (np.eye(100, dtype=int)[:, :63], 63),
        ],
    )
    def test_square_matrix(self, binary_matrix, expected):
        """Test that the binary_matrix_rank function correctly computes
        the rank over Z_2 for a square matrix."""
        rk = math.binary_matrix_rank(binary_matrix)
        assert rk == expected

    @pytest.mark.parametrize(
        "binary_matrix, expected",
        [
            (np.concatenate([np.eye(2, dtype=int), [[0, 1]]]), 2),
            (np.concatenate([np.eye(2, dtype=int), [[0], [1]]], axis=1), 2),
            (np.array([[0, 1], [1, 1], [1, 0], [0, 1]]), 2),
            (np.array([[0, 0, 1], [0, 1, 1], [0, 1, 0], [0, 0, 0], [0, 1, 1]]), 2),
            (np.array([[0, 0, 1], [0, 1, 1], [0, 1, 0], [0, 0, 0], [0, 1, 1]]).T, 2),
            (np.zeros((4, 9), dtype=int), 0),
        ],
    )
    def test_rectangular_matrix(self, binary_matrix, expected):
        """Test that the binary_matrix_rank function correctly computes
        the rank over Z_2 for a rectangular (non-square) matrix."""
        rk = math.binary_matrix_rank(binary_matrix)
        assert rk == expected

    @pytest.mark.parametrize("shape", [(2, 3), (4, 7), (5, 93), (14, 4), (100, 7)])
    def test_with_random_matrix_against_rref(self, shape, seed):
        """Test that the rank computed with ``binary_matrix_rank`` matches the
        rank inferred from the reduced row echelon form of a random matrix."""
        rng = np.random.default_rng(seed)
        binary_matrix = rng.choice(2, size=shape, replace=True)
        rk_direct = math.binary_matrix_rank(binary_matrix)

        rref = math.binary_finite_reduced_row_echelon(binary_matrix)
        rk_from_rref = np.sum(np.any(rref, axis=1))
        assert rk_direct == rk_from_rref


class TestSolveBinaryLinearSystem:
    """Tests for the helper method ``binary_solve_linear_system``."""

    @pytest.mark.parametrize(
        "A, b, expected",
        [
            (np.eye(2, dtype=int), np.array([0, 0]), np.array([0, 0])),
            (np.eye(4, dtype=int), np.array([0, 1, 1, 0]), np.array([0, 1, 1, 0])),
            (np.array([[0, 1, 1], [1, 0, 1], [0, 1, 0]]), np.array([0, 0, 1]), np.array([1, 1, 1])),
            (np.array([[1, 1, 1], [0, 0, 1], [0, 1, 0]]), np.array([1, 1, 1]), np.array([1, 1, 1])),
            (np.array([[1, 1, 1], [0, 0, 1], [0, 1, 0]]), np.array([0, 1, 0]), np.array([1, 0, 1])),
            (
                np.array([[1, 1, 1, 1], [0, 0, 1, 0], [0, 1, 1, 0], [0, 1, 1, 1]]),
                np.array([1, 0, 0, 0]),
                np.array([1, 0, 0, 0]),
            ),
            (
                np.array([[1, 1, 1, 1], [0, 0, 1, 0], [0, 1, 1, 0], [0, 1, 1, 1]]),
                np.array([1, 0, 1, 1]),
                np.array([0, 1, 0, 0]),
            ),
            (
                np.array([[1, 1, 1, 1], [0, 0, 1, 0], [0, 1, 1, 0], [0, 1, 1, 1]]),
                np.array([1, 1, 1, 1]),
                np.array([0, 0, 1, 0]),
            ),
            (
                np.array([[1, 1, 1, 1], [0, 0, 1, 0], [0, 1, 1, 0], [0, 1, 1, 1]]),
                np.array([1, 1, 0, 1]),
                np.array([0, 1, 1, 1]),
            ),
        ],
    )
    def test_with_regular_matrix(self, A, b, expected):
        """Test that the system is solved for a regular matrix and coefficient vector b."""
        # Input validation
        assert math.binary_matrix_rank(A) == len(A)  # Regular matrix
        assert np.allclose((A @ expected) % 2, b)  # expected is a solution

        x_sol = math.binary_solve_linear_system(A, b)
        assert x_sol.shape == b.shape and x_sol.dtype == np.int64
        assert set(x_sol).issubset({0, 1})
        assert np.allclose(x_sol, expected)  # Solution unique due to regularity, x_sol must match

    @pytest.mark.parametrize(
        "A, b",
        [
            (np.array([[1, 0], [0, 0]]), np.array([0, 1])),
            (np.array([[1, 0], [1, 0]]), np.array([1, 0])),
        ],
    )
    def test_with_singular_matrix_error(self, A, b):
        """Test that an error is raised if a linear system has a singular matrix."""
        with pytest.raises(np.linalg.LinAlgError, match="Singular binary matrix"):
            _ = math.binary_solve_linear_system(A, b)

    @pytest.mark.parametrize("n", [1, 4, 5, 10, 13, 28, 102])
    def test_with_random_regular_matrix(self, n, seed):
        """Test that the system is solved correctly for a random regular matrix
        of given dimension and reverse-engineered coefficient vector b."""
        random_ops = n**2 if n > 1 else 0  # Can't do row operations in 1D.
        A = _make_random_regular_matrix(n, random_ops, seed)
        x = np.random.default_rng(seed + 1).integers(0, 2, size=(n,))
        b = (A @ x) % 2
        x_sol = math.binary_solve_linear_system(A, b)
        assert x_sol.shape == (n,) and x_sol.dtype == np.int64
        assert set(x_sol).issubset({0, 1})
        assert np.allclose((A @ x_sol) % 2, b)
        assert np.allclose(x_sol, x)


class TestBinaryIsIndependent:

    def test_error_shape_mismatch(self):
        """Test that for mismatched shapes there is an error raised."""
        vector = np.array([1, 0])
        basis = np.eye(3, dtype=int)
        with pytest.raises(ValueError, match="columns of `basis` should have the same length"):
            math.binary_is_independent(vector, basis)

    def test_error_invalid_ndim(self):
        """Test that vectors with ndim other than 1 or 2 raise a ValueError."""
        vector = np.zeros((2, 2, 2), dtype=int)
        basis = np.eye(2, dtype=int)
        with pytest.raises(ValueError, match="Only a single vector or a batch of vectors"):
            math.binary_is_independent(vector, basis)

    def test_error_invalid_basis_ndim(self):
        """Test that a basis with ndim other than 2 raises a ValueError."""
        with pytest.raises(ValueError, match="`basis` should be a two-dimensional array"):
            math.binary_is_independent(np.array([1, 0]), np.array([1, 0]))

    @pytest.mark.parametrize(
        "vector, basis, expected",
        [
            (np.array([0, 1]), np.array([[1], [0]]), True),
            (np.array([1, 0]), np.array([[1], [0]]), False),
            (np.array([1, 0]), np.eye(2, dtype=int), False),
            (np.array([0, 0, 1]), np.array([[1, 0], [0, 1], [1, 0]]), True),
            (np.array([0, 0, 1]), np.array([[1, 1], [0, 0], [1, 0]]), False),
            (np.array([0, 0, 1]), np.array([[1, 0, 0], [0, 1, 1], [1, 0, 1]]), False),
            (np.array([0, 0, 1, 0]), np.array([[1, 0, 1], [0, 1, 1], [1, 0, 0], [0, 1, 0]]), True),
            (np.array([0, 0, 1, 1]), np.array([[1, 0, 1], [0, 1, 1], [1, 0, 0], [0, 1, 0]]), False),
            (
                np.array([0, 0, 1, 0]),
                np.array([[1, 0, 1, 0], [0, 1, 1, 0], [1, 0, 0, 0], [0, 1, 0, 1]]),
                False,
            ),
        ],
    )
    def test_independence(self, vector, basis, expected):
        """Test that linear independence and dependence are recognized correctly."""
        # input validation. This equality is an assumption of ``binary_is_independent``.
        assert math.binary_matrix_rank(basis) == min(basis.shape)

        is_indep = math.binary_is_independent(vector, basis)
        assert is_indep in (np.True_, np.False_)
        assert bool(is_indep) is expected

    def test_rank_deficient_basis(self):
        """Test that a rank-deficient basis yields False for any vector, since adding
        a column cannot raise the rank above ``min(basis.shape)``."""
        # Two identical columns: shape suggests rank up to 2, but actual rank is 1.
        basis = np.array([[1, 1], [0, 0], [1, 1]])
        assert math.binary_is_independent(np.array([0, 1, 0]), basis) is np.False_

        vectors = np.array([[0, 1], [1, 0], [0, 1]])
        assert np.array_equal(math.binary_is_independent(vectors, basis), [False, False])

    def test_batched(self):
        """Test that a batch of vectors, stacked as columns, is processed correctly."""
        basis = np.array([[1, 0], [0, 1], [1, 0]])
        # Columns are [0, 0, 1], [1, 1, 1] and [1, 0, 1]
        vectors = np.array([[0, 1, 1], [0, 1, 0], [1, 1, 1]])

        is_indep = math.binary_is_independent(vectors, basis)
        assert isinstance(is_indep, np.ndarray) and is_indep.dtype == bool
        assert np.array_equal(is_indep, [True, False, False])

    def test_batched_empty_basis(self):
        """Test a batch of vectors against an empty basis, for which only the zero vector
        is linearly dependent."""
        basis = np.zeros((3, 0), dtype=int)
        vectors = np.array([[0, 1, 0], [0, 1, 0], [0, 1, 1]])

        is_indep = math.binary_is_independent(vectors, basis)
        assert np.array_equal(is_indep, [False, True, True])

    @pytest.mark.parametrize(
        "vector_dtype, basis_dtype",
        [(bool, bool), (np.uint64, np.uint64), (bool, np.uint64), (np.uint64, bool)],
    )
    def test_dtypes(self, vector_dtype, basis_dtype):
        """Test that Boolean and unsigned integer inputs are treated as binary numbers, so that
        sums are taken modulo 2."""
        basis = np.array([[1, 0], [0, 1], [1, 1]], dtype=basis_dtype)
        # The first column is the sum of the basis columns, the second is independent
        vectors = np.array([[1, 1], [1, 0], [0, 0]], dtype=vector_dtype)

        assert math.binary_is_independent(vectors[:, 0], basis) is np.False_
        assert np.array_equal(math.binary_is_independent(vectors, basis), [False, True])

    def test_zero_length_vector(self):
        """Test that zero-length vectors, which are zero vectors, are dependent."""
        basis = np.empty((0, 0), dtype=int)

        assert math.binary_is_independent(np.empty(0, dtype=int), basis) is np.False_
        is_indep = math.binary_is_independent(np.empty((0, 2), dtype=int), basis)
        assert np.array_equal(is_indep, [False, False])

    @pytest.mark.parametrize("num_cols", [1, 4, 9])
    def test_batched_matches_single(self, num_cols):
        """Test that the batched evaluation matches looping over the vectors one by one."""
        r = 9
        basis = _make_random_regular_matrix(r, 40, seed=6212)[:, :num_cols]
        vectors = np.random.default_rng(1247).choice(2, size=(r, 13))

        is_indep = math.binary_is_independent(vectors, basis)
        expected = [math.binary_is_independent(vec, basis) for vec in vectors.T]
        assert is_indep.shape == (13,)
        assert np.array_equal(is_indep, expected)


class TestBinarySelectBasis:

    @pytest.mark.parametrize(
        "bits",
        [
            np.array([[0, 1, 0], [1, 0, 1]]),
            np.array([[0, 1, 1], [1, 0, 1]]),
            np.array([[1, 1, 1], [1, 0, 1]]),
            np.concatenate(
                [
                    _make_random_regular_matrix(15, 615, seed=9185),
                    np.random.default_rng(852).choice(2, size=(15, 85)),
                ],
                axis=1,
            ),
            np.concatenate(
                [
                    np.random.default_rng(52).choice(2, size=(32, 64)),
                    _make_random_regular_matrix(32, 5615, seed=985),
                ],
                axis=1,
            ),
        ],
    )
    def test_binary_select_basis_from_overcomplete(self, bits):
        """Test that ``binary_select_basis`` can be used to compute a basis over
        Z_2 out of overcomplete bit strings."""
        r, D = bits.shape
        basis, other_bits = math.binary_select_basis(bits)
        assert basis.shape == (r, r)
        assert _is_binary(basis)
        assert math.binary_matrix_rank(basis) == r

        assert other_bits.shape == (r, D - r)
        assert _is_binary(other_bits)

    @pytest.mark.parametrize(
        "bits",
        [
            # Incomplete matrices
            np.array([[0], [1]]),
            np.eye(15, dtype=int)[:, :14],
            np.array([[0, 1, 1], [1, 1, 0], [0, 1, 0], [1, 1, 0]]),
            # Complete matrices
            np.eye(1, dtype=int),
            np.eye(2, dtype=int),
            _make_random_regular_matrix(4, 14, seed=5214),
            _make_random_regular_matrix(15, 174, seed=514),
            _make_random_regular_matrix(55, 1074, seed=14),
        ],
    )
    def test_binary_select_basis_from_incomplete(self, bits):
        """Test that ``binary_select_basis`` can be used to compute a basis over
        Z_2 out of incomplete (or exactly complete) bit strings (to span the entire space)."""
        r, D = bits.shape
        basis, other_bits = math.binary_select_basis(bits)
        assert basis.shape == (r, D)
        assert _is_binary(basis)
        assert math.binary_matrix_rank(basis) == D

        assert other_bits.shape == (r, 0)
