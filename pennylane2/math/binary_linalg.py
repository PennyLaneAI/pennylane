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
"""This module contains linear algebraic functions over the binary numbers,
also referred to as finite field F_2, Galois field GF_2, or ℤ_2."""

import numpy as np

from pennylane2 import math


def binary_decimals(phi: float | np.ndarray, precision: int, unit: float = 1.0):
    r"""
    Compute the binary decimals :math:`X_{-1} X_{-2} \cdots X_{-p}` of the binary representation of :math:`\phi = (\cdots X_1 X_0.X_{-1} X_{-2} \cdots X_{-p} X_{-p-1} \cdots)_2` up to precision :math:`p`.

    For example, for :math:`\phi = 0.375` we obtain ``[0, 1, 1]`` because its binary representation is :math:`\phi = (0.011)_2` (:math:`0 \cdot 2^{-1} + 1 \cdot 2^{-2} + 1  \cdot 2^{-3} = \tfrac02 + \tfrac14 + \tfrac18 = 0.375`).

    It is often handy to calculate the binary decimals in some unit of :math:`2\pi` or :math:`4\pi`, depending on the convention for how angles are treated.
    For example, we often require the binary representation of the decimals of :math:`\phi` in phase factors such as :math:`\exp(-i \phi 2 \pi)`.
    In this case, we set the ``unit`` to :math:`2\pi`. In case we additionally divide the angle by 2, as is the case in rotation gates such as :class:`~.RZ`, we use a ``unit`` of :math:`4\pi`.

    Args:
        phi (float or np.ndarray): The number to be represented in binary.
        precision (int): The number of digits to keep.
        unit (float): The angle is to be in the unit of ``unit``, meaning we consider ``(phi % unit)/unit``. The default is :math:`1`.

    Returns:
        array: Binary representation of the decimals

    **Example**

    We round the binary representation of :math:`(0.11011)_2`, which simply yields :math:`(0.11)_2` from rounding down.

    >>> precision = 2
    >>> phi = (1 / 2 + 1 / 4 + 0 / 8 + 1 / 16 + 1 / 32) # = 0.84375
    >>> qp.math.binary_decimals(phi, precision)
    array([1, 1])

    When we pass the midpoint of the cut off decimals, we round up. In particular, for :math:`(0.1011)_2`, we round to :math:`(0.11)_2`:

    >>> phi = (1 / 2 + 0 / 4 + 1 / 8 + 1 / 16) # = 0.6875
    >>> qp.math.binary_decimals(phi, precision)
    array([1, 1])

    If we want to represent the angle for a rotation like :class:`~.RZ`, where the convention the angle is divided by :math:`2`, we want to specify the unit.
    For example, looking at :math:`(0.1011)_2 4\pi` we obtain the following:

    >>> phi = (1 / 2 + 0 / 4 + 1 / 8 + 1 / 16) * 4 * np.pi # = 0.6875 * 4pi
    >>> qp.math.binary_decimals(phi, precision, unit = 4 * np.pi)
    array([1, 1])

    Note that we always ignore the integer part. E.g., because :math:`(0.1111)_2` rounds to :math:`(1.0000)_2`, we obtain ``[0, 0]``:

    >>> phi = (1 / 2 + 1 / 4 + 1 / 8 + 1 / 16) # = 0.9375
    >>> qp.math.binary_decimals(phi, precision)
    array([0, 0])

    .. details::
        :title: Tie to even rule

        The non-trivial case is when we are exactly at the midpoint, i.e. the truncated bits are :math:`100`.
        In this case, the so-called tie to even rule kicks in. This is automatically handled by numpy under the hood.
        For example, take :math:`(0.10100)_2  = 0.625`. We can either round down to :math:`(0.10)_2  = 0.5`, or round up to :math:`(0.11)_2  = 0.75`, but it is a tie because both numbers
        are equally close to :math:`0.625`. The tie to even rule is handled under the hood by ``numpy.round`` as we convert the decimals to an integer by multiplying by ``2**precision``.
        In this case, we obtain :math:`0.625 * 2^2 = 2.5`, which is then rounded to the closest even integer, :math:`2`.
        Turning it back to a fraction we obtain :math:`\tfrac{2}{2^2} = 0.5 = (0.10)_2`.

        >>> phi = 1 / 2 + 0 / 4 + 1 / 8 + 0 / 16 + 0 / 32
        >>> qp.math.binary_decimals(phi, precision)
        array([1, 0])

        Note it is easier and cheaper to to simply translate the integer :math:`2=(10)_2` to its binary representation, which is equivalent.


    """
    phi = math.mod(phi, unit)
    phi_round = math.round(2**precision * phi / unit)
    return int_to_binary(phi_round.astype(int), precision)


def int_to_binary(integer: int | np.ndarray, width: int) -> np.ndarray:
    """Convert an integer or an array of integers to an array of bitstrings of
    given length, representing the integers as binaries.

    Args:
        integer (int | np.ndarray): Integer(s) to convert. Either a single integer or an
            array of integers.
        width (int): Length of the bitstrings to which the integer(s) are converted. Note
            that the ``width`` **least** significant bits corresponding to
            ``integers % 2**width`` are returned, discarding the most
            significant contributions if ``integer > 2**(width-1)-1``.

    Returns:
        np.ndarray: Array of bitstrings representing the ``integer`` input. If ``integer`` is an
        ``int``, the returned array has shape ``(width,)``. If ``integer`` is an array of
        shape ``S``, the returned array has shape ``(*S, width)``.


    **Example**

    We may compute the binary representation of the integer ``13`` on five bits, for example:

    >>> width = 5
    >>> print(qp.math.int_to_binary(13, width=width))
    [0 1 1 0 1]

    This matches the output of ``np.binary_repr`` but returns a numerical array instead
    of a string:

    >>> print(np.binary_repr(13, width=width))
    01101

    For an array-typed input, we obtain a new array with an additional axis in the last position,
    of size ``width``:

    >>> x = np.array([[7, 3], [17, 9], [2, 8]])
    >>> print(x.shape)
    (3, 2)
    >>> bits = qp.math.int_to_binary(x, width=width)
    >>> print(bits.shape)
    (3, 2, 5)

    The input ``integer`` can be reconstructed from the bit strings via

    >>> powers_of_two = 2**np.arange(width-1, -1, -1)
    >>> reconstruction = bits @ powers_of_two
    >>> print(reconstruction)
    [[ 7  3]
     [17  9]
     [ 2  8]]

    """
    shifts = np.arange(width - 1, -1, -1)  # [width-1, width-2, ... 1, 0]
    if isinstance(integer, int):
        return (integer >> shifts) % 2
    return (integer[..., None] >> shifts) % 2  # Broadcasting (new) shape (*S, 1) with (width,)


def binary_finite_reduced_row_echelon(binary_matrix, inplace=False):
    r"""Computes the `reduced row echelon form (RREF)
    <https://en.wikipedia.org/wiki/Row_echelon_form>`__ of a matrix with
    entries from the binary numbers, a.k.a. the finite field :math:`\mathbb{Z}_2`.

    Args:
        binary_matrix (array[int]): binary matrix
        inplace (bool): Whether to perform the modification of ``binary_matrix`` in place. Defaults
            to ``False``, making a copy before running the calculation.

    Returns:
        array[int]: reduced row-echelon form of the given ``binary_matrix``. The output has the
        same shape as the input. If ``inplace=True``, the returned array is the same object as
        the input ``binary_matrix``, which then has been modified in place.

    .. warning::

        This function is currently not compatible with JAX.

    **Example**

    >>> binary_matrix = np.array([[1, 0, 0, 0, 0, 1, 0, 0],
    ...                           [1, 0, 1, 0, 0, 0, 1, 0],
    ...                           [0, 0, 0, 1, 1, 0, 0, 1]])
    >>> print(qp.math.binary_finite_reduced_row_echelon(binary_matrix))
    [[1, 0, 0, 0, 0, 1, 0, 0],
     [0, 0, 1, 0, 0, 1, 1, 0],
     [0, 0, 0, 1, 1, 0, 0, 1]]
    """

    rref_mat = binary_matrix if inplace else binary_matrix.copy()
    shape = rref_mat.shape
    icol = 0

    for irow in range(shape[0]):
        while icol < shape[1] and not rref_mat[irow][icol]:
            # get the nonzero indices in the remainder of column icol
            non_zero_idx = rref_mat[irow:, icol].nonzero()[0]

            if len(non_zero_idx) == 0:  # if remainder of column icol is all zero
                icol += 1
            else:
                # find value and index of largest element in remainder of column icol
                krow = irow + non_zero_idx[0]

                # swap rows krow and irow
                rref_mat[irow, icol:], rref_mat[krow, icol:] = (
                    rref_mat[krow, icol:].copy(),
                    rref_mat[irow, icol:].copy(),
                )
        if icol < shape[1] and rref_mat[irow][icol]:
            # store remainder right hand side columns of the pivot row irow
            rpvt_cols = rref_mat[irow, icol:].copy()

            # get the column icol and set its irow element to 0 to avoid XORing pivot row with itself
            currcol = rref_mat[:, icol].copy()
            currcol[irow] = 0

            # XOR the right hand side of the pivot row irow with all of the other rows
            rref_mat[:, icol:] ^= np.outer(currcol, rpvt_cols)
            icol += 1

    return rref_mat


def binary_matrix_rank(binary_matrix: np.ndarray) -> int:
    r"""
    Find the rank of a matrix over :math:`\mathbb{Z}_2`.

    Args:
        binary_matrix (np.ndarray): Matrix of binary entries.

    Returns:
        int: Rank of ``binary_matrix`` over the finite field :math:`\mathbb{Z}_2`.

    Note that the ranks of a matrix over :math:`\mathbb{Z}_2` and over :math:`\mathbb{Z}` (or
    :math:`\mathbb{R}`) may differ.

    This function does not modify the input.

    .. warning::

        This function is currently not compatible with JAX.

    **Example**

    Consider the following binary matrix of shape ``(4, 4)``:

    >>> binary_matrix = np.array([
    ...     [0, 1, 1, 0],
    ...     [0, 1, 0, 1],
    ...     [1, 0, 1, 1],
    ...     [1, 0, 0, 0],
    ... ])
    >>> print(binary_matrix.shape)
    (4, 4)

    We may compute its rank over :math:`\mathbb{Z}_2` and find that it does not have full rank:

    >>> print(qp.math.binary_matrix_rank(binary_matrix))
    3

    Note that it would have full rank over the real numbers :math:`\mathbb{R}`:

    >>> print(qp.math.linalg.matrix_rank(binary_matrix))
    4

    """
    binary_matrix = binary_matrix.copy()
    rank = 0
    while len(binary_matrix):
        # Take last row as potential pivot and reduce remaining matrix
        binary_matrix, pivot = binary_matrix[:-1], binary_matrix[-1]
        if np.any(pivot):
            # If it the potential pivot is not all zeros, it provides a new degree of freedom
            rank += 1
            # Find least significant bit that is set to 1 in the pivot
            least_sig_bit = np.where(pivot)[0][-1]
            # XOR all rows with the pivot that have the bit in the position least_sig_bit set to 1
            binary_matrix[np.where(binary_matrix[:, least_sig_bit])] ^= pivot
    return rank


def binary_solve_linear_system(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    r"""Solve the linear system of equations :math:`Ax=b` over the Booleans/:math:`\mathbb{Z}_2`,
    where :math:`A` is assumed to be regular, i.e., non-singular.
    The implementation is based on Gaussian elimination to bring the augmented matrix :math:`(A|b)`
    into (reduced) row echelon form via :func:`~.math.binary_finite_reduced_row_echelon`.

    Args:
        A (np.ndarray): Square matrix of the linear system of equations with binary entries.
        b (np.ndarray): Binary coefficient vector with same length as ``A``.

    Returns:
        np.ndarray: Binary solution vector with same length as ``A`` and ``b``.

    .. warning::

        This function is currently not compatible with JAX.

    **Example**

    Consider a simple regular Boolean matrix ``A`` and a coefficient vector ``b``:

    >>> A = np.array([
    ...     [1, 0, 0],
    ...     [0, 1, 1],
    ...     [1, 0, 1]
    ... ])
    >>> b = np.array([1, 1, 1])

    Then we can solve the system ``A@x=b`` for ``x`` over :math:`\mathbb{Z}_2`:

    >>> x = qp.math.binary_solve_linear_system(A, b)
    >>> print(x)
    [1 1 0]

    Internally, this is done with the Gauss-Jordan elimination of the extended matrix ``(A | b)``.
    Indeed, we can verify that ``A @ x = b`` (over :math:`\mathbb{Z}_2`):

    >>> print(np.allclose((A @ x) % 2, b))
    True

    """
    # Create augmented matrix for Gauss-Jordan elimination. This also creates a copy so that the
    # input ``A`` is not modified in place, and we can skip copying within the echelon form call
    rref = np.hstack([A, b[:, None]])
    rref = binary_finite_reduced_row_echelon(rref, inplace=True)

    if np.any(np.sum(rref[:, :-1], axis=1) == 0):
        # Matrix A is singular
        raise np.linalg.LinAlgError("Singular binary matrix.")

    # Potential solution is written in the last column of the augmented matrix after obtained RREF
    return rref[:, -1]


def binary_is_independent(vector: np.ndarray, basis: np.ndarray) -> np.ndarray | np.bool_:
    r"""Check whether a binary vector, i.e., a bitstring, is
    linearly independent (over :math:`\mathbb{Z}_2`) of a basis of binary vectors, given as column
    vectors of a matrix.

    Args:
        vector (np.ndarray): Binary vector to check, of shape ``(r,)``. Multiple vectors may be
            checked at once by passing them as the columns of an array of shape ``(r, k)``.
        basis (np.ndarray): Basis of binary vectors against which ``vector`` is checked. It
            should have shape ``(r, m)`` and rank ``min(r, m)``. I.e., the columns of ``basis``
            all need to be linearly independent.

    Returns:
        ``np.bool_`` or np.ndarray: Whether ``vector`` is linearly independent of ``basis`` over
        :math:`\mathbb{Z}_2`. For a single vector, this is a NumPy Boolean scalar; for ``k``
        vectors, it is a Boolean array of shape ``(k,)``.

    .. warning::

        This function is currently not compatible with JAX.

    **Example**

    Consider the basis consisting of the two columns ``[1, 0, 1]`` and ``[0, 1, 0]``:

    >>> basis = np.array([[1, 0], [0, 1], [1, 0]])

    The vector ``[0, 0, 1]`` is not in the span of this basis:

    >>> qp.math.binary_is_independent(np.array([0, 0, 1]), basis)
    np.True_

    We may check multiple vectors at once by stacking them as columns. Here we check
    ``[0, 0, 1]``, ``[1, 1, 1]`` and ``[1, 0, 1]``, of which only the first is independent
    of ``basis``:

    >>> vectors = np.array([[0, 1, 1], [0, 1, 0], [1, 1, 1]])
    >>> qp.math.binary_is_independent(vectors, basis)
    array([ True, False, False])

    """
    # We assume ``basis`` to have full rank.
    if vector.ndim not in (1, 2):
        raise ValueError(
            f"Only a single vector or a batch of vectors is supported, got {vector.ndim=}."
        )
    if basis.ndim != 2:
        raise ValueError(
            f"`basis` should be a two-dimensional array of shape (r, m), got {basis.shape=}."
        )
    r = vector.shape[0]
    if basis.shape[0] != r:
        raise ValueError(
            "The columns of `basis` should have the same length as `vector`. "
            f"Got {vector.shape=} and {basis.shape=}"
        )

    batched = vector.ndim == 2
    vectors = vector.T if batched else vector[np.newaxis]

    # The non-zero rows of the RREF of ``basis.T`` span the column space of ``basis``
    rref = binary_finite_reduced_row_echelon(basis.T)
    pivot_rows = rref[np.any(rref, axis=1)]

    basis_rank = min(basis.shape)
    if r == 0 or len(pivot_rows) < basis_rank:
        # A zero-length vector is the zero vector, which is always dependent. If ``basis`` is
        # rank-deficient, adding a column can not raise the rank above basis_rank
        return np.zeros(len(vectors), dtype=bool) if batched else np.False_

    # Eliminate the pivot entries of each vector. A vector lies in the span of ``basis``
    # if and only if nothing is left after this elimination.
    pivot_cols = np.argmax(pivot_rows, axis=1)
    pivot_entries = vectors[:, pivot_cols]
    if pivot_entries.dtype == bool and pivot_rows.dtype == bool:
        # The matrix product of Boolean arrays combines terms with OR
        pivot_entries = pivot_entries.astype(int)
    residual = vectors ^ ((pivot_entries @ pivot_rows) % 2)

    independent = np.any(residual, axis=1)
    return independent if batched else independent[0]


def binary_select_basis(bitstrings: np.ndarray):
    r"""Select bitstrings from an array of bitstrings that form a basis
    for the column space of the array. Also returns the bitstrings that were not selected.

    Args:
        bitstrings (np.ndarray): Input bitstrings. The columns of the array span the space for
            which a basis is selected.

    Returns:
        tuple[np.ndarray, np.ndarray]: Two binary arrays. The first contains a selection of columns from
        ``bitstrings`` that form a basis for the column space of ``bitstrings`` over
        :math:`\mathbb{Z}_2`. The second contains all other columns.

    .. warning::

        This function is currently not compatible with JAX.
    """
    r = bitstrings.shape[0]
    basis = np.zeros((r, 0), dtype=int)
    other_cols = []
    for col in bitstrings.T:
        if basis.shape[1] < r and binary_is_independent(col, basis):
            basis = np.concatenate([basis, col[:, None]], axis=1)
        else:
            other_cols.append(col)

    if not other_cols:
        other_cols = np.zeros((r, 0), dtype=int)
    else:
        other_cols = np.array(other_cols).T
    return basis, other_cols
