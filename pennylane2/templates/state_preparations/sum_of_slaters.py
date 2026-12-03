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
r"""Contains the SumOfSlatersPrep template."""

from collections import defaultdict, namedtuple
from functools import lru_cache
from itertools import combinations, product
from numbers import Integral

import numpy as np

import pennylane2 as qp
from pennylane2 import allocate, for_loop, math
from pennylane2.core.operator import Operator2
from pennylane2.decomposition import (
    add_decomps,
    register_condition,
    register_resources,
)
from pennylane2.ops.op_math.adjoint2 import _adjoint_abstract
from pennylane2.typing import AbstractArray, Bool, TensorLike, Wire
from pennylane2.wires import WiresLike

SoSData = namedtuple("data", ["u_bits", "b_bits", "d", "r", "m"])
r"""This is a data container for preprocessed SumOfSlatersPrep data.

Args:
    u_bits (np.ndarray): Encoding bit strings obtained from ``compute_sos_encoding``.
    b_bits (np.ndarray): Enumeration bit strings obtained from ``compute_sos_encoding``.
    d (int): Number of enumeration qubits, given by :math:`\lceil \log_2(D)\rceil` where :math:`D`
        is the number of Slater determinants populated in the state to be prepared.
    r (int): Number of bits required after reducing the state ``indices`` with ``select_sos_rows``.
    m (int): Number of encoding qubits. Equals either :math:`2d-1` when compression is used or
        :math:`r` when the identity encoding is used.
"""


_COMPRESSION_PAIRWISE_ENTRY_LIMIT = 2**25
"""
Put a limit on the amount of work done by the compression optimization's pre-processing.
This limit corresponds roughly to ~1GB peak memory usage:
   2**25 (pairwise scalar entries) * 8 (size of int64) * 4 (overhead)

The limit bounds the pairwise-difference arrays constructed by ``_find_single_w`` and
``_find_ell``. The latter may perform the pairwise work repeatedly, so this limits peak memory
but does not strictly bound total runtime.
"""


def _sos_encoding_size(r: int, D: int) -> int:
    """Choose the encoding width, falling back to identity above the pairwise-entry limit."""
    compressed_size = 2 * math.ceil_log2(D) - 1
    if r <= compressed_size:
        return r

    # _find_single_w constructs one r-component difference vector for each unordered pair of
    # bitstrings. This also upper-bounds the size of the pairwise constructions in _find_ell.
    num_pairwise_entries = r * (D * (D - 1) // 2)
    if num_pairwise_entries > _COMPRESSION_PAIRWISE_ENTRY_LIMIT:
        return r
    return compressed_size


def _columns_differ(bits: np.ndarray) -> bool:
    r"""Check whether all columns of a bit array differ pairwise.

    Args:
        bits (np.ndarray): Array of bits (zeros and ones) to check for differing column count.

    Returns:
        bool: Whether all columns of ``bits`` differ.

    Note that this is not a rank check over :math:`\mathbb{Z}_2`, because
    we test the columns to differ, not to be linearly independent (linear
    independence implies being different, but not conversely).

    **Example**

    Consider three differing columns of length 2:

    >>> from pennylane2.templates.state_preparations.sum_of_slaters import _columns_differ
    >>> differing_bits = np.array([[1, 0, 1], [0, 1, 1]])
    >>> print(differing_bits)
    [[1 0 1]
     [0 1 1]]
    >>> _columns_differ(differing_bits)
    True

    This is opposed to columns of length 2 where the first and third column are the same:

    >>> redundant_bits = np.array([[1, 0, 1], [0, 1, 0]])
    >>> print(redundant_bits)
    [[1 0 1]
     [0 1 0]]
    >>> _columns_differ(redundant_bits)
    False

    """
    if bits.size == 0 or bits.shape[1] <= 1:
        return True
    sorted_col_indices = np.lexsort(bits)
    sorted_bits = bits[:, sorted_col_indices]
    differences = np.any(sorted_bits[:, 1:] != sorted_bits[:, :-1], axis=0)
    # if all adjacent pairs are different, then all columns are unique.
    return all(differences)


def select_sos_rows(bits: np.ndarray) -> tuple[list[int], np.ndarray]:
    r"""Select rows of a bit array of differing columns such that the stacked array of the
    selected rows still contains differing columns. Also memorizes the row indices of the input
    array that were selected.

    Args:
        bits (np.ndarray): Bit array with differing columns

    Returns:
        tuple[list[int], np.ndarray]: Selected row indices to obtain the reduced bit array,
        and the reduced bit array itself. If ``bits`` had shape ``(n_rows, n_cols)`` and the list
        of row indices has length ``r``, the reduced bit array has shape ``(r, n_cols)``.

    .. note::

        This function does not come with an optimality guarantee about the number of selected rows.
        That is, there may be selections of fewer rows that maintain differing columns.

    Under the hood, this method is not selecting rows, but instead greedily removes rows from the
    input. We first attempt to remove rows with a mean weight far away from 0.5, as they are
    generically less likely to differentiate many columns from each other.

    **Example**

    Let's generate a random bit array of ``D = 8`` differing columns of length ``n = 6``, by first
    sampling unique integers from the range ``(0, 2**n)`` and converting them to bitstrings.

    >>> np.random.seed(31)
    >>> D = 8
    >>> n = 6
    >>> ids = np.random.choice(2**n, size=D, replace=False)
    >>> bitstrings = qp.math.int_to_binary(ids, width=n).T
    >>> print(bitstrings)
    [[0 0 0 1 0 0 1 0]
     [0 0 0 1 0 1 1 1]
     [0 0 0 0 0 1 0 0]
     [0 1 1 1 1 1 1 1]
     [1 0 0 1 1 1 0 0]
     [0 0 1 1 1 0 1 1]]

    Then let's select rows that maintain the uniqueness of the rows:

    >>> from pennylane2.templates.state_preparations.sum_of_slaters import select_sos_rows
    >>> selectors, new_bits = select_sos_rows(bitstrings)
    >>> selectors
    [0, 1, 4, 5]

    Indeed, selecting the indicated rows of ``bitstrings``, we still find
    unique columns:

    >>> print(new_bits)
    [[0 0 0 1 0 0 1 0]
     [0 0 0 1 0 1 1 1]
     [1 0 0 1 1 1 0 0]
     [0 0 1 1 1 0 1 1]]

    In general, the number of rows :math:`r` selected by the method will satisfy
    :math:`\log_2(n_{\text{col}})\leq r\leq \min(n_{\text{row}}, n_{\text{col}})` if
    :math:`(n_{\text{row}}, n_{\text{col}})` is the shape of the input array.

    """
    if bits.shape[1] == 1:
        # If there is a single column, we can make our life a bit easier
        return [0], bits[:1]

    selectors = list(range(len(bits)))

    while len(selectors) > 1:  # We will want to keep at least one row
        # compute weight of each row. We'll try to first remove rows with a
        # mean weight far away from 0.5
        weights = math.mean(bits, axis=1)
        ordering = math.argsort(math.abs(0.5 - weights))
        for i in reversed(ordering):
            # Check whether the array with row ``i`` removed still has unique columns
            new_bits = math.concatenate([bits[:i], bits[i + 1 :]])
            if _columns_differ(new_bits):
                # If the columns remain unique, remove the row and the row index from selectors
                del selectors[i]
                bits = new_bits
                break
        else:
            # If no row could be removed, stop the process
            break

    return selectors, bits


def _find_ell(bits_basis: np.ndarray, set_M: np.ndarray, set_N: np.ndarray) -> np.ndarray:
    r"""Find replacement vector :math:`\ell` to construct lower-rank set of bit strings during
    iterative computation of kernel space :math:`\mathcal{W}` in ``_find_w``.

    In more general terms, we get as input a basis ``bits_basis``,
    a set ``set_M`` of bitstrings that are spanned by all but the last bitstring in that basis
    (i.e. all these bitstrings have coefficient ``0`` for the last basis bitstring),
    as well as a set ``set_N`` of bitstrings that require the last bitstring of the basis
    (i.e. all these bitstrings have coefficient ``1`` for the last basis bitstring).
    For this second set, define ``set_N_prime`` to be the bitstrings in ``set_N`` where we
    subtracted away the contribution of the last basis bitstring
    (i.e. all these bitstrings have been toggled manually to have coefficient ``0`` for the last
    bitstring).

    For this input, the task is then to find a vector/bitstring ``ell`` that is spanned by
    all but the last bitstrings in ``bits_basis`` such that it is not part of ``set_M``,
    ``set_N_prime`` or the set of differences (=sums, over ℤ_2) between bitstrings in ``set_M`` and
    ``set_N_prime``. Finally, we also avoid the zero bitstring.
    Note that this search for ``ell`` is brute-forced: We iterate over all
    integers in a suitable range, translate them to bitstrings, multiply those bitstrings with the
    basis vectors, and check whether the result is in the set of bitstrings we want to avoid.

    Args:
        bits_basis (np.ndarray): Basis of ``B`` bitstrings of length ``r``, should have
            shape ``(r, A)``.
        set_M (np.ndarray): Set of ``n`` bitstrings of length ``r`` that are representable by
            all but the last basis bitstring in ``bits_basis``. Should have shape ``(r, n)``
        set_N (np.ndarray): Set of ``D-1-n`` bitstrings (where ``n`` is given by the shape of
            ``set_M`` and ``D`` is the number of all Slater determinants in the SOS algorithm) that
            require the last basis bitstring in their representation in ``bits_basis``. Should have
            shape ``(r, D-1-n)``.

    Returns:
        np.ndarray: New bitstring that avoids the described set of bitstrings, and is spanned by
        all but the last basis vector in ``bits_basis``. Will have shape ``(r,)``.

    """
    # Number of bits
    r = len(bits_basis)
    # Vector to be replaced
    v_r = bits_basis[:, -1]
    # Step 5: Map the set N to N', containing the components that are spanned by
    # all basis vectors except for v_r
    set_N_prime = set_N + v_r[:, None]
    # Compute all differences (=sums, over ℤ_2) of vectors in M and N'
    if set_M.shape[1] == 0 or set_N.shape[1] == 0:
        combs = np.zeros((r, 0), dtype=int)
    else:
        combs = np.array([m + m_prime for m, m_prime in product(set_M.T, set_N_prime.T)]).T
    zero = np.zeros((r, 1), dtype=int)
    # Collect all bitstrings that ell may not be equal to. Note that we have
    # ``set_M.shape[1] + set_N.shape[1] + 1 = D``, where D is the number of total bitstrings in
    # the algorithm. Thus, the size of ``all_bitstrings_to_avoid`` is bounded from above by
    # D + max_{0≤n≤D-1} (n * (D-1-n)) = (D+1)^2/4.
    # Further, we only call ``_find_ell`` in ``_find_w`` for ``t>1``, i.e.
    # we know that r≥m+2=2d+1. Thus, 2^(r-2)≥D^2/2>(D+1)^2/4 for D>2.
    all_bitstrings_to_avoid = np.concatenate([set_M, set_N_prime, combs, zero], axis=1) % 2

    for i in range(2 ** (r - 2)):
        # Translate number to bitstring, interpret it as component vector for the basis (by
        # multiplying the basis into the bitstring), and check whether it avoids all bitstrings
        # that we need to avoid (stored in ``all_bitstrings_to_avoid``)
        ell_bits_in_basis = math.int_to_binary(i, width=bits_basis.shape[1] - 1)
        ell = (bits_basis[:, :-1] @ ell_bits_in_basis) % 2
        if not np.any(np.all(ell[:, None] == all_bitstrings_to_avoid, axis=0)):
            break
    else:
        raise ValueError(
            "Unexpected exception: ell should always be guaranteed to exist."
        )  # pragma: no cover
    return ell


def _find_single_w(bits):
    r"""Brute force search a bitstring that differs from all input bitstrings (read as columns
    of the input array) and from all pairwise differences (=sums, over Z_2) of the input
    bitstrings.

    Args:
        bits (np.ndarray): Bitstrings to find a differing bitstring from (taking differences into
            account as well). We denote its shape as ``(r, D)``.

    Returns:
        np.ndarray: Bitstring that differs from all columns in ``bits`` and from all pairwise
        differences of columns in ``bits``. Has shape ``(r, 1)``.

    This function uses comparison of 64-bit integers to test for uniqueness. The resulting
    limitation to ``r<=64`` is avoided by working with the first 64 bits only if ``r>64``.
    Memory limitations of ``bits.size<1.199e21`` guarantee that there will still be a new
    bitstring that we can find. We then just append ``r-64`` zeroes to pad the found bitstring
    to the required length ``r``.
    """
    r, D = bits.shape
    if r > 64:
        # Even if there are more than 64 bits, we can assume that the first 64 bits have
        # enough room for a new unique bitstring, because 2**64 bitstrings of length 65
        # don't fit into any reasonable memory (150Exabytes raw information content)
        # Once we found a differing bitstring on the first 64 bits, we can just append any bits
        # to bring ``w`` to length ``r``.
        bits = bits[:64]
        zeroes_to_append = r - 64
        r = 64
    else:
        zeroes_to_append = 0

    if D > 1:
        diffs = np.array([(v_i - v_j) for v_i, v_j in combinations(bits.T, r=2)]).T % 2
    else:
        diffs = np.zeros((r, 0), dtype=int)

    # Powers of two
    powers = 2 ** np.arange(r - 1, -1, -1)
    # Compute the integer representation of each column and each difference of columns
    ints = set(np.dot(powers, np.concatenate([bits, diffs], axis=1)))
    unoccupied = next(i for i in range(1, len(ints) + 1) if i not in ints)
    w = math.int_to_binary(unoccupied, width=r)
    if zeroes_to_append:
        w = np.concatenate([w, np.zeros(zeroes_to_append, dtype=int)])
    return w[:, None]


def _step_3_in_find_w(bits_basis, other_bits):
    """Step 3 of _find_w, which finds the single remaining vector w_1 once all other basis
    vectors have been peeled off iteratively (i.e. the reduced problem has t=1). Returns the
    vector with shape ``(r,)``."""
    r = bits_basis.shape[0]
    all_bits = np.concatenate([bits_basis, other_bits], axis=1)
    # Compute set(V) ∪ (set(V) - set(V)). We will skip 0 by starting our search at 1 below
    diffs = np.array([(v_i - v_j) for v_i, v_j in combinations(all_bits.T, r=2)]).T % 2
    all_bitstrings_to_avoid = np.concatenate([all_bits, diffs], axis=1)

    # Note that the set ``all_bitstrings_to_avoid`` has size at most D+(D^2-D)/2=(D^2+D)/2
    # We want to find a new bitstring that avoids all these bit strings, so we need to iterate
    # over a range that is larger than (D^2+D)/2 by at least one.
    # For r<=m+1, we actually never call ``_find_w``, so that we know r≥m+2=2d+1. This implies:
    # 2^(r-1) ≥ D^2 > (D^2+D)/2 (for D>1),
    # so that 2^(r-1) candidates are enough to find a new vector.
    for i in range(1, 2 ** (r - 1)):
        w_bits_in_basis = math.int_to_binary(i, width=bits_basis.shape[1] - 1)
        w = (bits_basis[:, :-1] @ w_bits_in_basis) % 2
        if not np.any(np.all(w[:, None] == all_bitstrings_to_avoid, axis=0)):
            return w

    raise ValueError("Unexpected exception: There should always be a w found.")  # pragma: no cover


def _find_w(bits_basis, other_bits, t):
    r"""Compute the kernel space W from the original bit strings, including a basis for their
    column space. See the documentation of ``compute_sos_encoding`` for details.

    The vectors :math:`\{w_k\}` are constructed iteratively: in each iteration we peel off the
    last basis vector, reducing the problem from ``t`` to ``t-1``, and record one replacement
    vector ``w_t``. This continues until a single vector ``w_1`` remains, which is found by brute
    force in ``_step_3_in_find_w``. The recorded vectors are then assembled into ``W`` with
    columns ordered as ``[w_1, w_2, ..., w_t]``.
    """
    # Vectors w_t, w_{t-1}, ..., w_1 collected in the order they are found, i.e. with decreasing
    # index. They are reversed and stacked into W after the loop.
    w_vectors = []

    # We peel off one basis vector per iteration, reducing the problem from t to t-1, until a
    # single vector w_1 remains.
    for _ in range(t - 1):
        v_r = bits_basis[:, -1]
        bits_without_v_r = np.concatenate([bits_basis[:, :-1], other_bits], axis=1)

        # Step 4: Split the set of bitstrings into three sets:
        #  - set_M <> \mathcal{M}
        #  - v_r <> \{v_l\}
        #  - set_N <> \mathcal{N}
        indep_of_reduced_basis = math.binary_is_independent(bits_without_v_r, bits_basis[:, :-1])

        # Note that the first columns of set_M are guaranteed to match bits_basis[:, :-1]
        set_M = bits_without_v_r[:, ~indep_of_reduced_basis]
        set_N = bits_without_v_r[:, indep_of_reduced_basis]

        # Step 6: Brute-force search bitstring ell to replace v_l. Step 5 is included in _find_ell
        ell = _find_ell(bits_basis, set_M, set_N)

        # Step 7: Compute new set sub_bits <> \mathcal{V}' of bitstrings in span of
        #         bits_basis[:, :-1], which is processed in the next iteration to find the next
        #         replacement vector.
        w_t = (v_r + ell) % 2
        w_vectors.append(w_t)
        _set_N = (set_N + w_t[:, None]) % 2
        sub_bits = np.concatenate([set_M, ell[:, None], _set_N], axis=1)

        # Peel off the last basis vector and continue with the reduced problem.
        other_bits = sub_bits[:, bits_basis.shape[1] - 1 :]
        bits_basis = bits_basis[:, :-1]

    # Step 3: brute-force search of the single remaining vector w_1
    w_vectors.append(_step_3_in_find_w(bits_basis, other_bits))

    # Step 8: Reverse back into increasing index order and stack the vectors as the columns of W,
    #         i.e. ordered as [w_1, w_2, ..., w_t].
    return np.stack(w_vectors[::-1], axis=1)


def _find_U_from_W(W):
    """Compute a linearly independent set of vectors ``{u_i}_i`` that satisfy the equations
    ``u_i @ W = 0`` for a "tall" rectangular matrix ``W`` with maximal rank.

    That is, we compute a basis for the kernel of ``W``, which has the shape ``(r, t)`` with
    ``r>=t`` and has rank ``t``. For this, we construct the augmented matrix ``A = (W | 1_r)``,
    where ``1_r`` is the identity matrix in ``r`` dimensions. Then, we compute the (reduced)
    row echelon form of ``A`` and read out the last ``r-t`` rows of the appended part in ``A``,
    i.e. the last ``r-t`` rows of the last ``r`` columns.
    """
    r, t = W.shape
    # Create augmented matrix for Gauss-Jordan elimination.
    A = np.concatenate([W, np.eye(r, dtype=int)], axis=1)
    A = math.binary_finite_reduced_row_echelon(A, inplace=True)
    U = A[t:, t:]
    return U


def compute_sos_encoding(bits):
    r"""Map :math:`D` different bitstrings of length :math:`r` to :math:`D` different
    bitstrings :math:`b`. The encoding length is :math:`m = \min(r, 2d-1)` where
    :math:`d=\lceil\log_2(D)\rceil`, unless the pairwise-difference construction would result
    in an unreasonable runtime and/or memory requirement, in which case the identity encoding with
    :math:`m=r` is used. The function computes both the mapping :math:`U` and the output
    bitstrings :math:`b`.
    This algorithm forms the constructive proof of Lemma 1 in
    `Fomichev et al., PRX Quantum 5, 040339 <https://doi.org/10.1103/PRXQuantum.5.040339>`__.
    It is the main classical coprocessing step required for the sparse state preparation
    (sum-of-Slaters preparation) presented in this paper, enabling its resource efficiency.

    Args:
        bits (np.ndarray): Bitstrings of length :math:`r` that are input into Lemma 1. The i-th
            bitstring :math:`v_i` is stored in the :math:`i`-th column, so that for :math:`D`
            bitstrings, the input shape is :math:`(r, D)`.

    Returns:
        tuple[np.ndarray]: Two bit arrays. The first is :math:`U`, which maps the input ``bits``
        to :math:`D` distinct bitstrings :math:`\{b_i\}` of length :math:`m`. The second array
        are the bitstrings :math:`\{b_i\}` themselves, stored as columns.

    .. warning::

        It is recommended to first subselect bits via :func:`~.select_sos_rows` in order to
        work with a reduced input here.
        Furthermore, this function assumes that the bitstrings are not overly redundant, so
        that it might error out if ``select_sos_rows`` is not used.

    .. note::

        Compression constructs collections of pairwise differences with quadratic scaling in
        the number of bitstrings. If they contain more than ~32 million scalar entries, a
        conservative proxy for approximately 1 GiB of peak memory, this function returns the
        identity encoding instead.

    .. seealso:: :func:`~.select_sos_rows`

    **Example**

    Consider an array of bits with distinct columns:

    >>> bits = np.array([
    ...     [0, 1, 1, 0, 1, 0, 0],
    ...     [0, 0, 1, 1, 1, 0, 0],
    ...     [1, 1, 1, 1, 1, 1, 1],
    ...     [0, 0, 1, 0, 0, 0, 1],
    ...     [1, 1, 0, 0, 0, 0, 1],
    ...     [0, 0, 0, 0, 0, 1, 1],
    ... ])
    >>> from pennylane2.templates.state_preparations.sum_of_slaters import (
    ...     compute_sos_encoding, _columns_differ
    ... )
    >>> print(_columns_differ(bits))
    True
    >>> print(bits.shape)
    (6, 7)

    Our goal is to encode these bitstrings as new, distinct bitstrings of length ``m=5``:

    >>> D = bits.shape[1]
    >>> m = 2 * qp.math.ceil_log2(D) - 1
    >>> print(m)
    5

    We can achieve this with ``compute_sos_encoding``, which computes the encoding matrix ``U``
    and the obtained encoded bitstrings ``b``:

    >>> U, b = compute_sos_encoding(bits)
    >>> print(U)
    [[1 0 0 0 0 0]
     [0 1 0 0 0 0]
     [0 0 1 0 0 0]
     [0 0 0 1 0 0]
     [0 0 0 0 1 0]]
    >>> print(b)
     [[0 1 1 0 1 0 0]
     [0 0 1 1 1 0 0]
     [1 1 1 1 1 1 1]
     [0 0 1 0 0 0 1]
     [1 1 0 0 0 0 1]]
    >>> print(_columns_differ(b))
    True

    The encoded bitstrings ``b`` are provided for convenience. They can equivalently be computed
    from ``U`` and the input ``bits`` via ``(U @ bits) % 2``:

    >>> np.array_equal((U @ bits) % 2, b)
    True

    Note that in this particular example, we could have achieved the reduction simply by selecting
    :math:`4<m` rows of the input bits, still obtaining different bitstrings. There is a function
    that does just that:

    >>> from pennylane2.templates.state_preparations.sum_of_slaters import select_sos_rows
    >>> select_ids, sub_bits = select_sos_rows(bits)
    >>> print(sub_bits)
    [[0 1 1 0 1 0 0]
     [0 0 1 1 1 0 0]
     [0 0 1 0 0 0 1]
     [1 1 0 0 0 0 1]]

    In practice, this sub-selection of bits via ``select_sos_rows`` is combined with
    ``compute_sos_encoding`` to achieve lowest cost. Note that there may be edge cases where
    ``compute_sos_encoding`` errors out if ``select_sos_rows`` is not used before, because
    the input bitstrings are too redundant in this case.

    .. details::
        :title: Implementation notes

        We are given :math:`D` distinct bitstrings :math:`\{v_i\}` with length :math:`r`.
        We assume :math:`D\geq r` and :math:`\operatorname{rank}(V)\geq r`, which can always
        be achieved by first calling ``select_sos_rows`` on the bitstrings.

        Our goal is to find a linear map :math:`U:\mathbb{Z}_2^{r}\to \mathbb{Z}_2^{m}` from
        the input bitstrings to :math:`D` new distinct bitstrings with length
        :math:`m\leq 2d-1`, where :math:`d:=\lceil\log_2(D)\rceil`, such that

        .. math::

            U(v_i-v_j)\neq 0 \ \ \forall i, j, \quad\text{and}\quad
            U(v_i)\neq 0 \ \ \forall i \quad\text{unless}\quad v_i=0.

        It will be instructive to rewrite this as

        .. math::

            v_i-v_j\not\in \ker U \ \ \forall i, j, \quad\text{and}\quad
            v_i\not\in \ker U \ \ \forall i \quad\text{unless}\quad v_i=0.\qquad(1)

        We will speak of :math:`U` and its matrix representation of zeros and ones interchangeably.
        Since :math:`k` bits can represent at most :math:`2^k` different bitstrings, we know that
        :math:`D` different bitstrings :math:`\{v_i\}` require at least :math:`d` bits to
        be represented, i.e. we know that :math:`r\geq d`. We will proceed in two cases from
        here on, differentiated by :math:`r`.

        **Case 1:** :math:`d\leq r\leq 2d-1`

        In this case, we do not need to do anything; the bitstrings :math:`\{v_i\}` already
        have length :math:`m:=r\leq 2d-1`, so we simply set :math:`U` to be the identity map.
        This scenario may actually occur in practice, and it leads to simplifications of the
        quantum circuit for the state preparation. This depends on the specific bitstrings, though.
        This case is handled directly in the main function of ``compute_sos_encoding``.

        **Case 2:** :math:`2d-1 < r`

        Fix :math:`m=2d-1` and define :math:`t:=r-m` so that :math:`r=m+t`. According to the rank
        theorem, any candidate linear map :math:`U` satisfies :math:`\dim (\mathrm{Im} U) + \dim (\ker U)=r`.
        If we guarantee linear independence of the rows of :math:`U`, we know that
        :math:`\dim (\mathrm{Im} U)` matches the dimensions of the target space, :math:`m`, and thus
        :math:`\dim (\ker U)=r-m=t`.

        Our strategy now will be to find :math:`t` linearly independent vectors :math:`\{w_k\}`
        such that the space :math:`\mathcal{W}:=\operatorname{span}\{w_1, \dots w_t\}` spanned by them satisfies

        .. math::

            v_i-v_j\not\in \mathcal{W} \ \ \forall i, j, \quad\text{and}\quad
            v_i\not\in \mathcal{W} \ \ \forall i \quad\text{unless}\quad v_i=0.\qquad (2)

        and to construct a map :math:`U` with linearly independent rows such that
        :math:`U w_k=0 \ \ \forall k`, i.e. :math:`\mathcal{W}\subset\ker U`. Given that we know the
        kernel dimension to be :math:`t` and :math:`\dim(\mathcal{W})=t`, this will imply
        :math:`\mathcal{W}=\ker U`.

        .. admonition:: Math comment

            To see that this strategy actually ensures :math:`U` to have the
            properties we are after, assume that :math:`U v_i=0` for some :math:`i` with
            :math:`v_i\neq 0` (or :math:`U(v_i-v_j)` for some :math:`(i,j)`). Due to
            :math:`\ker U=\mathcal{W}`, this would imply :math:`v_i\in\mathcal{W}` (or
            :math:`v_i-v_j\in\mathcal{W}`), which is false by construction of the vectors
            :math:`\{w_k\}`, in particular due to Eq. (2).

        The main work thus is to actually construct these vectors :math:`\{w_k\}`
        with the required properties. The construction of the map :math:`U` itself will then be a
        simple linear algebraic task. We perform the construction of the vectors iteratively,
        corresponding to a proof by induction on :math:`t`.

        Given :math:`D` vectors :math:`\{v_i\}` of length :math:`r` with rank :math:`r` (i.e.,
        there are at least :math:`r` linearly independent vectors), our task is to build
        :math:`t=r-(2\lceil \log_2 (D)\rceil -1)` linearly independent vectors :math:`\{w_k\}`
        from the space :math:`\operatorname{span}\{v_i\}` such that the
        resulting vector space :math:`\mathcal{W}=\operatorname{span}\{w_k\}` does not contain the
        :math:`\{v_i\}` or their pairwise differences, see Eq.(2).
        We can again separate two scenarios.

        **Case 2a:** :math:`t=1`

        For this case, there is a particularly simple method: we can brute-force a search of
        :math:`w_1` over :math:`\mathbb{Z}_2^r\setminus (\{v_i\}\cup \{v_i-v_j\})`. This is
        implemented in ``_find_single_w``. See "Computing ``U``" below for the remaining
        thing we need to do in this case.

        **Case 2b:** :math:`t>1`

        If :math:`t>1`, we iteratively construct the :math:`\{w_k\}`, which is implemented in
        ``_find_w``.
        We proceed in the following steps, thinking of ordered sets whenever we speak of sets.

        1. First, we select :math:`r` of the input vectors :math:`\mathcal{V}=\{v_i\}` that are
           linearly independent (and thus form a--likely not orthonormal--basis of
           :math:`\mathbb{Z}_2^r`). We relabel the vectors so that this selection of vectors has
           the indices :math:`\{1,\dots, r\}`, i.e. the basis is :math:`\mathcal{B}=\{v_1,\dots,v_r\}`.
           This is implemented in ``qp.math.binary_select_basis``, which returns the basis and
           the remaining columns separately. This step will only ever be executed once.
        2. If :math:`t=1` (which can happen despite :math:`t>1` initially, because we reduce
           :math:`t` by one in each iteration), go to step 3. Else go to step 4.
        3. Brute-force search a linear combination :math:`w_1` of the basis vectors
           :math:`\mathcal{B}` that is not contained in the set
           :math:`\mathcal{V}\cup(\mathcal{V}-\mathcal{V})\cup \{0\}`, where the set difference
           is meant pairwise between elements. Return :math:`\{w_1\}`.
           This is implemented in ``_step_3_in_find_w``.
        4. We split :math:`\mathcal{V}` into three sets: First, :math:`\mathcal{M}` contains all
           vectors that lie in the span :math:`\mathcal{K}` of all but the last basis vector,
           which we denote as :math:`v_l`. The second set is simply :math:`\{v_l\}`. Third,
           :math:`\mathcal{N}` contains all vectors that require both :math:`v_l` and a linear
           combination of the other basis vectors. We maintain the relative ordering within each
           set, so that the first vectors in :math:`\mathcal{M}` correspond to the basis vectors
           (except for :math:`v_l` which is not in :math:`\mathcal{M}` by definition).
        5. Map each vector in :math:`\mathcal{N}` to the space :math:`\mathcal{K}` by
           adding :math:`v_l`, and call the resulting set :math:`\mathcal{N}'`.
        6. Brute-force search a bitstring :math:`\ell` that is not contained in the set
           :math:`\mathcal{L}=\mathcal{M}\cup\mathcal{N}'\cup(\mathcal{M}+\mathcal{N})\cup\{0\}`,
           where addition of sets denotes pairwise addition of elements.
           :math:`\ell` is guaranteed to exist.
        7. Form a new set of vectors
           :math:`\mathcal{V}'=\mathcal{M}\cup(\mathcal{N}'+\ell)\cup\{\ell\}`, while preserving
           ordering. Split off the first vectors :math:`\mathcal{B}'` that correspond to the
           original basis vectors (except for :math:`v_l`) off this set. Set
           :math:`\mathcal{B}\gets\mathcal{B}'`, :math:`\mathcal{V}\gets\mathcal{V}'` and
           :math:`t\gets t'=t-1`, and go to step 2 to compute a set of :math:`t'` vectors
           :math:`\mathcal{W}'` that satisfy the desired properties.
        8. Append :math:`w_t=\ell+v_l` to :math:`\mathcal{W}'` to obtain :math:`\mathcal{W}`
           and return :math:`\mathcal{W}`.

        This procedure will produce the desired linearly independent vectors :math:`\{w_k\}`.

        **Computing** ``U``

        Computing the matrix :math:`U` such that the vectors :math:`\{w_k\}` are in its kernel is
        rather simple. This is because the problem is self-dual, i.e., we actually need to find
        vectors in the kernel of :math:`W^T`, and will construct :math:`U` from the kernel vectors
        as rows. The same is true for case 2b), where we only had to compute a single :math:`w_1`.
    """
    r, D = bits.shape
    m = _sos_encoding_size(r, D)
    if r == m:
        # Case 1: We can use the identity mapping, either because compression is unnecessary or
        # because it would require unreasonable classical processing by the brute force impl below.
        U = np.eye(r, dtype=int)
        return U, bits

    # Case 2 splits into two: case 2a): t=1 (simple) and case 2b): t>1 (more involved)
    if r == m + 1:
        # Particularly simple brute force solution for a single vector w
        W = _find_single_w(bits)
    else:
        # Step 1: Construct a basis for the input bits
        bits_basis, other_bits = math.binary_select_basis(bits)
        # Construct the kernel space W, in terms of linearly independent vectors
        W = _find_w(bits_basis, other_bits, t=r - m)

    # Construct the matrix U from the designed kernel W
    U = _find_U_from_W(W)

    # Compute the encoding bit strings b.
    b = (U @ bits) % 2
    return U, b


class SumOfSlatersPrep(Operator2):
    r"""Prepare an arbitrary quantum state with the sum-of-Slaters technique.

    This operation prepares an arbitrary state

    .. math:: |\psi\rangle = \sum_{\ell \in L } c_\ell |\ell\rangle,

    where :math:`L` denotes the set of ``indices`` and :math:`c_\ell` is the ``coefficient``
    corresponding to the index :math:`\ell\in L`.
    The state :math:`|\ell\rangle` is a computational basis state, interpreted via the
    binary representation of :math:`\ell`.

    This state preparation technique was introduced in Sec. III A of
    `Fomichev et al., PRX Quantum 5, 040339 <https://doi.org/10.1103/PRXQuantum.5.040339>`__
    and is tailored to sparse states.

    .. seealso::

        :func:`~.select_sos_rows` and :func:`~.compute_sos_encoding` for the required
        classical coprocessing, as well as :class:`~.PartialUnaryStatePreparation` for another
        sparse state preparation technique.

    Args:
        coefficients (np.ndarray): Coefficients of the sparse state to prepare. The ordering should
            match that in ``indices``.
        wires (~.WiresLike): Wires on which to prepare the state.
        enumeration_wires (~.WiresLike): Work wires used for the enumeration register. For
            :math:`d` entries in the state, :math:`\lceil \log_2 (d)\rceil` qubits are required.
        identification_wires (~.WiresLike): Work wires used for the identification register.
            The required number of qubits depends on the particular ``indices`` of the sparse state,
            but it is at most :math:`2d-1` for :math:`d` entries in the state.
        qrom_work_wires (~.WiresLike): Work wires used by the :class:`~.QROM` subroutine. For
            :math:`d` entries in the state, :math:`\lceil \log_2 (d)\rceil - 1` qubits are required.
        mcx_cache_wires (~.WiresLike): Work wires used for caching AND values when uncomputing
            the enumeration register with multicontrolled bit flips.
            The required number of qubits depends on the particular ``indices`` of the sparse state,
            but it is at most :math:`2d-2` for :math:`d` entries in the state.
        indices (tuple[int] | None): Indices of the sparse state to prepare. The ordering should match
            that in ``coefficients``. ``None`` indicates unknown indices for the purposes of resource estimation.

    The sizes for the numerous optional work wire registers can be computed with
    ``SumOfSlatersPrep.required_register_sizes(indices, wires)``.

    .. warning::

        Note that we require ``coefficients`` to be treated as numerical data in the form of an
        array, whereas the ``indices`` need to be hashable, and thus will be treated as static
        information. This is because ``indices`` significantly impacts the structure and size of
        the circuit that realizes the state preparation.

    **Example**

    Consider a sparse state specified by normalized coefficients and statevector
    indices pointing to the populated computational basis states:

    .. code-block:: python

        import pennylane2 as qp
        import numpy as np

        coefficients = np.array([1, -1j, 1j, 1, 1, -1j, 1, 1j]) / np.sqrt(8)
        indices = (0, 1, 2, 4, 8, 16, 32, 64)
        wires = list(range(7))

    This is all the information we require to create the state
    preparation: ``coefficients``, ``indices``, and ``wires``.
    The ``indices`` correspond to the computational basis states interpreted
    via their binary representation (e.g., :math:`|3\rangle = |11\rangle` for two qubits
    or :math:`|3\rangle = |011\rangle` for three qubits).

    .. code-block:: python

        gate_set = {"QROM", "TemporaryAND", "Adjoint(TemporaryAND)", "MultiplexerStatePreparation", "CNOT", "X"}

        first_free_wire = max(wires)+1

        @qp.transforms.resolve_dynamic_wires(min_int=first_free_wire)
        @qp.transforms._tape_decompose(gate_set=gate_set, num_work_wires=14)
        @qp.qnode(qp.device("lightning.qubit", wires=21))
        def circuit():
            qp.SumOfSlatersPrep(coefficients, wires, indices)
            return qp.state()

    We can check that we prepared the right state:

    >>> prepared_state = circuit()[::2**14] # Slice the state, as there are 14 work wires
    >>> where = np.where(prepared_state)
    >>> print(where)
    (array([ 0,  1,  2,  4,  8, 16, 32, 64]),)
    >>> # Adding 0.0 to the rounded result will prevent stochastic signed zeros
    >>> print(np.round(prepared_state[where], 4) + 0.0)
    [0.3536+0.j     0.    -0.3536j 0.    +0.3536j 0.3536+0.j
     0.3536+0.j     0.    -0.3536j 0.3536+0.j     0.    +0.3536j]

    That looks exactly right! Internally, the state preparation looks like this:

    >>> print(qp.draw(circuit, show_matrices=False, max_length=195)())
     0: ──────────────────────────────────╭QROM(M1)─╭●───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────── ···
     1: ──────────────────────────────────├QROM(M1)─│────────╭●──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────── ···
     2: ──────────────────────────────────├QROM(M1)─│──╭●────│──╭●───────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────── ···
     3: ──────────────────────────────────├QROM(M1)─│──│─────│──│─────╭●─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────── ···
     4: ──────────────────────────────────├QROM(M1)─│──│──╭●─│──│──╭●─│──╭●──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────── ···
     5: ──────────────────────────────────├QROM(M1)─│──│──│──│──│──│──│──│──╭●───────────────────────────────────────────────────────────────────────────────────────────────────────────────────── ···
     6: ──────────────────────────────────├QROM(M1)─│──│──│──│──│──│──│──│──│──╭●────────────────────────────────────────────────────────────────────────────────────────────────────────────────── ···
     7: ─╭MultiplexerStatePreparation(M0)─├◑────────│──│──│──│──│──│──│──│──│──│─────────────────────────────────────────────────────────────────────────────────────────────────────────────────── ···
     8: ─├MultiplexerStatePreparation(M0)─├◑────────│──│──│──│──│──│──│──│──│──│───────────────────────────────────────────────────╭X────────────────────────────────╭X──────────────────────────── ···
     9: ─╰MultiplexerStatePreparation(M0)─├◑────────│──│──│──│──│──│──│──│──│──│─────────────────╭X────────────────────────────────│─────────────────────────────────│──╭X───────────────────────── ···
    10: ──────────────────────────────────│─────────╰X─╰X─╰X─│──│──│──│──│──│──│───X─╭●──────────│───────────────●╮────╭●──────────│───────────────●╮──X─╭●──────────│──│───────────────●╮──X─╭●─── ···
    11: ──────────────────────────────────│──────────────────╰X─╰X─╰X─│──│──│──│───X─├●──────────│───────────────●┤────├●──────────│───────────────●┤──X─├●──────────│──│───────────────●┤──X─├●─── ···
    12: ──────────────────────────────────│───────────────────────────╰X─╰X─│──│───X─│──╭●───────│───────────●╮───│────│──╭●───────│───────────●╮───│──X─│──╭●───────│──│───────────●╮───│────│──╭● ···
    13: ──────────────────────────────────│─────────────────────────────────╰X─│───X─│──│──╭●────│───────●╮───│───│──X─│──│──╭●────│───────●╮───│───│──X─│──│──╭●────│──│───────●╮───│───│────│──│─ ···
    14: ──────────────────────────────────│────────────────────────────────────╰X────│──│──│──╭●─│───●╮───│───│───│──X─│──│──│──╭●─│───●╮───│───│───│────│──│──│──╭●─│──│───●╮───│───│───│────│──│─ ···
    15: ──────────────────────────────────├work──────────────────────────────────────│──│──│──│──│────│───│───│───│────│──│──│──│──│────│───│───│───│────│──│──│──│──│──│────│───│───│───│────│──│─ ···
    16: ──────────────────────────────────╰work──────────────────────────────────────│──│──│──│──│────│───│───│───│────│──│──│──│──│────│───│───│───│────│──│──│──│──│──│────│───│───│───│────│──│─ ···
    17: ─────────────────────────────────────────────────────────────────────────────╰⊕─├●─│──│──│────│───│──●┤──⊕╯────╰⊕─├●─│──│──│────│───│──●┤──⊕╯────╰⊕─├●─│──│──│──│────│───│──●┤──⊕╯────╰⊕─├● ···
    18: ────────────────────────────────────────────────────────────────────────────────╰⊕─├●─│──│────│──●┤──⊕╯───────────╰⊕─├●─│──│────│──●┤──⊕╯───────────╰⊕─├●─│──│──│────│──●┤──⊕╯───────────╰⊕ ···
    19: ───────────────────────────────────────────────────────────────────────────────────╰⊕─├●─│───●┤──⊕╯──────────────────╰⊕─├●─│───●┤──⊕╯──────────────────╰⊕─├●─│──│───●┤──⊕╯───────────────── ···
    20: ──────────────────────────────────────────────────────────────────────────────────────╰⊕─╰●──⊕╯─────────────────────────╰⊕─╰●──⊕╯─────────────────────────╰⊕─╰●─╰●──⊕╯───────────────────── ···
    <BLANKLINE>
     0: ··· ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╭●────────────────────────────┤ ╭State
     1: ··· ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────│────────╭●───────────────────┤ ├State
     2: ··· ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────│──╭●────│──╭●────────────────┤ ├State
     3: ··· ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────│──│─────│──│─────╭●──────────┤ ├State
     4: ··· ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────│──│──╭●─│──│──╭●─│──╭●───────┤ ├State
     5: ··· ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────│──│──│──│──│──│──│──│──╭●────┤ ├State
     6: ··· ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────│──│──│──│──│──│──│──│──│──╭●─┤ ├State
     7: ··· ───────╭X────────────────────────────────╭X───────────────────────────────────╭X───────────────────────────────────╭X───────────────────────│──│──│──│──│──│──│──│──│──│──┤ ├State
     8: ··· ───────│─────────────────────────────────│────────────────────────────────────│──╭X────────────────────────────────│──╭X────────────────────│──│──│──│──│──│──│──│──│──│──┤ ├State
     9: ··· ───────│─────────────────────────────────│──╭X────────────────────────────────│──│─────────────────────────────────│──│──╭X─────────────────│──│──│──│──│──│──│──│──│──│──┤ ├State
    10: ··· ───────│───────────────●╮──X─╭●──────────│──│───────────────●╮──X─╭●──────────│──│───────────────●╮──X─╭●──────────│──│──│───────────────●╮─╰X─╰X─╰X─│──│──│──│──│──│──│──┤ ├State
    11: ··· ───────│───────────────●┤──X─├●──────────│──│───────────────●┤────├●──────────│──│───────────────●┤──X─├●──────────│──│──│───────────────●┤──X───────╰X─╰X─╰X─│──│──│──│──┤ ├State
    12: ··· ───────│───────────●╮───│──X─│──╭●───────│──│───────────●╮───│────│──╭●───────│──│───────────●╮───│────│──╭●───────│──│──│───────────●╮───│──X────────────────╰X─╰X─│──│──┤ ├State
    13: ··· ─╭●────│───────●╮───│───│────│──│──╭●────│──│───────●╮───│───│────│──│──╭●────│──│───────●╮───│───│────│──│──╭●────│──│──│───────●╮───│───│──X──────────────────────╰X─│──┤ ├State
    14: ··· ─│──╭●─│───●╮───│───│───│────│──│──│──╭●─│──│───●╮───│───│───│────│──│──│──╭●─│──│───●╮───│───│───│────│──│──│──╭●─│──│──│───●╮───│───│───│──X─────────────────────────╰X─┤ ├State
    15: ··· ─│──│──│────│───│───│───│────│──│──│──│──│──│────│───│───│───│────│──│──│──│──│──│────│───│───│───│────│──│──│──│──│──│──│────│───│───│───│───────────────────────────────┤ ├State
    16: ··· ─│──│──│────│───│───│───│────│──│──│──│──│──│────│───│───│───│────│──│──│──│──│──│────│───│───│───│────│──│──│──│──│──│──│────│───│───│───│───────────────────────────────┤ ├State
    17: ··· ─│──│──│────│───│──●┤──⊕╯────╰⊕─├●─│──│──│──│────│───│──●┤──⊕╯────╰⊕─├●─│──│──│──│────│───│──●┤──⊕╯────╰⊕─├●─│──│──│──│──│────│───│──●┤──⊕╯───────────────────────────────┤ ├State
    18: ··· ─├●─│──│────│──●┤──⊕╯───────────╰⊕─├●─│──│──│────│──●┤──⊕╯───────────╰⊕─├●─│──│──│────│──●┤──⊕╯───────────╰⊕─├●─│──│──│──│────│──●┤──⊕╯───────────────────────────────────┤ ├State
    19: ··· ─╰⊕─├●─│───●┤──⊕╯──────────────────╰⊕─├●─│──│───●┤──⊕╯──────────────────╰⊕─├●─│──│───●┤──⊕╯──────────────────╰⊕─├●─│──│──│───●┤──⊕╯───────────────────────────────────────┤ ├State
    20: ··· ────╰⊕─╰●──⊕╯─────────────────────────╰⊕─╰●─╰●──⊕╯─────────────────────────╰⊕─╰●─╰●──⊕╯─────────────────────────╰⊕─╰●─╰●─╰●──⊕╯───────────────────────────────────────────┤ ╰State

    Here, the first seven wires (``0`` to ``6``) are the target wires of the state preparation,
    wires ``7, 8, 9`` form the enumeration register, the next five wires (``10`` to ``14``)
    are the encoding register, and the pair of wires ``15, 16`` as well as the wires ``17``
    to ``20`` are work wires for the ``QROM`` and the enumeration uncomputation, respectively.

    .. details::
        :title: Available decompositions

        .. decomposition-table:: qp.SumOfSlatersPrep
            :stacked:
            :symbols: :math:`D \geq 2` entries in ``indices``, :math:`d = \lceil \log_2 D \rceil`
                enumeration wires and :math:`m` encoding qubits (the number of rows of the
                encoding computed by :func:`~.compute_sos_encoding`)
            :example: ``indices=(0, 1, 2, 4)`` on three wires, :math:`D=4`, :math:`m=3`, :math:`u=0`

            .. decomposition-rule:: sparse_state_isometry
                :image: /_static/decomposition_thumbnails/sum_of_slaters_prep.svg
                :lightbox:
                :where: :math:`u` is the number of ones in the encoding matrix (:math:`u=0` for an
                    identity encoding), :math:`\mathrm{wt}(k)` the number of ones in the binary
                    representation of :math:`k`, and :math:`N_X` the number of bit flips between
                    consecutive identification bit strings (data dependent)

                :class:`~.MultiplexerStatePreparation` on :math:`d` wires | :math:`1` | 1
                :class:`~.QROM` | :math:`1` | 1
                :class:`~.CNOT` | :math:`2u + \sum_{k=1}^{D-1} \mathrm{wt}(k)` | 4
                :class:`~.TemporaryAND` | :math:`(D-1)(m-1)` | 6
                :class:`Adjoint(TemporaryAND) <.TemporaryAND>` | :math:`(D-1)(m-1)` | 6
                :class:`~.X` | :math:`N_X \leq D m` | 8

    .. details::
        :title: Usage details

        **Reduced circuit complexity for identity encodings**

        Depending on the ``indices`` passed to the state preparation, they may or may not
        be reducible to short enough sub-bitstrings such that no further encoding is required.
        In this case, the blocks of ``CNOT`` gates after the ``QROM`` and at the end,
        as seen in the example above, are not needed.
        For example, consider the following modification of the example:

        .. code-block:: python

            coefficients = np.array([0.25, 0.25j, -0.25, 0.5, 0.5, 0.25, -0.25j, 0.25, -0.25, 0.25])
            indices = (0, 1, 4, 13, 14, 17, 19, 22, 23, 25)
            wires = list(range(5))
            first_free_wire = max(wires)+1

            @qp.transforms.resolve_dynamic_wires(min_int=first_free_wire)
            @qp.transforms._tape_decompose(gate_set=gate_set, num_work_wires=11)
            @qp.qnode(qp.device("lightning.qubit", wires=16))
            def circuit():
                qp.SumOfSlatersPrep(coefficients, wires, indices)
                return qp.state()

        In this case, we only require eight work wires, because the encoding blocks can be skipped.

        >>> prepared_state = circuit()[::2**11] # Slice the state, as there are eleven work wires
        >>> where = np.where(np.abs(prepared_state)>1e-12)
        >>> print(where)
        (array([ 0,  1,  4, 13, 14, 17, 19, 22, 23, 25]),)
        >>> # Adding 0.0 to the rounded result will prevent stochastic signed zeros
        >>> print(np.round(prepared_state[where], 4) + 0.0)
        [ 0.25+0.j    0.  +0.25j -0.25+0.j    0.5 +0.j    0.5 +0.j    0.25+0.j
          0.  -0.25j  0.25+0.j   -0.25+0.j    0.25+0.j  ]

        The reduced circuit looks like this:

        >>> print(qp.draw(circuit, show_matrices=False, max_length=205)())
         0: ──────────────────────────────────╭QROM(M1)──X─╭●──────────────────────────●╮────╭●──────────────────────────●╮────╭●─────────────────────────────●╮────╭●──────────────────────────●╮──X─╭●───────── ···
         1: ──────────────────────────────────├QROM(M1)──X─├●──────────────────────────●┤────├●──────────────────────────●┤──X─├●─────────────────────────────●┤────├●──────────────────────────●┤──X─├●───────── ···
         2: ──────────────────────────────────├QROM(M1)──X─│──╭●───────────────────●╮───│──X─│──╭●───────────────────●╮───│────│──╭●──────────────────────●╮───│────│──╭●───────────────────●╮───│──X─│──╭●────── ···
         3: ──────────────────────────────────├QROM(M1)──X─│──│──╭●────────────●╮───│───│────│──│──╭●────────────●╮───│───│────│──│──╭●───────────────●╮───│───│──X─│──│──╭●────────────●╮───│───│──X─│──│──╭●─── ···
         4: ──────────────────────────────────├QROM(M1)────│──│──│──╭●─────●╮───│───│───│──X─│──│──│──╭●─────●╮───│───│───│──X─│──│──│──╭●────────●╮───│───│───│──X─│──│──│──╭●─────●╮───│───│───│──X─│──│──│──╭● ···
         5: ─╭MultiplexerStatePreparation(M0)─├◑───────────│──│──│──│───────│───│───│───│────│──│──│──│───────│───│───│───│────│──│──│──│──────────│───│───│───│────│──│──│──│───────│───│───│───│────│──│──│──│─ ···
         6: ─├MultiplexerStatePreparation(M0)─├◑───────────│──│──│──│───────│───│───│───│────│──│──│──│───────│───│───│───│────│──│──│──│──────────│───│───│───│────│──│──│──│──╭X───│───│───│───│────│──│──│──│─ ···
         7: ─├MultiplexerStatePreparation(M0)─├◑───────────│──│──│──│───────│───│───│───│────│──│──│──│──╭X───│───│───│───│────│──│──│──│──╭X──────│───│───│───│────│──│──│──│──│────│───│───│───│────│──│──│──│─ ···
         8: ─╰MultiplexerStatePreparation(M0)─├◑───────────│──│──│──│──╭X───│───│───│───│────│──│──│──│──│────│───│───│───│────│──│──│──│──│──╭X───│───│───│───│────│──│──│──│──│────│───│───│───│────│──│──│──│─ ···
         9: ──────────────────────────────────├work────────│──│──│──│──│────│───│───│───│────│──│──│──│──│────│───│───│───│────│──│──│──│──│──│────│───│───│───│────│──│──│──│──│────│───│───│───│────│──│──│──│─ ···
        10: ──────────────────────────────────├work────────│──│──│──│──│────│───│───│───│────│──│──│──│──│────│───│───│───│────│──│──│──│──│──│────│───│───│───│────│──│──│──│──│────│───│───│───│────│──│──│──│─ ···
        11: ──────────────────────────────────╰work────────│──│──│──│──│────│───│───│───│────│──│──│──│──│────│───│───│───│────│──│──│──│──│──│────│───│───│───│────│──│──│──│──│────│───│───│───│────│──│──│──│─ ···
        12: ───────────────────────────────────────────────╰⊕─├●─│──│──│────│───│──●┤──⊕╯────╰⊕─├●─│──│──│────│───│──●┤──⊕╯────╰⊕─├●─│──│──│──│────│───│──●┤──⊕╯────╰⊕─├●─│──│──│────│───│──●┤──⊕╯────╰⊕─├●─│──│─ ···
        13: ──────────────────────────────────────────────────╰⊕─├●─│──│────│──●┤──⊕╯───────────╰⊕─├●─│──│────│──●┤──⊕╯───────────╰⊕─├●─│──│──│────│──●┤──⊕╯───────────╰⊕─├●─│──│────│──●┤──⊕╯───────────╰⊕─├●─│─ ···
        14: ─────────────────────────────────────────────────────╰⊕─├●─│───●┤──⊕╯──────────────────╰⊕─├●─│───●┤──⊕╯──────────────────╰⊕─├●─│──│───●┤──⊕╯──────────────────╰⊕─├●─│───●┤──⊕╯──────────────────╰⊕─├● ···
        15: ────────────────────────────────────────────────────────╰⊕─╰●──⊕╯─────────────────────────╰⊕─╰●──⊕╯─────────────────────────╰⊕─╰●─╰●──⊕╯─────────────────────────╰⊕─╰●──⊕╯─────────────────────────╰⊕ ···
        <BLANKLINE>
         0: ··· ────────────────────●╮────╭●─────────────────────────────●╮────╭●────────────────────────────────●╮────╭●──────────────────────────●╮────╭●─────────────────────────────●╮────┤ ╭State
         1: ··· ────────────────────●┤────├●─────────────────────────────●┤────├●────────────────────────────────●┤────├●──────────────────────────●┤──X─├●─────────────────────────────●┤────┤ ├State
         2: ··· ────────────────●╮───│────│──╭●──────────────────────●╮───│──X─│──╭●─────────────────────────●╮───│────│──╭●───────────────────●╮───│──X─│──╭●──────────────────────●╮───│──X─┤ ├State
         3: ··· ────────────●╮───│───│──X─│──│──╭●───────────────●╮───│───│────│──│──╭●──────────────────●╮───│───│────│──│──╭●────────────●╮───│───│──X─│──│──╭●───────────────●╮───│───│──X─┤ ├State
         4: ··· ────────●╮───│───│───│────│──│──│──╭●────────●╮───│───│───│──X─│──│──│──╭●───────────●╮───│───│───│──X─│──│──│──╭●─────●╮───│───│───│────│──│──│──╭●────────●╮───│───│───│────┤ ├State
         5: ··· ─────────│───│───│───│────│──│──│──│──────────│───│───│───│────│──│──│──│─────────────│───│───│───│────│──│──│──│──╭X───│───│───│───│────│──│──│──│──╭X──────│───│───│───│────┤ ├State
         6: ··· ─╭X──────│───│───│───│────│──│──│──│──╭X──────│───│───│───│────│──│──│──│──╭X─────────│───│───│───│────│──│──│──│──│────│───│───│───│────│──│──│──│──│───────│───│───│───│────┤ ├State
         7: ··· ─│───────│───│───│───│────│──│──│──│──│──╭X───│───│───│───│────│──│──│──│──│──╭X──────│───│───│───│────│──│──│──│──│────│───│───│───│────│──│──│──│──│───────│───│───│───│────┤ ├State
         8: ··· ─│──╭X───│───│───│───│────│──│──│──│──│──│────│───│───│───│────│──│──│──│──│──│──╭X───│───│───│───│────│──│──│──│──│────│───│───│───│────│──│──│──│──│──╭X───│───│───│───│────┤ ├State
         9: ··· ─│──│────│───│───│───│────│──│──│──│──│──│────│───│───│───│────│──│──│──│──│──│──│────│───│───│───│────│──│──│──│──│────│───│───│───│────│──│──│──│──│──│────│───│───│───│────┤ ├State
        10: ··· ─│──│────│───│───│───│────│──│──│──│──│──│────│───│───│───│────│──│──│──│──│──│──│────│───│───│───│────│──│──│──│──│────│───│───│───│────│──│──│──│──│──│────│───│───│───│────┤ ├State
        11: ··· ─│──│────│───│───│───│────│──│──│──│──│──│────│───│───│───│────│──│──│──│──│──│──│────│───│───│───│────│──│──│──│──│────│───│───│───│────│──│──│──│──│──│────│───│───│───│────┤ ├State
        12: ··· ─│──│────│───│──●┤──⊕╯────╰⊕─├●─│──│──│──│────│───│──●┤──⊕╯────╰⊕─├●─│──│──│──│──│────│───│──●┤──⊕╯────╰⊕─├●─│──│──│────│───│──●┤──⊕╯────╰⊕─├●─│──│──│──│────│───│──●┤──⊕╯────┤ ├State
        13: ··· ─│──│────│──●┤──⊕╯───────────╰⊕─├●─│──│──│────│──●┤──⊕╯───────────╰⊕─├●─│──│──│──│────│──●┤──⊕╯───────────╰⊕─├●─│──│────│──●┤──⊕╯───────────╰⊕─├●─│──│──│────│──●┤──⊕╯────────┤ ├State
        14: ··· ─│──│───●┤──⊕╯──────────────────╰⊕─├●─│──│───●┤──⊕╯──────────────────╰⊕─├●─│──│──│───●┤──⊕╯──────────────────╰⊕─├●─│───●┤──⊕╯──────────────────╰⊕─├●─│──│───●┤──⊕╯────────────┤ ├State
        15: ··· ─╰●─╰●──⊕╯─────────────────────────╰⊕─╰●─╰●──⊕╯─────────────────────────╰⊕─╰●─╰●─╰●──⊕╯─────────────────────────╰⊕─╰●──⊕╯─────────────────────────╰⊕─╰●─╰●──⊕╯────────────────┤ ╰State

        As we can see, the ladders of elbow, or :class:`~.TemporaryAND` gates are now
        controlled on the target register directly, rather than the encoding register, which
        we thus can skip for the identity encoding.

        **Dynamic work wires**

        Note that in the example above, wires with labels ``5`` to ``15`` were dynamically
        allocated. These registers can optionally be provided explicitly. If they are not, they will be dynamically allocated.
        We can see an initial dense state preparation via :class:`~.StatePrep` on fewer qubits (depicted as
        ``|Ψ⟩`` on the first four dynamic wires in the above diagram), a :class:`~.QROM` and
        a sequence of elbow ladders that set a caching qubit (qubit index ``15``), which
        then controls :class:`~.CNOT` gates that perform the actual uncomputation.

        Note that we guessed the required number of work wires (``num_work_wires``) in
        :func:`~.pennylane2.decompose` and employed :func:`~.transforms.resolve_dynamic_wires` to assign
        integer wire labels to those dynamically allocated wires. If we want to know
        the required wire register sizes ahead of time, they can be computed with
        ``SumOfSlatersPrep.required_register_sizes``:

        >>> sizes = qp.SumOfSlatersPrep.required_register_sizes(indices, len(wires))
        >>> print(sizes)
        {'wires': 5,
         'enumeration_wires': 4,
         'identification_wires': 0,
         'qrom_work_wires': 3,
         'mcx_cache_wires': 4}

        Note that work wires of subroutines like ``QROM`` or the elbow ladders that realize a
        :class:`~.MultiControlledX` gate are accounted for explicitly.
        Even thought the decomposition of ``SumOfSlatersPrep`` allocates the needed work wires
        automatically, you may want to allocate them explicitly. Generically, this can be done
        with :func:`~.registers`:

        >>> print(qp.registers(sizes))
        {'wires': Wires([0, 1, 2, 3, 4]),
         'enumeration_wires': Wires([5, 6, 7, 8]),
         'identification_wires': Wires([]),
         'qrom_work_wires': Wires([9, 10, 11]),
         'mcx_cache_wires': Wires([12, 13, 14, 15])}

    """

    dynamic_argnames = ("coefficients",)
    wire_argnames = (
        "wires",
        "enumeration_wires",
        "identification_wires",
        "qrom_work_wires",
        "mcx_cache_wires",
    )
    compilable_argnames = ("indices",)
    # NOTE: 'coefficients' is deliberately left out of the 'arg_specs' as real-valued
    # coefficients lead to a cheaper MultiplexerStatePreparation than complex-valued ones.
    arg_specs = {"wires": Wire[-1]}

    def __init__(  # pylint: disable=too-many-arguments
        self,
        coefficients: TensorLike,
        wires: WiresLike,
        indices: tuple | None,
        enumeration_wires: WiresLike = (),
        identification_wires: WiresLike = (),
        qrom_work_wires: WiresLike = (),
        mcx_cache_wires: WiresLike = (),
    ):
        n = 1 if isinstance(wires, int) else len(wires)
        num_entries = coefficients.shape[0]

        if num_entries != 1 and indices is not None:
            num_bits = len(_select_sos_row_ids(indices, n))
            sizes = self._required_register_sizes_from_nums(num_entries, num_bits, n)

            if len(enumeration_wires) > 0 and len(enumeration_wires) != sizes["enumeration_wires"]:
                raise ValueError(
                    f"Number of enumeration wires {len(enumeration_wires)} does not match the required number of enumeration wires {sizes['enumeration_wires']}"
                )
            if (
                len(identification_wires) > 0
                and len(identification_wires) != sizes["identification_wires"]
            ):
                raise ValueError(
                    f"Number of identification wires {len(identification_wires)} does not match the required number of identification wires {sizes['identification_wires']}"
                )
            if len(qrom_work_wires) > 0 and len(qrom_work_wires) != sizes["qrom_work_wires"]:
                raise ValueError(
                    f"Number of qrom work wires {len(qrom_work_wires)} does not match the required number of qrom work wires {sizes['qrom_work_wires']}"
                )
            if len(mcx_cache_wires) > 0 and len(mcx_cache_wires) != sizes["mcx_cache_wires"]:
                raise ValueError(
                    f"Number of mcx cache wires {len(mcx_cache_wires)} does not match the required number of mcx cache wires {sizes['mcx_cache_wires']}"
                )

        super().__init__(
            coefficients,
            wires,
            indices,
            enumeration_wires,
            identification_wires,
            qrom_work_wires,
            mcx_cache_wires,
        )

    @staticmethod
    def required_register_sizes(indices: tuple[int] | AbstractArray, num_wires: int) -> dict:
        """Compute the register sizes required for ``SumOfSlatersPrep``, for given
        computational basis states, ``indices``, and number of target wires, ``num_wires``.

        Args:
            indices (tuple[int] or AbstractArray): Indices of computational basis states of the
                sparse state to be prepared with ``SumOfSlatersPrep``.
            num_wires (int): Number of target wires on which ``SumOfSlatersPrep``
                will prepare the state.

        Returns:
            dict[str, int]: Required register size per register name. Includes the target wires
            of length ``num_wires`` with the label ``"wires"``, matching the call signature
            of ``SumOfSlatersPrep``.

        This function supports an abstract input for ``indices``, in which case an upper bound
        for the register sizes, across all possible sets of basis states of the given length, is
        returned:

        >>> indices = qp.typing.Int[45]
        >>> qp.SumOfSlatersPrep.required_register_sizes(indices, 18)
        {'wires': 18,
         'enumeration_wires': 6,
         'identification_wires': 11,
         'qrom_work_wires': 5,
         'mcx_cache_wires': 10}

        """
        if isinstance(indices, AbstractArray):
            return SumOfSlatersPrep._required_register_sizes_abstract(len(indices), num_wires)

        num_bits = len(_select_sos_row_ids(indices, num_wires))
        return SumOfSlatersPrep._required_register_sizes_from_nums(
            len(indices), num_bits, num_wires
        )

    @staticmethod
    def _required_register_sizes_from_nums(num_entries: int, num_bits: int, num_wires: int):
        """Compute the register sizes required for ``SumOfSlatersPrep``, for given
        number of bits strings, number of bits per bit string, and number of wires. It is
        the core method for ``required_register_sizes``, separated out for convenient internal
        reuse.

        Args:
            num_entries (int): Number of bit strings prepared by ``SumOfSlatersPrep``.
            num_bits (int): Number of bits per bit string used in ``SumOfSlatersPrep`` to
                represent the individual basis states in the sparse state. That is, number of
                bits after using ``select_sos_rows``.
            num_wires (int): Number of qubits on which ``SumOfSlatersPrep`` prepares the state.

        Returns:
            dict[str, int]: Required register size per register name. Includes the target wires
            of length ``num_wires`` with the label ``"wires"``, matching the call signature
            of ``SumOfSlatersPrep``.

        """

        if num_entries == 1:
            # Simple computational basis state preparation, does not require auxiliary qubits
            return {
                "wires": num_wires,
                "enumeration_wires": 0,
                "identification_wires": 0,
                "qrom_work_wires": 0,
                "mcx_cache_wires": 0,
            }

        d = math.ceil_log2(num_entries)
        m = _sos_encoding_size(num_bits, num_entries)
        if num_bits <= m:
            # Identity encoding. We do not need the identification register but can use the
            # (subselection of) system wires directly
            num_identification = 0
        else:
            # Non-identity encoding, we need 2d-1 auxiliary qubits for the identification register
            num_identification = m

        return {
            "wires": num_wires,
            "enumeration_wires": d,
            "identification_wires": num_identification,
            "qrom_work_wires": d - 1,
            "mcx_cache_wires": m - 1,
        }

    @staticmethod
    def _required_register_sizes_abstract(num_entries: int, num_wires: int) -> dict:
        """Compute the upper bound of the required register sizes, if only the number of
        basis states, but not the concrete states to be prepared, is known."""
        if num_entries == 1:
            return {
                "wires": num_wires,
                "enumeration_wires": 0,
                "identification_wires": 0,
                "qrom_work_wires": 0,
                "mcx_cache_wires": 0,
            }

        d = math.ceil_log2(num_entries)
        compressed_size = 2 * d - 1
        # The reduced encoding width r is unknown, but is at most the smaller of the number of
        # target wires and entries. Evaluate both register bounds across that full range.
        max_num_bits = min(num_wires, num_entries)
        max_encoding_size = _sos_encoding_size(max_num_bits, num_entries)
        min_compressible_size = compressed_size + 1
        compression_possible = (
            max_num_bits >= min_compressible_size
            and _sos_encoding_size(min_compressible_size, num_entries) == compressed_size
        )
        return {
            "wires": num_wires,
            "enumeration_wires": d,
            "identification_wires": compressed_size if compression_possible else 0,
            "qrom_work_wires": d - 1,
            "mcx_cache_wires": max_encoding_size - 1,
        }


def _sos_state_prep_standard_resources(coefficients, wires, indices, **_):
    """Compute the resources for _sos_state_prep_standard. It is an upper bound due to
    conditionally applied CNOT and X gates."""

    n = 1 if isinstance(wires, int) else len(wires)
    num_entries = len(indices)
    num_bits = len(_select_sos_row_ids(indices, n))
    num_wires = n

    if num_entries == 1:
        return {qp.BasisState(Bool[num_wires], Wire[num_wires]): 1}
    d = math.ceil_log2(num_entries)
    m = _sos_encoding_size(num_bits, num_entries)

    identity_encoding = num_bits == m

    resources = defaultdict(int)

    # Step 1 in paper (p.7)
    state_type, _ = math.get_abstract_and_cast_dtype(coefficients)
    resources[qp.MultiplexerStatePreparation(state_type[2**d], wires=Wire[d])] += 1

    # Step 2 in paper (p.7)
    resources[
        qp.QROM(
            bitstrings=Bool[num_entries, num_wires],
            control_wires=Wire[d],
            target_wires=Wire[num_wires],
            work_wires=Wire[d - 1],
        )
    ] += 1

    if not identity_encoding:
        ## Step 3 & 4 in paper (p.7). This is an upper bound
        resources[qp.CNOT] += m * num_wires  # size {u_k} * bits in u_k

    ## Step 5 in paper (p.7)
    resources[qp.TemporaryAND] += (num_entries - 1) * (m - 1)
    resources[_adjoint_abstract(qp.TemporaryAND)] += (num_entries - 1) * (m - 1)

    # Calculate the bit counts of all integers that need to be uncomputed and sum them up.
    number_of_bits_to_unset = int(np.sum(np.bitwise_count(np.arange(1, num_entries))))
    resources[qp.CNOT] += number_of_bits_to_unset

    # We have to flip at most m control bits between any pair of the `num_entries-1` uncomputing
    # MCX groups (skipping 0 because nothing needs to be done) as well as before the first
    # and after the last group. This amounts to `num_entries` layers of bit flips
    resources[qp.X] += num_entries * m

    if not identity_encoding:
        ## Step 6 in paper (p.7). This is an upper bound
        resources[qp.CNOT] += m * num_wires  # size {u_k} * bits in u_k

    return resources


def _sos_state_prep_standard_work_wires(  # pylint: disable=too-many-arguments,unused-argument
    coefficients,
    wires,
    indices,
    enumeration_wires=(),
    identification_wires=(),
    qrom_work_wires=(),
    mcx_cache_wires=(),
    **_,
):
    """See SumOfSlatersPrep.required_register_sizes for details."""
    if indices is None:
        # invalid rule, just return so we dont get an error
        return {}
    n = 1 if isinstance(wires, int) else len(wires)
    num_entries = len(indices)
    num_bits = len(_select_sos_row_ids(indices, n))
    num_wires = n

    num_enum, num_id, num_qrom, num_mcx = (
        len(enumeration_wires),
        len(identification_wires),
        len(qrom_work_wires),
        len(mcx_cache_wires),
    )

    # pylint: disable-next=protected-access
    sizes = SumOfSlatersPrep._required_register_sizes_from_nums(num_entries, num_bits, num_wires)
    return {"zeroed": sum(sizes.values()) - num_wires - num_enum - num_id - num_qrom - num_mcx}


def _are_integers(indices):
    """Check whether all entries of the tuple ``indices`` are integers, excluding booleans."""
    kind = np.asarray(indices).dtype.kind
    if kind == "O":
        # Python integers that exceed int64, for more than 63 wires, or mixed types
        return all(isinstance(index, Integral) and not isinstance(index, bool) for index in indices)
    return kind in "iu"


def _select_sos_row_ids(indices, num_wires):
    """Compute the row indices that ``select_sos_rows`` selects from the bitstrings of the
    computational basis states ``indices`` on ``num_wires`` wires.

    Non-tuple ``indices``, such as lists or concrete NumPy or JAX arrays, are converted to a
    tuple of Python integers. Non-integer ``indices`` raise a ``TypeError``. A single basis state
    always requires a single bit, i.e., the row ``0``, and is not cached. The results for
    multiple ``indices`` are cached, see ``_select_sos_row_ids_cached``."""
    if not isinstance(indices, tuple):
        indices = tuple(np.asarray(indices).tolist())
    # Integers and floats with equal values have the same hash, so floats need to be rejected
    # before accessing the cache.
    if len(indices) > 0 and not _are_integers(indices):
        raise TypeError("State indices must be integers.")
    if len(indices) == 1:
        # Bypass the cache to not evict the results for other operators.
        return (0,)
    return _select_sos_row_ids_cached(indices, num_wires)


@lru_cache(maxsize=16)
def _select_sos_row_ids_cached(indices, num_wires):
    """Cached core of ``_select_sos_row_ids``.

    The results are cached because the row selection is required by the operator validation,
    the resource and work wire functions, and the decomposition rule, which are evaluated
    repeatedly during compilation. Only the row indices are cached, as a tuple of a few integers,
    and not the reduced bit array, so that the results for up to 16 different ``indices`` can be
    kept at a small memory cost."""
    v_bits = math.int_to_binary(np.array(indices), num_wires).T
    selector_ids, _ = select_sos_rows(v_bits)
    return tuple(int(idx) for idx in selector_ids)


def _preprocess(v_bits, wires, selector_ids=None):
    """Preprocess the bits for SumOfSlatersPrep and compute some characterizing integers.
    If the row indices selected by ``select_sos_rows`` are known already, they can be passed
    as ``selector_ids`` to skip the row selection."""
    num_entries = v_bits.shape[1]
    # if selector_ids has length r, vtilde_bits has shape (r, num_entries)
    if selector_ids is None:
        selector_ids, vtilde_bits = select_sos_rows(v_bits)
    else:
        vtilde_bits = v_bits[list(selector_ids)]
    selected_wires = [wires[idx] for idx in selector_ids]
    # u_bits has shape (m, r), b_bits has shape (m, num_entries)
    u_bits, b_bits = compute_sos_encoding(vtilde_bits)

    r = len(vtilde_bits)
    d = math.ceil_log2(num_entries)
    m = u_bits.shape[0]
    assert u_bits.shape == (m, r), f"{u_bits.shape=}, {(m, r)=}"
    assert b_bits.shape == (m, num_entries)

    return selected_wires, SoSData(u_bits, b_bits, d, r, m)


def _pad_and_cast_coeffs(coefficients, enumeration_wires):
    """Pad coefficients into a vector of sizes ``2**len(enumeration_wires)``, because
    ``MultiplexerStatePreparation`` expects a full-dimensional input vector.
    Also casts to the dtype consistent with the input dtype of coefficients and the reported
    dtype in the resource function."""
    missing_dim = 2 ** len(enumeration_wires) - len(coefficients)
    _, cast_dtype = math.get_abstract_and_cast_dtype(coefficients)
    zeros = qp.math.cast_like(qp.math.zeros(missing_dim), coefficients)
    interface = qp.math.get_interface(coefficients)
    coefficients = qp.math.concatenate([coefficients, zeros], like=interface)
    return qp.math.cast(coefficients, cast_dtype)


def _sos_state_prep_with_wires(  # pylint: disable=too-many-arguments
    data: tuple[np.ndarray, np.ndarray, SoSData],
    *,
    wires,
    enumeration_wires,
    identification_wires,
    qrom_work_wires,
    mcx_cache_wires,
    selected_wires,
):
    # pylint: disable=no-value-for-parameter
    coefficients, v_bits, data = data
    identity_encoding = data.r == data.m
    b_bits = data.b_bits
    num_entries = v_bits.shape[1]

    # Step 1: Dense state preparation in enumeration register
    padded_coefficients = _pad_and_cast_coeffs(coefficients, enumeration_wires)
    qp.MultiplexerStatePreparation(padded_coefficients, wires=enumeration_wires)

    # Step 2 in paper (p.7): QROM to load v_bits into system register
    qp.QROM(
        v_bits.T,
        control_wires=enumeration_wires,
        target_wires=wires,
        work_wires=qrom_work_wires,
    )

    # Step 5) in paper (p.7): Use identification register to uncompute the enumeration register
    mcx_ctrl_wires = selected_wires if identity_encoding else identification_wires

    # Create wires for elbow ladder
    elbow_wires = [mcx_ctrl_wires[0]] + [
        _wires[k] for k in range(data.m - 1) for _wires in [mcx_ctrl_wires[1:], mcx_cache_wires]
    ]
    elbow_triples = [elbow_wires[2 * k : 2 * k + 3] for k in range(data.m - 1)]
    cnot_control_wire = elbow_wires[-1]

    if qp.compiler.active() or qp.capture.enabled():
        enumeration_wires = qp.math.array(enumeration_wires, like="jax")
        b_bits = qp.math.array(b_bits, like="jax")
        mcx_ctrl_wires = qp.math.array(mcx_ctrl_wires, like="jax")
        elbow_triples = qp.math.array(elbow_triples, like="jax")

    if not identity_encoding:
        u_bits = data.u_bits
        if qp.compiler.active() or qp.capture.enabled():
            u_bits = qp.math.array(u_bits, like="jax")
            selected_wires = qp.math.array(selected_wires, like="jax")
            identification_wires = qp.math.array(identification_wires, like="jax")

        # Step 3-4) in paper (p.7): Encode the b_bits from Lemma 1 in the identification
        # register. Note that we skip this step if identity_encoding=True, because the encoding
        # is trivial in this case. This is an additional optimization compared to the paper.
        # Across all iterations, one CNOT is applied per set bit in u_bits.
        encoding_cnot = qp.hint(qp.CNOT, {"branch-prob": np.mean(data.u_bits)})

        @for_loop(data.m)
        def encoding(i):
            u = u_bits[i]

            @for_loop(data.r)
            def inner_loop(j):
                qp.cond(u[j], encoding_cnot)([selected_wires[j], identification_wires[i]])

            inner_loop()

        encoding()

    @for_loop(data.m - 1)
    def left_elbow_ladder(i):
        qp.TemporaryAND(elbow_triples[i])

    # Across all k > 0, one CNOT is applied per set bit in k.
    enumeration_cnot = qp.hint(
        qp.CNOT,
        {"branch-prob": np.mean(qp.math.int_to_binary(np.arange(1, num_entries), data.d))},
    )

    @for_loop(data.d)
    def cnot_loop(j, k):
        bit_is_set = (k >> (data.d - 1 - j)) & 1
        qp.cond(bit_is_set, enumeration_cnot)([cnot_control_wire, enumeration_wires[j]])
        return k

    @for_loop(data.m - 2, -1, -1)
    def right_elbow_ladder(i):
        qp.adjoint(qp.TemporaryAND(elbow_triples[i]))

    # Across all k > 0, the flipped bits are data.b_bits[:, k] ^ prev_bits, where prev_bits
    # is data.b_bits[:, k - 1], or all ones for k = 1.
    prev_bits = np.concatenate([np.ones((data.m, 1), dtype=int), data.b_bits[:, 1:-1]], axis=1)
    flip_x = qp.hint(qp.X, {"branch-prob": np.mean(data.b_bits[:, 1:] ^ prev_bits)})

    @for_loop(data.m)
    def flip(i, bits_to_flip):
        qp.cond(bits_to_flip[i], flip_x)(mcx_ctrl_wires[i])
        return bits_to_flip

    # Start the for loop at 1 because we don't need to do anything for 0 anyway
    @for_loop(1, num_entries)
    def uncompute_enumeration(k, prev_bits):
        bits = b_bits[:, k]
        flip(bits ^ prev_bits)
        if data.m > 1:
            left_elbow_ladder()
        cnot_loop(k)
        if data.m > 1:
            right_elbow_ladder()
        return bits

    last_bits = uncompute_enumeration(np.ones(data.m, dtype=int))

    last_flip_x = qp.hint(qp.X, {"branch-prob": np.mean(1 - data.b_bits[:, -1])})

    @for_loop(data.m)
    def last_flip(i):
        qp.cond(1 - last_bits[i], last_flip_x)(mcx_ctrl_wires[i])

    last_flip()

    # Step 6) in paper (p.7): Uncompute the b_i in the identification register (self-adjoint)
    if not identity_encoding:
        encoding()


@register_condition(
    lambda coefficients, wires, indices, *_, **__: indices is not None
)  # indices must be known
@register_resources(
    _sos_state_prep_standard_resources,
    exact=False,
    work_wires=_sos_state_prep_standard_work_wires,
    name="sparse_state_isometry",
)
def _sos_state_prep_standard(  # pylint: disable=too-many-arguments
    coefficients,
    wires,
    indices,
    enumeration_wires=(),
    identification_wires=(),
    qrom_work_wires=(),
    mcx_cache_wires=(),
):
    """Compute the decomposition of the sum-of-Slaters state preparation technique."""
    n = 1 if isinstance(wires, int) else len(wires)
    num_enum, num_id, num_qrom, num_mcx = (
        len(enumeration_wires),
        len(identification_wires),
        len(qrom_work_wires),
        len(mcx_cache_wires),
    )
    num_entries = len(indices)
    v_bits = math.int_to_binary(np.array(indices), n).T  # Shape (n, num_entries)
    if num_entries == 1:
        # This is only correct up to a global phase that might be contained in coefficients
        qp.BasisState(v_bits[:, 0], wires=wires)
        return
    assert v_bits.shape == (n, num_entries)

    selected_wires, data = _preprocess(v_bits, wires, _select_sos_row_ids(indices, n))
    # pylint: disable-next=protected-access
    sizes = SumOfSlatersPrep._required_register_sizes_from_nums(num_entries, data.r, n)
    all_allocate_wires = sum(sizes.values()) - n - num_enum - num_id - num_qrom - num_mcx

    with allocate(all_allocate_wires, state="zero", restored=True) as allocated:
        start = 0
        # There is no implementation of QROM with allocate yet, so we allocate its work wires here.
        # ``allocate(0)`` records nothing when every register was already provided.
        all_wires = {}

        def _allocate_conditionally(wires_arg, name, start):
            if sizes[name] == 0:
                all_wires[name] = []
            if len(wires_arg) > 0:
                all_wires[name] = wires_arg
            else:
                all_wires[name] = allocated[start : (start := start + sizes[name])]
            return start

        start = _allocate_conditionally(enumeration_wires, "enumeration_wires", start)
        start = _allocate_conditionally(identification_wires, "identification_wires", start)
        start = _allocate_conditionally(qrom_work_wires, "qrom_work_wires", start)
        start = _allocate_conditionally(mcx_cache_wires, "mcx_cache_wires", start)

        all_wires["wires"] = wires
        all_wires["selected_wires"] = selected_wires
        data = (coefficients, v_bits, data)
        _sos_state_prep_with_wires(data, **all_wires)


add_decomps(SumOfSlatersPrep, _sos_state_prep_standard)
