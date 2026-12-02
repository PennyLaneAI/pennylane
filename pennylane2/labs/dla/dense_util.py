# Copyright 2024 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Utility tools for dense Lie algebra representations"""

from collections.abc import Iterable
from functools import reduce
from itertools import combinations

import numpy as np
from scipy.linalg import sqrtm

import pennylane2 as qp
from pennylane2.core.operator import LegacyOperator
from pennylane2.ops.qubit.matrix_ops import _walsh_hadamard_transform
from pennylane2.pauli import PauliSentence, PauliVSpace, PauliWord, trace_inner_product
from pennylane2.typing import TensorLike


def _make_phase_mat(n: int) -> np.ndarray:
    r"""Create an array with shape ``(2**n, 2**n)`` containing powers of :math:`i`.
    For the entry at position ``(i, k)``, the entry is ``1j**p(i,k)`` with the
    power being the Hamming weight of the product of the binary bitstrings of
    ``i`` and ``k``.
    """
    _slice = (slice(None), None, None)
    # Compute the bitwise and of the row and column index for all matrix entries
    ids_bit_and = np.bitwise_and(np.arange(2**n)[:, None], np.arange(2**n)[None])
    # Compute the Hamming weight of the bitwise and. Can be replaced by bitwise_count with np>=2.0
    hamming_weight = np.sum(
        np.bitwise_and(ids_bit_and[None] >> np.arange(n + 1)[_slice], 1), axis=0
    )
    return 1j**hamming_weight


def _make_permutation_indices(dim: int) -> list[np.ndarray]:
    r"""Make a list of ``dim`` arrays of length ``dim`` containing the indices
    ``0`` through ``dim-1`` in a specific permutation order to match the Walsh-Hadamard
    transform to the Pauli decomposition task."""
    indices = [qp.math.arange(dim)]
    for idx in range(dim - 1):
        indices.append(qp.math.bitwise_xor(indices[-1], (idx + 1) ^ (idx)))
    return indices


def _make_extraction_indices(n: int) -> tuple[tuple]:
    r"""Create a tuple of two tuples of indices to extract Pauli basis coefficients.
    The first tuple of indices as bit strings encodes the presence of a Pauli Z or Pauli Y
    on the ``k``\ th wire in the ``k``\ th bit. The second tuple encodes the presence of
    Pauli X or Pauli Y. That is, for a given position, the four different Pauli operators
    are encoded as ``(0, 0) = "I"``, ``(0, 1) = "X"``, ``(1, 0) = "Z"`` and ``(1, 1) = "Y"``.
    """
    if n == 1:
        return ((0, 0, 1, 1), (0, 1, 1, 0))

    ids0, ids1 = np.array(_make_extraction_indices(n - 1))
    return (
        tuple(np.concatenate([ids0, ids0, ids0 + 2 ** (n - 1), ids0 + 2 ** (n - 1)])),
        tuple(np.concatenate([ids1, ids1 + 2 ** (n - 1), ids1 + 2 ** (n - 1), ids1])),
    )


def pauli_coefficients(H: TensorLike) -> np.ndarray:
    r"""Computes the coefficients of one or multiple Hermitian matrices in the Pauli basis.

    The coefficients are ordered lexicographically in the Pauli group, ``["III", "IIX", "IIY", "IIZ", "IXI", ...]``.

    Args:
        H (tensor_like[complex]): a Hermitian matrix of dimension ``(2**n, 2**n)`` or a collection
            of Hermitian matrices of dimension ``(batch, 2**n, 2**n)``.

    Returns:
        np.ndarray: The coefficients of ``H`` in the Pauli basis with shape ``(4**n,)`` for a single
        matrix input and ``(batch, 4**n)`` for a collection of matrices. The output is real-valued.

    See :func:`~.pennylane2.pauli.pauli_decompose` for theoretical background information.

    **Examples**

    Consider the Hamiltonian :math:`H=\frac{1}{4} X_0 + \frac{2}{5} Z_0 X_1` with matrix

    >>> H = 1 / 4 * qp.X(0) + 2 / 5 * qp.Z(0) @ qp.X(1)
    >>> mat = H.matrix()
    >>> mat
    array([[ 0.  +0.j,  0.4 +0.j,  0.25+0.j,  0.  +0.j],
           [ 0.4 +0.j,  0.  +0.j,  0.  +0.j,  0.25+0.j],
           [ 0.25+0.j,  0.  +0.j,  0.  +0.j, -0.4 +0.j],
           [ 0.  +0.j,  0.25+0.j, -0.4 +0.j,  0.  +0.j]])

    Then we can obtain the coefficients of :math:`H` in the Pauli basis via

    >>> from pennylane2.labs.dla import pauli_coefficients
    >>> pauli_coefficients(mat)
    array([ 0.  ,  0.  ,  0.  ,  0.  ,  0.25,  0.  ,  0.  ,  0.  ,  0.  ,
            0.  , -0.  ,  0.  ,  0.  ,  0.4 ,  0.  ,  0.  ])

    The function can be used on a batch of matrices:

    >>> ops = [1 / 4 * qp.X(0), 1 / 2 * qp.Z(0), 3 / 5 * qp.Y(0)]
    >>> batch = np.stack([op.matrix() for op in ops])
    >>> pauli_coefficients(batch)
    array([[0.  , 0.25, 0.  , 0.  ],
           [0.  , 0.  , 0.  , 0.5 ],
           [0.  , 0.  , 0.6 , 0.  ]])

    """
    # Preparations
    shape = H.shape
    batch = shape[0] if H.ndim == 3 else None
    dim = shape[-1]
    n = int(np.round(np.log2(dim)))
    assert dim == 2**n

    # Permutation
    indices = _make_permutation_indices(dim)
    # Apply the permutation by slicing and stacking again
    sliced_H = [
        qp.math.take(H[..., idx, :], _indices, axis=-1) for idx, _indices in enumerate(indices)
    ]
    sliced_H = qp.math.cast(qp.math.stack(sliced_H), complex)
    # Move leading axis (different permutation slices) to last position and combine broadcasting axis
    # and slicing axis into one leading axis (because `_walsh_hadamard_transform` only takes one batch axis)
    term_mat = qp.math.reshape(qp.math.moveaxis(sliced_H, 0, -1), (-1, dim))
    # Apply Walsh-Hadamard transform
    hadamard_transform_mat = _walsh_hadamard_transform(term_mat)
    # Reshape again to separate actual broadcasting axis and previous slicing axis
    hadamard_transform_mat = qp.math.reshape(hadamard_transform_mat, shape)
    # make phase matrix that allows us to figure out phase contributions from Pauli Y terms.
    phase_mat = qp.math.convert_like(_make_phase_mat(n), H)
    # Multiply phase matrix to Hadamard transformed matrix and transpose the two Hilbert-space-dim axes
    coefficients = qp.math.moveaxis(
        qp.math.real(qp.math.multiply(hadamard_transform_mat, phase_mat)), -2, -1
    )
    # Extract the coefficients by reordering them according to the encoding in `qp.pauli.batched_pauli_decompose`
    indices = _make_extraction_indices(n)
    new_shape = (dim**2,) if batch is None else (batch, dim**2)
    return qp.math.reshape(coefficients[..., indices[0], indices[1]], new_shape)


_pauli_strings = (None, "X", "Y", "Z")


def _idx_to_pw(idx, n):
    pw = {}
    wire = n - 1
    while idx > 0:
        p = _pauli_strings[idx % 4]
        if p:
            pw[wire] = p
        idx //= 4
        wire -= 1
    return PauliWord(pw)


def batched_pauli_decompose(H: TensorLike, tol: float | None = None, pauli: bool = False):
    r"""Decomposes a Hermitian matrix or a batch of matrices into a linear combination
    of Pauli operators.

    Args:
        H (tensor_like[complex]): a Hermitian matrix of dimension ``(2**n, 2**n)`` or a collection
            of Hermitian matrices of dimension ``(batch, 2**n, 2**n)``.
        tol (float): Tolerance below which Pauli coefficients are discarded.
        pauli (bool): Whether to format the output as :class:`~.PauliSentence`.

    Returns:
        Union[~.Hamiltonian, ~.PauliSentence]: the matrix (matrices) decomposed as a
        linear combination of Pauli operators, returned either as a :class:`~.Hamiltonian`
        or :class:`~.PauliSentence` instance.

    .. seealso:: :func:`~.pauli_coefficients`

    **Examples**

    Consider the Hamiltonian :math:`H=\frac{1}{4} X_0 + \frac{2}{5} Z_0 X_1`. We can compute its
    matrix and get back the Pauli representation via ``batched_pauli_decompose``.

    >>> from pennylane2.labs.dla import batched_pauli_decompose
    >>> H = 1 / 4 * qp.X(0) + 2 / 5 * qp.Z(0) @ qp.X(1)
    >>> mat = H.matrix()
    >>> op = batched_pauli_decompose(mat)
    >>> op
    0.25 * X(1) + 0.4 * Z(1)
    >>> type(op)
    pennylane2.ops.op_math.sum.Sum

    We can choose to receive a :class:`~.PauliSentence` instead as output instead, by setting
    ``pauli=True``:

    >>> op = batched_pauli_decompose(mat, pauli=True)
    >>> type(op)
    <class 'pennylane2.core.pauli.PauliSentence'>

    This function supports batching and will return a list of operations for a batched input:

    >>> ops = [1 / 4 * qp.X(0), 1 / 2 * qp.Z(0) + 1e-7 * qp.Y(0)]
    >>> batch = np.stack([op.matrix() for op in ops])
    >>> batched_pauli_decompose(batch)
    [0.25 * X(0), 1e-07 * Y(0) + 0.5 * Z(0)]

    Small contributions can be removed by specifying the ``tol`` parameter, which defaults
    to ``1e-10``, accordingly:

    >>> batched_pauli_decompose(batch, tol=1e-6)
    [0.25 * X(0), 0.5 * Z(0)]
    """
    if tol is None:
        tol = 1e-10
    coeffs = pauli_coefficients(H)
    if single_H := qp.math.ndim(coeffs) == 1:
        coeffs = [coeffs]

    n = int(np.round(np.log2(qp.math.shape(coeffs)[1]))) // 2

    H_ops = []
    for _coeffs in coeffs:
        ids = qp.math.where(qp.math.abs(_coeffs) > tol)[0]
        sentence = PauliSentence(
            {_idx_to_pw(idx, n): c for c, idx in zip(_coeffs[ids], ids, strict=True)}
        )
        if pauli:
            H_ops.append(sentence)
        else:
            H_ops.append(qp.pauli.to_operator(sentence))

    if single_H:
        return H_ops[0]
    return H_ops


def orthonormalize(basis: Iterable[PauliSentence | LegacyOperator | np.ndarray]) -> np.ndarray:
    r"""Orthonormalize a list of basis vectors.

    Args:
        basis (Iterable[Union[PauliSentence, LegacyOperator, np.ndarray]]): List of basis vectors.

    Returns:
        np.ndarray: Orthonormalized basis vectors.

    .. seealso:: :func:`~trace_inner_product`, :func:`~orthonormalize`

    **Example**

    >>> from pennylane2.labs.dla import orthonormalize, check_orthonormal
    >>> from pennylane2.pauli import trace_inner_product
    >>> ops = [qp.X(0), qp.X(0) + qp.Y(0), qp.Y(0) + qp.Z(0)]
    >>> check_orthonormal(ops, trace_inner_product)
    False
    >>> ops_orth = orthonormalize(ops)
    >>> check_orthonormal(ops_orth, trace_inner_product)
    True

    This works also for lists of dense matrices as inputs
    >>> ops_m = [qp.matrix(op) for op in ops]
    >>> ops_m_orth = orthonormalize(ops_m)
    >>> ops_m_orth.shape
    (3, 2, 2)
    """

    if isinstance(basis, PauliVSpace) or all(
        isinstance(op, (PauliSentence, LegacyOperator)) for op in basis
    ):
        return _orthonormalize_ps(basis)

    if all(isinstance(op, np.ndarray) for op in basis):
        return _orthonormalize_np(basis)

    raise NotImplementedError(
        f"orthonormalize not implemented for basis of type {type(basis[0])}:\n{basis}"
    )


def _orthonormalize_np(basis: Iterable[np.ndarray]):
    basis = np.array(basis)
    gram_inv = np.linalg.pinv(sqrtm(trace_inner_product(basis, basis).real))
    return np.tensordot(gram_inv, basis, axes=1)


def _orthonormalize_ps(basis: PauliVSpace | Iterable[PauliSentence | LegacyOperator]):
    # We are generating a sparse pauli representation of the basis, where each entry of a basis vector corresponds to one of the Pauli words
    if isinstance(basis, PauliVSpace):
        basis = basis.basis

    if not all(isinstance(op, PauliSentence) for op in basis):
        basis = [op.pauli_rep for op in basis]

    if len(basis) == 0:
        return basis

    # Set up all unique pauli words in the basis
    all_pws = reduce(set.__or__, [set(ps.keys()) for ps in basis])
    num_pw = len(all_pws)

    # map pauli words to indices and back
    _pw_to_idx = {pw: i for i, pw in enumerate(all_pws)}
    _idx_to_pw = dict(enumerate(all_pws))

    # dense matrix representation of the basis in the sparse pauli representation
    _M = np.zeros((num_pw, len(basis)), dtype=float)

    for i, gen in enumerate(basis):
        for pw, value in gen.items():
            _M[_pw_to_idx[pw], i] = value

    # orthonormalize dense matrix using QR decomposition
    def gram_schmidt(X):
        Q, _ = np.linalg.qr(X)
        return Q

    OM = gram_schmidt(_M)

    # make sure the resulting matrix is orthonormal
    assert np.allclose(np.tensordot(OM.T, OM, axes=1), np.eye(OM.shape[1]))

    # reconstruct orthonormalized operators
    generators_orthogonal = []
    for i in range(len(basis)):
        u1 = PauliSentence({})
        for j in range(num_pw):
            u1 += _idx_to_pw[j] * OM[j, i]
        u1.prune()
        generators_orthogonal.append(u1)

    return generators_orthogonal


def check_orthonormal(g: Iterable[PauliSentence | LegacyOperator], inner_product: callable) -> bool:
    r"""
    Utility function to check if operators in ``g`` are orthonormal with respect to the provided ``inner_product``.

    Args:
        g (Iterable[Union[PauliSentence, LegacyOperator]]): List of operators
        inner_product (callable): Inner product function to check orthonormality

    Returns:
        bool: ``True`` if the operators are orthonormal, ``False`` otherwise.

    .. seealso:: :func:`~trace_inner_product`, :func:`~orthonormalize`

    **Example**

    >>> from pennylane2.labs.dla import orthonormalize, check_orthonormal
    >>> ops = [qp.X(0), qp.X(0) + qp.Y(0), qp.Y(0) + qp.Z(0)]
    >>> check_orthonormal(ops, qp.pauli.trace_inner_product)
    False
    >>> ops_orth = orthonormalize(ops)
    >>> check_orthonormal(ops_orth, trace_inner_product)
    True
    """
    for op in g:
        if not np.isclose(inner_product(op, op), 1.0):
            return False
    for opi, opj in combinations(g, r=2):
        if not np.isclose(inner_product(opi, opj), 0.0):
            return False
    return True
