# Copyright 2018-2022 Xanadu Quantum Technologies Inc.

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
This file contains the implementation of the SProd class which contains logic for
computing the scalar product of operations.
"""

import pennylane2 as qp
from pennylane2 import math
from pennylane2.core.operator import Operator, abstractify
from pennylane2.core.pauli import PauliSentence
from pennylane2.core.queuing import QueuingManager
from pennylane2.exceptions import DecompositionUndefinedError, TermsUndefinedError
from pennylane2.ops._pauli_conversion import to_operator
from pennylane2.ops.op_math.pow import Pow
from pennylane2.ops.op_math.sum import Sum
from pennylane2.typing import TensorLike

from .composite import handle_recursion_error
from .symbolicop import ScalarSymbolicOp


def s_prod(scalar, operator, lazy=True):
    r"""Construct an operator which is the scalar product of the
    given scalar and operator provided.

    Args:
        scalar (float or complex): the scale factor being multiplied to the operator.
        operator (~.operation.Operator): the operator which will get scaled.

    Keyword Args:
        lazy=True (bool): If ``lazy=False`` and the operator is already a scalar product operator, the scalar provided will simply be combined with the existing scaling factor.
    Returns:
        ~ops.op_math.SProd: The operator representing the scalar product.

    .. note::

        This operator supports a batched base, a batched coefficient and a combination of both:

        >>> op = qp.s_prod(scalar=4, operator=qp.RX([1, 2, 3], wires=0))
        >>> qp.matrix(op).shape  # doctest: +SKIP
        (3, 2, 2)
        >>> op = qp.s_prod(scalar=[1, 2, 3], operator=qp.RX(1, wires=0))
        >>> qp.matrix(op).shape  # doctest: +SKIP
        (3, 2, 2)
        >>> op = qp.s_prod(scalar=[4, 5, 6], operator=qp.RX([1, 2, 3], wires=0))
        >>> qp.matrix(op).shape  # doctest: +SKIP
        (3, 2, 2)

        But it doesn't support batching of operators.

    .. seealso:: :class:`~.ops.op_math.SProd` and :class:`~.ops.op_math.SymbolicOp`

    **Example**

    >>> sprod_op = s_prod(2.0, qp.X(0))
    >>> sprod_op
    2.0 * X(0)
    >>> sprod_op.matrix()
    array([[0., 2.],
           [2., 0.]])
    """
    if lazy or not isinstance(operator, SProd):
        return SProd(scalar, operator)

    sprod_op = SProd(scalar=scalar * operator.scalar, base=operator.base)
    QueuingManager.remove(operator)
    return sprod_op


class SProd(ScalarSymbolicOp):
    r"""Arithmetic operator representing the scalar product of an
    operator with the given scalar.

    Args:
        scalar (float or complex): the scale factor being multiplied to the operator.
        base (~.operation.Operator): the operator which will get scaled.

    .. note::
        Currently this operator can not be queued in a circuit as an operation, only measured terminally.

    .. seealso:: :func:`~.ops.op_math.s_prod`

    **Example**

    >>> sprod_op = SProd(1.23, qp.X(0))
    >>> sprod_op
    1.23 * X(0)
    >>> qp.matrix(sprod_op)
    array([[0.  , 1.23],
           [1.23, 0.  ]])
    >>> sprod_op.terms()
    ([1.23], [X(0)])

    .. details::
        :title: Usage Details

        The SProd operation can also be measured inside a qnode as an observable.
        If the circuit is parametrized, then we can also differentiate through the observable.

        .. code-block:: python

            dev = qp.device("default.qubit", wires=1)

            @qp.qnode(dev, diff_method="best")
            def circuit(scalar, theta):
                qp.RX(theta, wires=0)
                return qp.expval(qp.s_prod(scalar, qp.Hadamard(wires=0)))

        >>> import jax.numpy as jnp
        >>> scalar, theta = jnp.array([1.2, 3.4])
        >>> tuple(np.asarray(g, dtype=float) for g in qp.grad(circuit, argnums=[0,1])(scalar, theta))
        (array(-0.6836...), array(0.2168...))

    """

    _name = "SProd"
    resource_keys = {"base", "coeff"}

    @property
    @handle_recursion_error
    def resource_params(self) -> dict:
        coeff = abstractify(self.scalar) if math.is_tracer(self.scalar) else self.scalar
        return {"base": abstractify(self.base), "coeff": coeff}

    def _flatten(self):
        return (self.scalar, self.base), tuple()

    @classmethod
    def _unflatten(cls, data, _):
        return cls(data[0], data[1])

    def __init__(self, scalar: TensorLike, base: Operator, _pauli_rep=None):
        super().__init__(base=base, scalar=scalar)

        if _pauli_rep:
            self._pauli_rep = _pauli_rep
        elif (base_pauli_rep := getattr(self.base, "pauli_rep", None)) and (
            self.batch_size is None
        ):

            pr = {pw: math.dot(coeff, scalar) for pw, coeff in base_pauli_rep.items()}
            self._pauli_rep = PauliSentence(pr)
        else:
            self._pauli_rep = None

    @handle_recursion_error
    def __repr__(self):
        """Constructor-call-like representation."""
        if isinstance(self.base, qp.ops.CompositeOp):
            return f"{self.scalar} * ({self.base})"
        return f"{self.scalar} * {self.base}"

    @handle_recursion_error
    def label(self, decimals=None, base_label=None, cache=None):
        """The label produced for the SProd op."""
        scalar_val = (
            f"{self.scalar}"
            if decimals is None
            else format(math.toarray(self.scalar), f".{decimals}f")
        )

        return base_label or f"{scalar_val}*{self.base.label(decimals=decimals, cache=cache)}"

    @property
    @handle_recursion_error
    def num_params(self):
        """Number of trainable parameters that the operator depends on.
        Usually 1 + the number of trainable parameters for the base op.

        Returns:
            int: number of trainable parameters
        """
        return 1 + self.base.num_params

    @handle_recursion_error
    def terms(self):
        r"""Representation of the operator as a linear combination of other operators.

        .. math:: O = \sum_i c_i O_i

        A ``TermsUndefinedError`` is raised if no representation by terms is defined.

        Returns:
            tuple[list[tensor_like or float], list[.Operation]]: list of coefficients :math:`c_i`
            and list of operations :math:`O_i`

        """
        try:
            base_coeffs, base_ops = self.base.terms()
            return [self.scalar * coeff for coeff in base_coeffs], base_ops
        except TermsUndefinedError:
            return [self.scalar], [self.base]

    @property
    @handle_recursion_error
    def is_verified_hermitian(self):
        """If the base operator is hermitian and the scalar is real,
        then the scalar product operator is hermitian."""
        if not self.base.is_verified_hermitian:
            return False
        if math.is_tracer(self.scalar):
            return not math.is_complex_dtype(self.scalar)
        return not math.iscomplex(self.scalar)

    @property
    @handle_recursion_error
    # pylint: disable-next=arguments-renamed,invalid-overridden-method
    def has_diagonalizing_gates(self):
        """Bool: Whether the Operator returns defined diagonalizing gates."""
        return self.base.has_diagonalizing_gates

    @handle_recursion_error
    def diagonalizing_gates(self):
        r"""Sequence of gates that diagonalize the operator in the computational basis.

        Given the eigendecomposition :math:`O = U \Sigma U^{\dagger}` where
        :math:`\Sigma` is a diagonal matrix containing the eigenvalues,
        the sequence of diagonalizing gates implements the unitary :math:`U^{\dagger}`.

        The diagonalizing gates rotate the state into the eigenbasis
        of the operator.

        A ``DiagGatesUndefinedError`` is raised if no representation by decomposition is defined.

        .. seealso:: :meth:`~.Operator.compute_diagonalizing_gates`.

        Returns:
            list[.Operator] or None: a list of operators
        """
        return self.base.diagonalizing_gates()

    @handle_recursion_error
    def eigvals(self):
        r"""Return the eigenvalues of the specified operator.

        This method uses pre-stored eigenvalues for standard observables where
        possible and stores the corresponding eigenvectors from the eigendecomposition.

        Returns:
            array: array containing the eigenvalues of the operator.
        """
        base_eigs = self.base.eigvals()
        if math.get_interface(self.scalar) == "torch" and self.scalar.requires_grad:
            base_eigs = math.convert_like(base_eigs, self.scalar)
        return self.scalar * base_eigs

    @handle_recursion_error
    def sparse_matrix(self, wire_order=None, format="csr"):
        """Computes, by default, a `scipy.sparse.csr_matrix` representation of this Tensor.

        This is useful for larger qubit numbers, where the dense matrix becomes very large, while
        consisting mostly of zero entries.

        Args:
            wire_order (Iterable): Wire labels that indicate the order of wires according to which the matrix
                is constructed. If not provided, ``self.wires`` is used.

        Returns:
            :class:`scipy.sparse._csr.csr_matrix`: sparse matrix representation
        """
        if self.pauli_rep:  # Get the sparse matrix from the PauliSentence representation
            return self.pauli_rep.to_mat(wire_order=wire_order or self.wires, format=format)
        mat = self.base.sparse_matrix(wire_order=wire_order).multiply(self.scalar)
        mat.eliminate_zeros()
        return mat.asformat(format)

    @property
    @handle_recursion_error
    def has_sparse_matrix(self):  # pylint: disable=arguments-renamed,invalid-overridden-method
        return self.pauli_rep is not None or self.base.has_sparse_matrix

    @property
    @handle_recursion_error
    def has_matrix(self):
        """Bool: Whether or not the Operator returns a defined matrix."""
        return self.base.has_matrix

    @staticmethod
    @handle_recursion_error
    def _matrix(scalar, mat):
        return scalar * mat

    def pow(self, z):
        """Returns the operator raised to a given power."""
        return [SProd(scalar=self.scalar**z, base=Pow(base=self.base, z=z))]

    def adjoint(self):
        """Create an operation that is the adjoint of this one.

        Adjointed operations are the conjugated and transposed version of the
        original operation. Adjointed ops are equivalent to the inverted operation for unitary
        gates.

        Returns:
            The adjointed operation.
        """
        return SProd(scalar=math.conjugate(self.scalar), base=qp.adjoint(self.base))

    @handle_recursion_error
    def simplify(self) -> Operator:  # pylint: disable=too-many-return-statements
        """Reduce the depth of nested operators to the minimum.

        Returns:
            .Operator: simplified operator
        """
        # try using pauli_rep:
        if pr := self.pauli_rep:
            pr.prune()
            return to_operator(pr, identity_wires=self.wires)

        if self.scalar == 1:
            return self.base.simplify()
        if isinstance(self.base, SProd):
            scalar = self.scalar * self.base.scalar
            if scalar == 1:
                return self.base.base.simplify()
            return SProd(scalar=scalar, base=self.base.base.simplify())

        new_base = self.base.simplify()
        if isinstance(new_base, Sum):
            return Sum(
                *(SProd(scalar=self.scalar, base=summand).simplify() for summand in new_base)
            )
        if isinstance(new_base, SProd):
            return SProd(scalar=self.scalar, base=new_base).simplify()
        return SProd(scalar=self.scalar, base=new_base)

    @property
    def has_decomposition(self):
        return not math.is_tracer(self.scalar) and math.allclose(math.abs(self.scalar), 1)

    def decomposition(self):
        if math.is_tracer(self.scalar) or not math.allclose(math.abs(self.scalar), 1):
            raise DecompositionUndefinedError(
                "Decompositins of SProd are only defined for scalars with norm 1."
            )
        ops = [qp.GlobalPhase(-math.angle(self.scalar)), self.base]
        if QueuingManager.recording():
            qp.apply(self.base)
        return ops
