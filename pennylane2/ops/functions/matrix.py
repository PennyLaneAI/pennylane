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
This module contains the qp.matrix function.
"""

from collections.abc import Sequence
from functools import partial

import pennylane2 as qp
from pennylane2.core.operator import Operator, Operator2, abstractify
from pennylane2.core.pauli import PauliSentence, PauliWord
from pennylane2.core.qscript import QuantumScript, QuantumScriptBatch
from pennylane2.core.queuing import QueuingManager
from pennylane2.core.transforms import transform
from pennylane2.decomposition.inspection import _decomp_contains_mcm
from pennylane2.exceptions import MatrixUndefinedError, TransformError
from pennylane2.typing import PostprocessingFn, TensorLike


def catalyst_qjit(qnode):
    """A method checking whether a qnode is compiled by catalyst.qjit"""
    return qnode.__class__.__name__ == "QJIT" and hasattr(qnode, "user_function")


def matrix(  # pylint: disable=too-many-branches
    op: Operator | PauliWord | PauliSentence | Sequence[Operator], wire_order=None
) -> TensorLike:
    r"""The dense matrix representation of an operation or quantum circuit.

    .. note::
        This method always returns a dense matrix. For workflows with sparse objects, consider using :func:`~pennylane2.operation.Operator.sparse_matrix`.

    Args:
        op (Operator or QNode or QuantumScript or Callable or PauliWord or PauliSentence): A quantum operator or quantum circuit.
        wire_order (Sequence[int], optional): Order of the wires in the quantum circuit.
            The default wire order depends on the type of ``op``:

            - If ``op`` is a :class:`~.QNode`, then the wire order is determined by the
              associated device's wires, if provided.

            - Otherwise, the wire order is determined by the order in which wires
              appear in the circuit.

            - See the usage details for more information.

    Returns:
        TensorLike or qnode (QNode) or quantum function (Callable) or tuple[List[QuantumScript], function]:

        If an operator, :class:`~PauliWord` or :class:`~PauliSentence` is provided as input, the matrix is returned directly in the form of a tensor.
        Otherwise, the transformed circuit is returned as described in :func:`qp.transform <pennylane2.transform>`.
        Executing this circuit will provide its matrix representation.

    **Example**

    Given an instantiated operator, ``qp.matrix`` returns the matrix representation:

    >>> op = qp.RX(0.54, wires=0)
    >>> qp.matrix(op)
    array([[0.9637709+0.j        , 0.       -0.26673144j],
           [0.       -0.26673144j, 0.9637709+0.j        ]])

    It can also be used in a functional form:

    >>> x = torch.tensor(0.6, requires_grad=True)
    >>> matrix_fn = qp.matrix(qp.RX)
    >>> matrix_fn(x, wires=0)
    tensor([[0.9553+0.0000j, 0.0000-0.2955j],
            [0.0000-0.2955j, 0.9553+0.0000j]], grad_fn=<StackBackward0>)

    In its functional form, it is fully differentiable with respect to gate arguments:

    >>> loss = torch.real(torch.trace(matrix_fn(x, wires=0)))
    >>> loss.backward()
    >>> x.grad
    tensor(-0.2955)

    This operator transform can also be applied to QNodes, tapes, and quantum functions
    that contain multiple operations; see Usage Details below for more details.

    .. details::
        :title: Usage Details

        ``qp.matrix`` can also be used with :class:`~PauliWord` and :class:`~PauliSentence` instances.
        Internally, we are using their ``to_mat()`` methods.

        >>> X0 = PauliWord({0:"X"})
        >>> np.allclose(qp.matrix(X0), X0.to_mat())
        True

        ``qp.matrix`` can also be used with QNodes, tapes, or quantum functions that
        contain multiple operations.

        Consider the following quantum function:

        .. code-block:: python

            def circuit(theta):
                qp.RX(theta, wires=1)
                qp.Z(0)

        We can use ``qp.matrix`` to generate a new function that returns the unitary matrix
        corresponding to the function ``circuit``:

        >>> matrix_fn = qp.matrix(circuit, wire_order=[1, 0])
        >>> theta = np.pi / 4
        >>> matrix_fn(theta)
        array([[ 0.92387953+0.j        ,  0.        +0.j        ,
             0.        -0.38268343j,  0.        +0.j        ],
           [ 0.        +0.j        , -0.92387953+0.j        ,
             0.        +0.j        ,  0.        +0.38268343j],
           [ 0.        -0.38268343j,  0.        +0.j        ,
             0.92387953+0.j        ,  0.        +0.j        ],
           [ 0.        +0.j        ,  0.        +0.38268343j,
             0.        +0.j        , -0.92387953+0.j        ]])

        You can also get the unitary matrix for operations on a subspace of a larger Hilbert space. For
        example, with the same function ``circuit`` and ``wire_order=[2, 0, 3, 1]`` you obtain the
        :math:`16\times 16` matrix for the operation :math:`I\otimes Z\otimes I\otimes  R_X(\theta)`.

        This unitary matrix can also be used in differentiable calculations. For example, consider the
        following cost function:

        .. code-block:: python

            import jax.numpy as jnp

            def circuit(theta):
                qp.RY(theta, wires=0)

            def cost(theta):
                matrix = qp.matrix(circuit, wire_order=[0])(theta)
                return jnp.real(jnp.trace(matrix))

        Since this cost function returns a real scalar as a function of ``theta``, we can differentiate it:

        >>> theta = jnp.array(0.3)
        >>> # Expected value is 2 * cos(0.3 / 2)
        >>> cost(theta)
        Array(1.97754...)
        >>> # The gradient is -sin(0.3 / 2)
        >>> qp.grad(cost)(theta)
        Array(-0.14943...)

    """
    if catalyst_qjit(op):
        op = op.user_function

    if not isinstance(op, Operator):

        if isinstance(op, (PauliWord, PauliSentence)):
            if wire_order is None and len(op.wires) > 1:
                raise ValueError(
                    "wire_order is required by qp.matrix() for PauliWords "
                    "or PauliSentences with more than one wire."
                )
            return op.to_mat(wire_order=wire_order)

        if isinstance(op, Sequence):
            op = QuantumScript(op)

        if isinstance(op, QuantumScript):

            if wire_order is None:
                error_base_str = (
                    "wire_order is required by qp.matrix() for tapes or sequences of operators"
                )
                if len(op.wires) > 1:
                    raise ValueError(error_base_str + " with more than one wire.")
                if len(op.wires) == 0:
                    raise ValueError(error_base_str + " without wires.")

        elif isinstance(op, qp.QNode):
            if wire_order is None and op.device.wires is None:
                raise ValueError(
                    "wire_order is required by qp.matrix() for QNodes if the device does "
                    "not have wires specified."
                )

        elif callable(op):
            if getattr(op, "num_wires", 0) != 1 and wire_order is None:
                raise ValueError("wire_order is required by qp.matrix() for quantum functions.")

        else:
            raise TransformError("Input is not an Operator, tape, QNode, or quantum function")

        return _matrix_transform(op, wire_order=wire_order)

    # Starting from now, op is an Operator
    # Validate wire_order
    if wire_order and not set(op.wires).issubset(wire_order):
        raise TransformError(
            f"Wires in circuit {list(op.wires)} are inconsistent with "
            f"those in wire_order {list(wire_order)}"
        )
    QueuingManager.remove(op)
    if op.has_matrix:
        return op.matrix(wire_order=wire_order)
    if op.has_sparse_matrix:
        return op.sparse_matrix(wire_order=wire_order).todense()
    if isinstance(op, Operator2):
        tape = _decompose_for_matrix(op)
        if tape is not None:
            return matrix(tape, wire_order=wire_order or op.wires)
    elif op.has_decomposition:
        with QueuingManager.stop_recording():
            ops = op.decomposition()
        return matrix(QuantumScript(ops), wire_order=wire_order or op.wires)
    raise MatrixUndefinedError(
        "Operator must define a matrix, sparse matrix, or decomposition for use with qp.matrix."
    )


def _decompose_for_matrix(op: Operator2) -> QuantumScript | None:
    """Apply the first applicable rule without mid-circuit measurements or wire allocations."""
    params = abstractify(op).arguments
    for rule in qp.list_decomps(op).applicable_to(op):
        if not rule.get_work_wire_spec(**params).total and not _decomp_contains_mcm(rule, params):
            return qp.tape.make_qscript(rule)(**op.arguments)
    return None


@partial(transform, is_informative=True)
def _matrix_transform(
    tape: QuantumScript, wire_order=None, **kwargs
) -> tuple[QuantumScriptBatch, PostprocessingFn]:

    if wire_order and not set(tape.wires).issubset(wire_order):
        raise TransformError(
            f"Wires in circuit {list(tape.wires)} are inconsistent with "
            f"those in wire_order {list(wire_order)}"
        )

    wires = kwargs.get("device_wires", None) or tape.wires
    wire_order = wire_order or wires

    def processing_fn(res):
        """Defines how matrix works if applied to a tape containing multiple operations."""

        params = res[0].get_parameters(trainable_only=False)
        interface = qp.math.get_interface(*params)

        # initialize the unitary matrix
        if len(res[0].operations) == 0:
            result = qp.math.eye(2 ** len(wire_order), like=interface)
        else:
            result = matrix(res[0].operations[0], wire_order=wire_order)

        for op in res[0].operations[1:]:
            U = matrix(op, wire_order=wire_order)
            # Coerce the matrices U and result and use matrix multiplication. Broadcasted axes
            # are handled correctly automatically by ``matmul`` (See e.g. NumPy documentation)
            result = qp.math.matmul(*qp.math.coerce([U, result], like=interface), like=interface)

        return result

    return [tape], processing_fn


@_matrix_transform.custom_qnode_transform
def _matrix_transform_qnode(self, qnode, targs, tkwargs):
    tkwargs.setdefault("device_wires", qnode.device.wires)
    return self.default_qnode_transform(qnode, targs, tkwargs)
