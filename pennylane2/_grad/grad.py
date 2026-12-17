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
This submodule contains the differentiation wrappers :class:`grad` and :func:`jacobian`
"""

import inspect
import numbers
from collections.abc import Iterable, Sequence
from functools import wraps

import jax
from jax.tree_util import tree_flatten, tree_leaves, tree_unflatten, treedef_tuple

from pennylane2 import capture
from pennylane2.compiler import compiler

jacobian_prim = capture.QpPrimitive("jacobian")
jacobian_prim.multiple_results = True
jacobian_prim.prim_type = "higher_order"


@jacobian_prim.def_impl
# pylint: disable-next=too-many-arguments,unused-argument
def _grad_impl(*args, argnums, jaxpr, n_consts, method, h, scalar_out, fn):
    if method != "auto":  # pragma: no cover
        raise ValueError(f"Invalid value '{method=}' without QJIT.")
    consts = args[:n_consts]
    args = args[n_consts:]

    def func(*inner_args):
        res = jax.core.eval_jaxpr(jaxpr, consts, *inner_args)
        return res[0] if scalar_out else res

    if scalar_out:
        res = jax.grad(func, argnums=argnums)(*args)
    else:
        res = jax.jacobian(func, argnums=argnums)(*args)
    return jax.tree_util.tree_leaves(res)


@jacobian_prim.def_abstract_eval
# pylint: disable-next=too-many-arguments,unused-argument
def _grad_abstract(*args, argnums, jaxpr, n_consts, method, h, scalar_out, fn):
    if scalar_out and not (len(jaxpr.outvars) == 1 and jaxpr.outvars[0].aval.shape == ()):
        raise TypeError("Grad only applies to scalar-output functions. Try jacobian.")
    in_avals = tuple(args[i + n_consts] for i in argnums)
    out_shapes = tuple(outvar.aval.shape for outvar in jaxpr.outvars)
    return [
        _ShapedArray(out_shape + in_aval.shape, in_aval.dtype, weak_type=in_aval.weak_type)
        for out_shape in out_shapes
        for in_aval in in_avals
    ]


def _ShapedArray(shape, dtype, weak_type=False):
    if jax.config.jax_dynamic_shapes and any(
        not isinstance(s, int) for s in shape
    ):  # pragma: no cover
        return jax.core.DShapedArray(shape, dtype, weak_type=weak_type)
    return jax.core.ShapedArray(shape, dtype, weak_type=weak_type)


def _setup_argnums(argnums: int | Sequence[int] | None) -> tuple[tuple[int, ...], bool]:
    if argnums is None:
        argnums = 0
    if argnums_is_int := isinstance(argnums, int):
        argnums = (argnums,)
    if not isinstance(argnums, Sequence):
        raise ValueError(
            f"argnums should be an integer or a Sequence of integers, got type {type(argnums)}"
        )
    argnums = tuple(argnums)
    if not all(isinstance(a, int) for a in argnums):
        raise ValueError(f"argnums should be an integer or a Sequence of integers, got {argnums}")
    return argnums, argnums_is_int


def _args_and_argnums(args, argnums):
    """
    Perform some setup for args and argnums that are consistent between grad and vjp.

    Returns:
        Flat arguments
        Flat argnums
        Pytree for all the args
        Pytree for the trainable args

    Processing steps are:
    * set default values for argnums
    * validating the length of the argnums
    * flattening out the args and argnums
    * extracting out the pytree just for the trainable args

    """
    argnums, argnums_is_int = _setup_argnums(argnums)

    if max(argnums) >= len(args):
        raise ValueError(
            f"Differentiating with respect to argnums {argnums} requires at least {max(argnums)+1}"
            f" positional arguments. Got {len(args)} positional arguments."
        )

    flat_args, in_trees = zip(*(tree_flatten(arg) for arg in args), strict=True)
    full_in_tree = treedef_tuple(in_trees)

    # Create a new input tree that only takes inputs marked by argnums into account
    trainable_in_trees = (in_tree for i, in_tree in enumerate(in_trees) if i in argnums)
    # If an integer was provided as argnums, unpack the arguments axis of the derivatives
    if argnums_is_int:
        trainable_in_tree = next(trainable_in_trees)
    else:
        trainable_in_tree = treedef_tuple(trainable_in_trees)

    # Create argnums for the flat list of input arrays. For each flattened argument,
    # add a list of flat argnums if the argument is trainable and an empty list otherwise.
    start = 0
    flat_argnums_gen = (
        (
            list(range(start, (start := start + len(flat_arg))))
            if i in argnums
            else list(range((start := start + len(flat_arg)), start))
        )
        for i, flat_arg in enumerate(flat_args)
    )
    flat_argnums = tuple(sum(flat_argnums_gen, start=[]))
    flat_args = sum(flat_args, start=[])
    return flat_args, flat_argnums, full_in_tree, trainable_in_tree


def _setup_h(h):
    if h is None:
        return 1e-6
    if not isinstance(h, numbers.Number):
        raise ValueError(f"Invalid h value ({h}). number was expected.")
    return h


def _setup_method(method):
    method = method or "auto"
    if method not in {"auto", "fd"}:
        raise ValueError(f"Got unrecognized method {method}. Options are 'auto' and 'fd'.")
    return method


def _capture_diff(func, *, argnums=None, scalar_out: bool = False, method=None, h=None):
    """Capture-compatible gradient computation."""
    h = _setup_h(h)
    method = _setup_method(method)
    _argnums = argnums  # somehow renaming stops it from being unbound?

    @wraps(func)
    def new_func(*args, **kwargs):
        flat_args, flat_argnums, full_in_tree, trainable_in_tree = _args_and_argnums(args, _argnums)

        # Create fully flattened function (flat inputs & outputs)
        flat_fn = capture.FlatFn(func, full_in_tree)

        abstracted_axes, abstract_shapes = capture.determine_abstracted_axes(tuple(flat_args))
        jaxpr = jax.make_jaxpr(flat_fn, abstracted_axes=abstracted_axes)(*flat_args, **kwargs)

        num_abstract_shapes = len(abstract_shapes)
        shift = num_abstract_shapes
        shifted_argnums = tuple(a + shift for a in flat_argnums)

        flat_inputs, _ = tree_flatten((args, kwargs))
        prim_kwargs = {
            "argnums": shifted_argnums,
            "jaxpr": jaxpr.jaxpr,
            "n_consts": len(jaxpr.consts),
            "fn": func,
            "method": method,
            "h": h,
            "scalar_out": scalar_out,
        }
        out_flat = jacobian_prim.bind(
            *jaxpr.consts,
            *abstract_shapes,
            *flat_inputs,
            **prim_kwargs,
        )

        # flatten once more to go from 2D derivative structure (outputs, args) to flat structure
        out_flat = tree_leaves(out_flat)
        assert flat_fn.out_tree is not None, "out_tree should be set after executing flat_fn"
        # The derivative output tree is the composition of output tree and trainable input trees
        combined_tree = flat_fn.out_tree.compose(trainable_in_tree)
        return tree_unflatten(combined_tree, out_flat)

    return new_func


class grad:  # pylint: disable=too-few-public-methods
    """Returns a callable that computes the gradient of a function with a real scalar output.

    Args:
        func (function): A Python function or QNode that returns a real scalar and may
            combine quantum and classical computations.
        argnums (int, Sequence[int], None): Indices of the positional arguments to differentiate.
            If ``None``, the first positional argument is differentiated.
        method (str): Gradient method for :func:`~.qjit`: ``"auto"`` or ``"fd"``.
            Leave unset for non-compiled functions.
        h (float): Step size for finite differences within :func:`~.qjit`.
            Leave unset for non-compiled functions.

    Returns:
        function: The function that returns the gradient of the input
        function with respect to the differentiable arguments, or, if specified,
        the arguments in ``argnums``.

    **Examples**

    Differentiate a classical function of JAX inputs. By default, only the first
    positional argument is differentiated:

    .. code-block:: python

        import jax
        import jax.numpy as jnp

        jax.config.update("jax_enable_x64", True)

        def cost(first, second):
            return first**2 + first * second

        first, second = jnp.array(2.0), jnp.array(3.0)

    >>> qp.grad(cost)(first, second)
    Array(7., dtype=float64, weak_type=True)

    Select another argument by its index:

    >>> qp.grad(cost, argnums=1)(first, second)
    Array(2., dtype=float64, weak_type=True)

    A sequence of indices returns a tuple of gradients:

    >>> qp.grad(cost, argnums=(0, 1))(first, second)
    (Array(7., dtype=float64, weak_type=True), Array(2., dtype=float64, weak_type=True))

    Differentiate a QNode with a scalar expectation value:

    .. code-block:: python

        @qp.qnode(qp.device("lightning.qubit", wires=1))
        def circuit(angle):
            qp.RY(angle, wires=0)
            return qp.expval(qp.Z(0))

    >>> qp.grad(circuit)(jnp.array(0.5))
    Array(-0.47942554, dtype=float64)

    .. details::
        :title: Usage Details

        Outside of :func:`~.qjit`, differentiation is performed with ``jax.grad``.
        For vector-valued outputs, use :func:`pennylane2.jacobian`.

        As in JAX and within :func:`~.qjit`, the first positional argument is
        differentiated by default. Use ``argnums`` to select positional arguments
        explicitly.

        With :func:`~.qjit`, ``method`` selects the differentiation method:

        - ``"auto"`` defers quantum differentiation to the method specified by the QNode,
          while the classical computation is differentiated using traditional auto-diff.
          Catalyst supports ``"parameter-shift"`` and ``"adjoint"`` on internal QNodes.
          QNodes with ``diff_method="finite-diff"`` are not supported with ``"auto"``.
        - ``"fd"`` uses first-order finite differences for the entire hybrid function.

        .. note::

            When used with :func:`~.qjit`, this function currently only supports the
            Catalyst compiler.

            Please see the Catalyst :doc:`quickstart guide <catalyst:dev/quick_start>`,
            as well as the :doc:`sharp bits </introduction/sharp_bits>`
            page for an overview of the restrictions on compiled PennyLane2 programs.

    """

    def __init__(self, func, argnums=None, h=None, method=None):
        self._h = h
        self._method = method

        self._func = func
        self._argnums = argnums

        # just the validation
        _setup_argnums(argnums)

        # need to preserve input signature for use in catalyst AOT compilation,
        # without the return annotation
        self.__signature__ = inspect.signature(self._func).replace(
            return_annotation=inspect.Signature.empty
        )
        fn_name = getattr(self._func, "__name__", repr(self._func))
        self.__name__ = f"<grad: {fn_name}>"

    def __call__(self, *args, **kwargs):
        if active_jit := compiler.active_compiler():
            available_eps = compiler.AvailableCompilers.names_entrypoints
            ops_loader = available_eps[active_jit]["ops"].load()
            return ops_loader.grad(
                self._func, method=self._method, h=self._h, argnums=self._argnums
            )(*args, **kwargs)

        if capture.enabled():
            return _capture_diff(
                self._func, argnums=self._argnums, scalar_out=True, method=self._method, h=self._h
            )(*args, **kwargs)

        if self._method:
            raise ValueError(f"method = '{self._method}' unsupported without QJIT. Must be `None`.")
        if self._h:
            raise ValueError(f"h = {self._h} unsupported without QJIT. Must be ``None``.")

        argnums, unpack = _setup_argnums(self._argnums)
        return jax.grad(self._func, argnums=argnums[0] if unpack else argnums)(*args, **kwargs)


class jacobian:  # pylint: disable=too-few-public-methods
    """Returns the Jacobian as a callable function of vector-valued (functions of) QNodes.
    Outside of :func:`~.qjit`, this function uses ``jax.jacobian``. As in JAX and within
    :func:`~.qjit`, the first positional argument is differentiated by default. Use
    ``argnums`` to select positional arguments explicitly.

    .. note::

        When used with :func:`~.qjit`, this function currently only supports the
        Catalyst compiler.

        Please see the Catalyst :doc:`quickstart guide <catalyst:dev/quick_start>`,
        as well as the :doc:`sharp bits </introduction/sharp_bits>`
        page for an overview of the restrictions on compiled PennyLane2 programs.


    Args:
        func (function): A vector-valued Python function or QNode that contains
            a combination of quantum and classical nodes. The output of the computation
            must consist of a single NumPy array (if classical) or a tuple of
            expectation values (if a quantum node)

        argnums (int, Sequence[int], None): Which argument(s) to take the Jacobian
            with respect to. If a sequence is given, the Jacobian corresponding
            to all marked inputs and all output elements is returned. If ``None``,
            the first positional argument is differentiated.

        method (str): Specifies the gradient method when used with the :func:`~.qjit`
            decorator. Outside of :func:`~.qjit`, this keyword argument
            has no effect and should not be set. In just-in-time (JIT) mode,
            this can be any of ``["auto", "fd"]``, where:

            - ``"auto"`` represents deferring the quantum differentiation to the method
              specified by the QNode, while the classical computation is differentiated
              using traditional auto-diff. Catalyst supports ``"parameter-shift"`` and
              ``"adjoint"`` on internal QNodes. QNodes with ``diff_method="finite-diff"``
              are not supported with ``"auto"``.

            - ``"fd"`` represents first-order finite-differences for the entire hybrid
              function.

        h (float): The step-size value for the finite-difference (``"fd"``) method within
            :func:`~.qjit` decorated functions. This value has no effect in non-compiled
            functions.

    Returns:
        function: the function that returns the Jacobian of the input function with respect to the
        arguments in argnums

    For ``argnums=None``, only the first positional argument is differentiated, as
    ``jax.jacobian`` does. To differentiate several arguments, pass their indices as
    ``argnums``.

    The returned function takes the same arguments as the original function.
    Its result preserves the output pytree, with a derivative for each
    selected argument at every output leaf. For scalar arguments ``x`` and ``y``,
    outputs ``(x**2, x*y)`` with ``argnums=(0, 1)`` produce ``((2*x, 0), (y, x))``.
    The tuple nesting reflects the output and argument structure. Each array leaf
    has shape ``(*output leaf shape, *input leaf shape)``, which is ``()`` in this
    scalar example. A single integer ``argnums``, or ``None``, omits the argument
    tuple at each output leaf.

    **Example**

    Consider the QNode

    .. code-block:: python

        import pennylane2 as qp
        import jax.numpy as jnp

        dev = qp.device("default.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(weights):
            qp.RX(weights[0, 0, 0], wires=0)
            qp.RY(weights[0, 0, 1], wires=1)
            qp.RZ(weights[1, 0, 2], wires=0)
            return qp.probs()

        weights = jnp.array([[[0.2, 0.9, -1.4]], [[0.5, 0.2, 0.1]]])

    It has a single array-valued QNode argument with shape ``(2, 1, 3)`` and outputs
    the probability of each 2-wire basis state, of which there are ``2**num_wires`` = 4.
    Therefore, the Jacobian of this QNode will be a single array with shape ``(4, 2, 1, 3)``:

    >>> qp.jacobian(circuit)(weights).shape
    (4, 2, 1, 3)

    On the other hand, consider the following QNode for the same circuit
    structure:

    .. code-block:: python

        @qp.qnode(dev)
        def circuit(x, y, z):
            qp.RX(x, wires=0)
            qp.RY(y, wires=1)
            qp.RZ(z, wires=0)
            return qp.probs()

        x = jnp.array(0.2)
        y = jnp.array(0.9)
        z = jnp.array(-1.4)

    It has three scalar QNode arguments and outputs the probability for each of
    the 4 basis states. By default, only the Jacobian with respect to the first
    argument ``x`` is computed, as within :func:`~.qjit`:

    >>> qp.jacobian(circuit)(x, y, z).shape
    (4,)

    To differentiate with respect to all three arguments, provide their indices.
    The Jacobian is then a three-tuple of arrays with the shape ``(4,)``:

    >>> jac = qp.jacobian(circuit, argnums=(0, 1, 2))(x, y, z)
    >>> len(jac)
    3
    >>> for sub_jac in jac:
    ...     print(sub_jac.shape)
    (4,)
    (4,)
    (4,)

    For a more advanced setting of QNode arguments, consider the QNode

    .. code-block:: python

        dev = qp.device("default.qubit", wires=3)

        @qp.qnode(dev)
        def circuit(x, y):
            qp.RX(x[0], wires=0)
            qp.RY(y[0, 3], wires=1)
            qp.RX(x[1], wires=2)
            return qp.probs()

        x = jnp.array([0.1, 0.5])
        y = jnp.array([[-0.3, 1.2, 0.1, 0.9], [-0.2, -3.1, 0.5, -0.7]])

    To differentiate both ``x`` and ``y``, specify their argument indices:

    >>> jac = qp.jacobian(circuit, argnums=(0, 1))(x, y)
    >>> len(jac)
    2
    >>> qp.math.shape(jac[0])
    (8, 2)
    >>> qp.math.shape(jac[1])
    (8, 2, 4)

    As we can see, there are two entries in the output, one Jacobian for each
    QNode argument. The shape ``(8, 2)`` of the first Jacobian is the combination
    of the QNode output shape (``(8,)``) and the shape of ``x`` (``(2,)``).
    Similarly, the shape ``(2, 4)`` of ``y`` leads to a Jacobian shape ``(8, 2, 4)``.

    Instead, we may choose the output to contain only one of the two
    entries by providing an iterable as ``argnums``:

    >>> jac = qp.jacobian(circuit, argnums=[1])(x, y)
    >>> len(jac)
    1
    >>> qp.math.shape(jac)
    (1, 8, 2, 4)

    Here we included the size of the tuple in the shape analysis, corresponding to the
    first dimension of size ``1``.

    Finally, we may want to receive the single entry above directly, not as a tuple
    with a single entry. This is done by providing a single integer as ``argnums``

    >>> jac = qp.jacobian(circuit, argnums=1)(x, y)
    >>> len(jac)
    8
    >>> qp.math.shape(jac)
    (8, 2, 4)

    As expected, the tuple was unpacked and we directly received the Jacobian of the
    QNode with respect to ``y``.

    We can also compute the Jacobian transformation inside a :func:`~.qjit` decorated program:

    .. code-block:: python

        dev = qp.device("lightning.qubit", wires=1)

        @qp.qjit
        def workflow(x):
            @qp.qnode(dev)
            def circuit(x):
                qp.RX(jnp.pi * x[0], wires=0)
                qp.RY(x[1], wires=0)
                return qp.probs()

            g = qp.jacobian(circuit)
            return g(x)

    >>> workflow(jnp.array([2.0, 1.0]))
    Array([[ 3.48786850e-16, -4.20735492e-01],
           [-8.71967125e-17,  4.20735492e-01]], dtype=float64)

    To compute the Jacobian with finite differences, set ``method="fd"``:

    .. code-block:: python

        @qp.qjit
        def workflow(x):
            @qp.qnode(dev)
            def circuit(x):
                qp.RX(jnp.pi * x[0], wires=0)
                qp.RY(x[1], wires=0)
                return qp.probs()

            g = qp.jacobian(circuit, method="fd", h=0.3)
            return g(x)

    >>> workflow(jnp.array([2.0, 1.0]))
    Array([[-0.37120096, -0.45467246],
           [ 0.37120096,  0.45467246]], dtype=float64)

    """

    def __init__(self, func, argnums=None, method=None, h=None):
        self._func = func
        self._argnums = tuple(argnums) if isinstance(argnums, Iterable) else argnums
        self._method = method
        self._h = h

        # need to preserve input signature for use in catalyst AOT compilation,
        # without the return annotation
        self.__signature__ = inspect.signature(self._func).replace(
            return_annotation=inspect.Signature.empty
        )
        fn_name = getattr(self._func, "__name__", repr(self._func))
        self.__name__ = f"<jacobian: {fn_name}>"

    def __call__(self, *args, **kwargs):
        if active_jit := compiler.active_compiler():
            available_eps = compiler.AvailableCompilers.names_entrypoints
            ops_loader = available_eps[active_jit]["ops"].load()
            return ops_loader.jacobian(
                self._func, method=self._method, h=self._h, argnums=self._argnums
            )(*args, **kwargs)

        if capture.enabled():
            g = _capture_diff(
                self._func, argnums=self._argnums, scalar_out=False, method=self._method, h=self._h
            )
            return g(*args, **kwargs)

        if self._method:
            raise ValueError(f"method = '{self._method}' unsupported without QJIT. Must be `None`.")
        if self._h:
            raise ValueError(f"h = {self._h} unsupported without QJIT. Must be ``None``.")

        argnums, unpack = _setup_argnums(self._argnums)
        return jax.jacobian(self._func, argnums=argnums[0] if unpack else argnums)(*args, **kwargs)
