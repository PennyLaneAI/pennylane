# Copyright 2022 Xanadu Quantum Technologies Inc.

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
Contains the condition transform.
"""

import functools
from collections.abc import Callable, Sequence
from typing import Union

import jax

import pennylane2 as qp
from pennylane2 import QueuingManager, math
from pennylane2.capture import FlatFn, HintedCallable
from pennylane2.capture import enabled as capture_enabled
from pennylane2.capture.autograph import wraps
from pennylane2.capture.custom_primitives import QpPrimitive
from pennylane2.capture.dynamic_shapes import register_custom_staging_rule
from pennylane2.capture.hint import get_hints
from pennylane2.capture.op_eqns import pop_op_eqns
from pennylane2.compiler import compiler
from pennylane2.core.apply import apply
from pennylane2.core.operator import Operation, Operator, Operator1, Operator2
from pennylane2.core.operator.base import AbstractOperator  # tach-ignore
from pennylane2.exceptions import ConditionalTransformError
from pennylane2.ops.op_math.symbolicop import SymbolicOp, _expected_ndim_params


def _add_abstract_shapes(f):
    """Add the shapes of all the returned variables before the returned variables.

    Dynamic shape support currently has a lot of dragons. This function is subject to change
    at any moment. Use duplicate code till reliable abstractions are found.

    >>> jax.config.update("jax_dynamic_shapes", True)  # doctest: +SKIP
    >>> jax.config.update("jax_enable_x64", True)
    >>> @qp.capture.FlatFn
    ... def f(x):
    ...     return x + 1
    >>> jax.make_jaxpr(f, abstracted_axes={0:"a"})(jnp.zeros(4))  # doctest: +SKIP
    { lambda ; a:i64[] b:f64[a]. let
        c:f64[a] = broadcast_in_dim[
          broadcast_dimensions=()
          shape=(None,)
          sharding=None
        ] 1.0:f64[] a
        d:f64[a] = add b c
      in (d,) }
    >>> jax.make_jaxpr(_add_abstract_shapes(f), abstracted_axes={0:"a"})(jnp.zeros(4))  # doctest: +SKIP
    { lambda ; a:i64[] b:f64[a]. let
        c:f64[a] = broadcast_in_dim[
          broadcast_dimensions=()
          shape=(None,)
          sharding=None
        ] 1.0:f64[] a
        d:f64[a] = add b c
      in (a, d) }

    Now both the dimension of the array and the array are getting returned, rather than
    just the array.

    Note that we assume that ``f`` returns a sequence of tensorlikes, like ``FlatFn`` would.

    """

    def new_f(*args, **kwargs):
        out = f(*args, **kwargs)
        shapes = []
        for x in out:
            shapes.extend(s for s in getattr(x, "shape", ()) if math.is_tracer(s))
        return *shapes, *out

    return new_f


def _is_operator_type(fn):
    """Determine whether ``fn`` is a subclass of ``Operator``, or a (possibly nested) hinted
    or ``partial`` wrapper of an ``Operator`` subclass."""
    while isinstance(fn, (HintedCallable, functools.partial)):
        fn = fn.f if isinstance(fn, HintedCallable) else fn.func
    return isinstance(fn, type) and issubclass(fn, Operator)


def _format_and_validate_branch_fn(fn):
    """Normalizes conditional branches to prevent quantum operators from being returned."""

    # Format directly returned operators as a function with no return
    if _is_operator_type(fn):

        def fn_with_no_return(*args, **kwargs):
            fn(*args, **kwargs)

        return fn_with_no_return

    # Standard branch functions should not return any Operator2

    def wrapped_fn(*args, **kwargs):
        output = fn(*args, **kwargs)
        if any(
            isinstance(l, Operator2)
            for l in jax.tree.leaves(output, is_leaf=lambda obj: isinstance(obj, Operator2))
        ):
            raise ValueError("Operator2 instances cannot be returned from conditional branches.")
        return output

    return wrapped_fn


def _drop_operator_return(fn):
    """Wrap operator types so that they do not return the created operator. Other branch
    functions are returned unchanged."""
    return _format_and_validate_branch_fn(fn) if _is_operator_type(fn) else fn


def _empty_return_fn(*_, **__):
    return None


def _get_hint(branch_fn):
    p = get_hints(branch_fn, {"branch-prob"}).get("branch-prob")
    return float(p) if p is not None else p


def _setup_probs(branch_fns) -> None | tuple[float, ...]:
    branch_probs = [_get_hint(f) for f in branch_fns]
    n_encountered = sum(bool(p is not None) for p in branch_probs)
    if not n_encountered:
        return None
    if n_encountered == len(branch_fns):
        return tuple[float](branch_probs)

    total = sum(s for s in branch_probs if s is not None)
    guess = max(1 - total, 0) / (len(branch_fns) - n_encountered)
    return tuple[float](guess if p is None else p for p in branch_probs)


def _handle_op(fn, branch_name: str):
    if fn is None:
        return fn

    if math.is_tracer(fn) and isinstance(fn.aval, AbstractOperator):
        raise ValueError(
            f"Got Operator1 AbstractOperator as input to cond {branch_name}. Only Operator2 is supported."
        )
    if isinstance(fn, Operator1):
        raise ValueError(
            f"Got Operator1 input {fn} to cond {branch_name}. Only Operator2 is supported."
        )
    if isinstance(fn, Operator2):
        pop_op_eqns((fn,))

        def new_fn():
            apply(fn)

        return new_fn
    raise ValueError(
        f"If true_fn is an Operator2, all other branches must be Operator2 or None. Got {fn} for {branch_name}."
    )


def _handle_op_inputs(condition, true_fn, false_fn, elifs):
    new_true_fn = _handle_op(true_fn, "true_fn")
    new_false_fn = _handle_op(false_fn, "false_fn")
    new_elifs = tuple((c, _handle_op(fn, "elif")) for c, fn in elifs)

    return CondCallable(condition, new_true_fn, new_false_fn, new_elifs)()


class Conditional(SymbolicOp, Operation):
    """A Conditional Operation.

    Unless you are a Pennylane plugin developer, **you should NOT directly use this class**,
    instead, use the :func:`qp.cond <.cond>` function.

    The ``Conditional`` class is a container class that defines an operation
    that should be applied relative to a single measurement value.

    Support for executing ``Conditional`` operations is device-dependent. If a
    device doesn't support mid-circuit measurements natively, then the QNode
    will apply the :func:`defer_measurements` transform.

    Args:
        expr (qp.ops.MeasurementValue): the measurement outcome value to consider
        then_op (Operation): the PennyLane operation to apply conditionally
    """

    def __init__(self, expr, then_op: Operation):  # pylint: disable=super-init-not-called
        self.hyperparameters["meas_val"] = expr
        self._name = f"Conditional({then_op.name})"
        self.hyperparameters["base"] = then_op
        self._pauli_rep = None
        self.queue()
        self._wires = then_op.wires

        if self.grad_recipe is None:
            self.grad_recipe = [None] * self.num_params

    def label(self, decimals=None, base_label=None, cache=None):
        return self.base.label(decimals=decimals, base_label=base_label, cache=cache)

    @property
    def meas_val(self):
        """the measurement outcome value to consider from `expr` argument"""
        return self.hyperparameters["meas_val"]

    @property
    def num_params(self):
        return self.base.num_params

    @property
    def ndim_params(self):
        return _expected_ndim_params(self.base)

    def map_wires(self, wire_map):
        meas_val = self.meas_val.map_wires(wire_map)
        then_op = self.base.map_wires(wire_map)
        return Conditional(meas_val, then_op=then_op)

    def matrix(self, wire_order=None):
        return self.base.matrix(wire_order=wire_order)

    @property
    # pylint: disable-next=arguments-renamed,invalid-overridden-method
    def has_diagonalizing_gates(self):
        return self.base.has_diagonalizing_gates

    def diagonalizing_gates(self):
        return self.base.diagonalizing_gates()

    def eigvals(self):
        return self.base.eigvals()

    @property
    def has_adjoint(self):  # pylint: disable=arguments-renamed,invalid-overridden-method
        return self.base.has_adjoint

    def adjoint(self):
        return Conditional(self.meas_val, self.base.adjoint())


class CondCallable:
    """Base class to represent a conditional function with boolean predicates.

    Args:
        condition (bool): a conditional expression
        true_fn (callable): The function to apply if ``condition`` is ``True``
        false_fn (callable): The function to apply if ``condition`` is ``False``
        elifs (List(Tuple(bool, callable))): A list of (bool, elif_fn) clauses.

    Passing ``false_fn`` and ``elifs`` on initialization
    is optional; these functions can be registered post-initialization
    via decorators:

    .. code-block:: python

        def f(x):
            @qp.cond(x > 0)
            def conditional(y):
                return y ** 2

            @conditional.else_if(x < -2)
            def conditional(y):
                return y

            @conditional.otherwise
            def conditional_false_fn(y):
                return -y

            return conditional(x + 1)

    >>> [f(0.5), f(-3), f(-0.5)]
    [2.25, -2, -0.5]
    """

    def __init__(self, condition, true_fn, false_fn=None, elifs=()):
        self.preds = [condition]
        self.branch_fns = [true_fn]
        self.otherwise_fn = false_fn

        if elifs:
            elif_preds, elif_fns = list(zip(*elifs, strict=True))
            self.preds.extend(elif_preds)
            self.branch_fns.extend(elif_fns)

        self._branch_probs = _setup_probs((*self.branch_fns, self.otherwise_fn))

    def else_if(self, pred):
        """Decorator that allows else-if functions to be registered with a corresponding
        boolean predicate.

        Args:
            pred (bool): The predicate that will determine if this branch is executed.

        Returns:
            callable: decorator that is applied to the else-if function
        """

        def decorator(branch_fn):
            self.preds.append(pred)
            self.branch_fns.append(branch_fn)
            self._branch_probs = _setup_probs((*self.branch_fns, self.otherwise_fn))
            return self

        return decorator

    def otherwise(self, otherwise_fn):
        """Decorator that registers the function to be run if all
        conditional predicates (including optional) evaluates to ``False``.

        Args:
            otherwise_fn (callable): the function to apply if all ``self.preds`` evaluate to ``False``
        """
        self.otherwise_fn = otherwise_fn
        self._branch_probs = _setup_probs((*self.branch_fns, self.otherwise_fn))
        return self

    @property
    def false_fn(self):
        """callable: the function to apply if all ``self.preds`` evaluate to ``False``.

        Alias for ``otherwise_fn``.
        """
        # used for matching naming with the catalyst version of this class
        return self.otherwise_fn

    @property
    def true_fn(self):
        """callable: the function to apply if all ``self.condition`` evaluate to ``True``"""
        return self.branch_fns[0]

    @property
    def condition(self):
        """bool: the condition that determines if ``self.true_fn`` is applied"""
        return self.preds[0]

    @property
    def elifs(self):
        """(List(Tuple(bool, callable))): a list of (bool, elif_fn) clauses"""
        return list(zip(self.preds[1:], self.branch_fns[1:], strict=True))

    def __call_capture_disabled(self, *args, **kwargs):
        # dequeue operators passed to args
        leaves, _ = qp.pytrees.flatten((args, kwargs), lambda obj: isinstance(obj, Operator))
        for l in leaves:
            if isinstance(l, Operator):
                qp.QueuingManager.remove(l)

        # python fallback
        for pred, branch_fn in zip(self.preds, self.branch_fns, strict=True):
            if pred:
                return branch_fn(*args, **kwargs)
        if self.otherwise_fn:
            return self.otherwise_fn(*args, **kwargs)
        return None

    def __call_capture_enabled(self, *args, **kwargs):

        # consts go after the len(branches) conditions
        end_const_ind = len(self.branch_fns)
        conditions = []
        jaxpr_branches = []
        consts = []
        consts_slices = []

        abstracted_axes, abstract_shapes = qp.capture.determine_abstracted_axes(args)
        for i, _fn in enumerate(self.branch_fns + [self.otherwise_fn]):
            # otherwise_fn does not have a pred
            is_otherwise = i == len(self.preds)

            # NOTE: Prevent quantum operators from being returned as data from branches
            fn = _format_and_validate_branch_fn(_fn) if _fn is not None else None

            if i == 0:
                flat_true_fn = FlatFn(fn)
                fn = flat_true_fn
            if not is_otherwise:
                pred = self.preds[i]
                if (pred_shape := math.shape(pred)) != ():
                    raise ValueError(f"Condition predicate must be a scalar. Got {pred_shape}.")
                if getattr(pred, "dtype", None) != jax.numpy.bool:
                    pred = jax.numpy.bool(pred)
                conditions.append(pred)
            if fn is None:
                fn = _empty_return_fn
            f = fn if isinstance(fn, FlatFn) else FlatFn(fn)
            if jax.config.jax_dynamic_shapes:
                f = _add_abstract_shapes(f)
            jaxpr = jax.make_jaxpr(f, abstracted_axes=abstracted_axes)(*args, **kwargs)
            jaxpr_branches.append(jaxpr.jaxpr)
            consts_slices.append(slice(end_const_ind, end_const_ind + len(jaxpr.consts)))
            consts += jaxpr.consts
            end_const_ind += len(jaxpr.consts)

        _validate_jaxpr_returns(jaxpr_branches, self.otherwise_fn)
        flat_args, _ = jax.tree_util.tree_flatten((args, kwargs))
        results = cond_prim.bind(
            *conditions,
            *consts,
            *abstract_shapes,
            *flat_args,
            jaxpr_branches=jaxpr_branches,
            consts_slices=consts_slices,
            args_slice=slice(end_const_ind, None),
            estimated_probabilities=self._branch_probs,
        )
        assert flat_true_fn.out_tree is not None, "out_tree of flat_true_fn should exist"
        results = results[-flat_true_fn.out_tree.num_leaves :]
        return jax.tree_util.tree_unflatten(flat_true_fn.out_tree, results)

    def __call__(self, *args, **kwargs):
        if capture_enabled() and any(math.is_tracer(p) for p in self.preds):
            return self.__call_capture_enabled(*args, **kwargs)

        return self.__call_capture_disabled(*args, **kwargs)


def _is_operator(op):
    return isinstance(op, Operator) or (
        math.is_tracer(op) and isinstance(op.aval, AbstractOperator)
    )


def _capture_dispatch(condition, true_fn, false_fn, elifs):
    if (
        len(elifs) == 2
        and not isinstance(elifs[0], (tuple, list))
        and isinstance(elifs[1], (Callable, Operator))
    ):
        # elifs = (elif_condition, elif_function)
        elifs = (elifs,)

    if isinstance(true_fn, Operator):
        return _handle_op_inputs(condition, true_fn, false_fn, elifs)

    if math.is_tracer(true_fn) and isinstance(true_fn.aval, AbstractOperator):
        raise ValueError("Operator1 instances cannot be provided as true_fn to pennylane2.cond.")

    if _is_operator(false_fn):
        raise ValueError(
            f"Cannot provide an Operator as false_fn if true_fn is a callable. Got {false_fn}"
        )

    for _, elif_fn in elifs:
        if _is_operator(elif_fn):
            raise ValueError(
                f"Cannot provide an Operator as elif_fn if true_fn is a callable. Got {elif_fn}"
            )

    return CondCallable(condition, true_fn, false_fn, elifs)


def cond(
    condition: Union["qp.ops.MeasurementValue", bool],
    true_fn: Callable | None = None,
    false_fn: Callable | None = None,
    elifs: Sequence = (),
):
    """Quantum-compatible if-else conditionals --- condition quantum operations
    on parameters such as the results of mid-circuit qubit measurements.

    This method is restricted to simply branching on mid-circuit measurement
    results when it is not used with the :func:`~.qjit` decorator.

    When used with the :func:`~.qjit` decorator, this function allows for general
    if-elif-else constructs. All ``true_fn``, ``false_fn`` and ``elifs`` branches
    will be captured by Catalyst, the just-in-time (JIT) compiler, with the executed
    branch determined at runtime. For more details, please see :func:`catalyst.cond`.

    .. note::

        With the Python interpreter, support for :func:`~.cond`
        is device-dependent. If a device doesn't
        support mid-circuit measurements natively, then the QNode will
        apply the :func:`defer_measurements` transform.

    .. note::

        When used with :func:`~.qjit`, this function only supports
        the Catalyst compiler. See :func:`catalyst.cond` for more details.

        Please see the Catalyst :doc:`quickstart guide <catalyst:dev/quick_start>`,
        as well as the :doc:`sharp bits </introduction/sharp_bits>`.

    .. note::

        When used with :func:`.pennylane2.capture.enabled`, this function allows for general
        if-elif-else constructs. As with the JIT mode, all branches are captured,
        with the executed branch determined at runtime.

        Each branch can receive arguments, but the arguments must be JAX-compatible.
        If a branch returns one or more variables, every other branch must return the same abstract values.

    Args:
        condition (Union[qp.ops.MeasurementValue, bool]): a conditional expression that may involve a mid-circuit
           measurement value (see :func:`.pennylane2.measure`).
        true_fn (callable): The quantum function or PennyLane operation to
            apply if ``condition`` is ``True``
        false_fn (callable): The quantum function or PennyLane operation to
            apply if ``condition`` is ``False``
        elifs (Sequence(Tuple(bool, callable))): A sequence of (bool, elif_fn) clauses. Can only
            be used when decorated by :func:`~.qjit` or if the condition is not
            a mid-circuit measurement.

    Returns:
        function: A new function that applies the conditional equivalent of ``true_fn``. The returned
        function takes the same input arguments as ``true_fn``.

    **Example**

    .. code-block:: python

        dev = qp.device("default.qubit", wires=3)

        @qp.qnode(dev)
        def qnode(x, y):
            qp.Hadamard(0)
            m_0 = qp.measure(0)
            qp.cond(m_0, qp.RY)(x, wires=1)

            qp.Hadamard(2)
            qp.RY(-np.pi/2, wires=[2])
            m_1 = qp.measure(2)
            qp.cond(m_1 == 0, qp.RX)(y, wires=1)
            return qp.expval(qp.Z(1))

    >>> first_par = np.array(0.3)
    >>> sec_par = np.array(1.23)
    >>> qnode(first_par, sec_par)
    np.float64(0.32...)

    .. note::

        If the first argument of ``cond`` is a measurement value (e.g., ``m_0``
        in ``qp.cond(m_0, qp.RY)``), then ``m_0 == 1`` is considered
        internally.

    .. warning::

        Expressions with boolean logic flow using operators like ``and``,
        ``or`` and ``not`` are not supported as the ``condition`` argument.

        While such statements may not result in errors, they may result in
        incorrect behaviour.

    In just-in-time (JIT) mode using the :func:`~.qjit` decorator,

    .. code-block:: python

        dev = qp.device("lightning.qubit", wires=1)

        @qp.qjit
        @qp.qnode(dev)
        def circuit(x: float):
            def ansatz_true():
                qp.RX(x, wires=0)

            def ansatz_false():
                qp.RY(x, wires=0)

            qp.cond(x > 1.4, ansatz_true, ansatz_false)()

            return qp.expval(qp.Z(0))

        ansatz_true = circuit(1.4)
        ansatz_false = circuit(1.6)

    >>> jnp.allclose(ansatz_true, jnp.cos(1.4))
    Array(True, dtype=bool)
    >>> jnp.allclose(ansatz_false, jnp.cos(1.6))
    Array(True, dtype=bool)

    Additional 'else-if' clauses can also be included via the ``elif`` argument:

    .. code-block:: python

        @qp.qjit
        @qp.qnode(dev)
        def circuit(x):

            def true_fn():
                qp.RX(x, wires=0)

            def elif_fn():
                qp.RY(x, wires=0)

            def false_fn():
                qp.RX(x ** 2, wires=0)

            qp.cond(x > 2.7, true_fn, false_fn, ((x > 1.4, elif_fn),))()
            return qp.expval(qp.Z(0))

    >>> circuit(1.2)
    Array(0.13042371, dtype=float64)

    .. note::

        If the above syntax is used with a ``QNode`` that is not decorated with
        :func:`~pennylane2.qjit` and none of the predicates contain mid-circuit measurements,
        ``qp.cond`` will fall back to using native Python ``if``-``elif``-``else`` blocks.

    .. details::
        :title: Usage Details

        **Conditional quantum functions**

        The ``cond`` transform allows conditioning quantum functions too:

        .. code-block:: python

            dev = qp.device("default.qubit")

            def qfunc(par, wires):
                qp.Hadamard(wires[0])
                qp.RY(par, wires[0])

            @qp.qnode(dev)
            def qnode(x):
                qp.Hadamard(0)
                m_0 = qp.measure(0)
                qp.cond(m_0, qfunc)(x, wires=[1])
                return qp.expval(qp.Z(1))

        >>> par = np.array(0.3)
        >>> qnode(par)
        np.float64(0.35...)

        **Postprocessing multiple measurements into a condition**

        The Boolean condition for ``cond`` may consist of arithmetic expressions
        of one or multiple mid-circuit measurements:

        .. code-block:: python

            def cond_fn(mcms):
                first_term = np.prod(mcms)
                second_term = (2 ** np.arange(len(mcms))) @ mcms
                return (1 - first_term) * (second_term > 3)

            @qp.qnode(dev)
            def qnode(x):
                ...
                mcms = [qp.measure(w) for w in range(4)]
                qp.cond(cond_fn(mcms), qp.RX)(x, wires=4)
                ...
                return qp.expval(qp.Z(1))

        **Passing two quantum functions**

        In the qubit model, single-qubit measurements may result in one of two
        outcomes. Such measurement outcomes may then be used to create
        conditional expressions.

        According to the truth value of the conditional expression passed to
        ``cond``, the transform can apply a quantum function in both the
        ``True`` and ``False`` case:

        .. code-block:: python

            dev = qp.device("lightning.qubit", wires=2)

            def qfunc1(x, wires):
                qp.Hadamard(wires[0])
                qp.RY(x, wires[0])

            def qfunc2(x, wires):
                qp.Hadamard(wires[0])
                qp.RZ(x, wires[0])

            @qp.qjit(seed=42)
            @qp.qnode(dev, shots=10000, mcm_method="one-shot")
            def qnode1(x):
                qp.Hadamard(0)
                m_0 = qp.measure(0)
                qp.cond(m_0, qfunc1, qfunc2)(x, wires=[1])
                return qp.expval(qp.Z(1))

        >>> par = np.array(0.3)
        >>> qnode1(par)
        Array(-0.148, dtype=float64)

        The previous QNode is equivalent to using ``cond`` twice, inverting the
        conditional expression in the second case using the ``~`` unary
        operator:

        .. code-block:: python

            @qp.qnode(dev)
            def qnode2(x):
                qp.Hadamard(0)
                m_0 = qp.measure(0)
                qp.cond(m_0, qfunc1)(x, wires=[1])
                qp.cond(~m_0, qfunc2)(x, wires=[1])
                return qp.expval(qp.Z(1))

        >>> qnode2(par)
        -0.14776...

        **Quantum functions with different signatures**

        It may be that the two quantum functions passed to ``qp.cond`` have
        different signatures. In such a case, ``lambda`` functions taking no
        arguments can be used with Python closure:

        .. code-block:: python

            dev = qp.device("lightning.qubit", wires=2)

            def qfunc1(x, wire):
                qp.Hadamard(wire)
                qp.RY(x, wire)

            def qfunc2(x, y, z, wire):
                qp.Hadamard(wire)
                qp.Rot(x, y, z, wire)

            @qp.qjit(seed=42)
            @qp.qnode(dev, shots=10000, mcm_method="one-shot")
            def qnode(a, x, y, z):
                qp.Hadamard(0)
                m_0 = qp.measure(0)
                qp.cond(m_0, lambda: qfunc1(a, wire=1), lambda: qfunc2(x, y, z, wire=1))()
                return qp.expval(qp.Z(1))

        >>> par = np.array(0.3)
        >>> x = np.array(1.2)
        >>> y = np.array(1.1)
        >>> z = np.array(0.3)
        >>> qnode(par, x, y, z)
        Array(-0.311, dtype=float64)

        **Resource Profiling and Compiler Hints:**

        When used with resource profiling with :func:`~.analyze` and qjit, resources will be reported
        as a maximum across all possible branches by default. For example:

        .. code-block:: python

            dev = qp.device("lightning.qubit", wires=1)

            @qp.qjit
            @qp.qnode(dev)
            def circuit(m1, m2):

                def true_fn():
                    for _ in range(10):
                        qp.X(0)

                def false_fn():
                    for _ in range(10):
                        qp.Y(0)

                def elif_fn():
                    for _ in range(10):
                        qp.X(0)
                        qp.Z(0)

                qp.cond(m1, true_fn, false_fn, elifs=(m2, elif_fn))()

                return qp.expval(qp.Z(0))

        >>> print(qp.analyze(circuit)(True, True).resources)
        Quantum operations:
        - Total: 30
          - PauliX: 10
          - PauliY: 10
          - PauliZ: 10
        Measurement processes:
        - expval(PauliZ): 1
        Circuit Depth: Not computed

        The count for each operator is the largest encountered across all three branches. To prevent this overcounting,
        :func:`~.hint` can indicate the probabibility each branch will be hit, leading to a weighted average instead.

        .. code-block:: python

            dev = qp.device("lightning.qubit", wires=1)

            @qp.qjit
            @qp.qnode(dev)
            def circuit(m1, m2):

                @qp.hint({"branch-prob": 0.4})
                def true_fn():
                    for _ in range(10):
                        qp.X(0)

                @qp.hint({"branch-prob": 0.4})
                def false_fn():
                    for _ in range(10):
                        qp.Y(0)

                def elif_fn():
                    for _ in range(10):
                        qp.X(0)
                        qp.Z(0)

                qp.cond(m1, true_fn, false_fn, elifs=(m2, elif_fn))()

                return qp.expval(qp.Z(0))

        >>> print(qp.analyze(circuit)(True, True).resources)
        Quantum operations:
        - Total: 12
          - PauliX: 6
          - PauliY: 4
          - PauliZ: 2
        Measurement processes:
        - expval(PauliZ): 1
        Circuit Depth: Not computed

        Due to the presence of a compiler hint, the resources are now weighted by the branch probabilities.
        Unhinted branches, like ``elif_fn``, have the remaining probability equally distributed amoung them.
        In this case, the ``elif_fn`` gets a ``0.2`` probability. The 6 ``PauliX`` gates come from ``0.4``
        of the ``true_fn`` resources and ``0.2`` of the ``elif_fn`` resources.

    """

    if active_jit := compiler.active_compiler():
        available_eps = compiler.AvailableCompilers.names_entrypoints
        ops_loader = available_eps[active_jit]["ops"].load()

        if true_fn is None:
            return ops_loader.cond(condition)

        cond_func = ops_loader.cond(condition)(_drop_operator_return(true_fn))

        # Optional 'elif' branches
        for cond_val, elif_fn in elifs:
            cond_func.else_if(cond_val)(_drop_operator_return(elif_fn))

        # Optional 'else' branch
        if false_fn:
            cond_func.otherwise(_drop_operator_return(false_fn))

        return cond_func

    if not isinstance(condition, qp.ops.MeasurementValue):
        # The condition is not a mid-circuit measurement. This will also work
        # when the condition is a mid-circuit measurement but qp.capture.enabled()
        if true_fn is None:
            return lambda fn: CondCallable(condition, fn)

        return _capture_dispatch(condition, true_fn, false_fn, elifs)

    if true_fn is None:
        raise TypeError(
            "cond missing 1 required positional argument: 'true_fn'.\n"
            "Note that if the conditional includes a mid-circuit measurement, "
            "qp.cond cannot be used as a decorator.\n"
            "Instead, please use the form qp.cond(condition, true_fn, false_fn)."
        )

    if elifs:
        raise ConditionalTransformError(
            "'elif' branches are not supported when not using @qjit and with qp.capture.disabled()\n"
            "if the conditional includes mid-circuit measurements."
        )

    if callable(true_fn):
        # We assume that the callable is an operation or a quantum function
        with_meas_err = (
            "Only quantum functions that contain no measurements can be applied conditionally."
        )

        @wraps(true_fn)
        def wrapper(*args, **kwargs):
            # We assume that the callable is a quantum function

            recorded_ops = [a for a in args if isinstance(a, Operator)] + [
                k for k in kwargs.values() if isinstance(k, Operator)
            ]

            # This will dequeue all operators passed in as arguments to the qfunc that is
            # being conditioned. These are queued incorrectly due to be fully constructed
            # before the wrapper function is called.
            if recorded_ops and QueuingManager.recording():
                for op in recorded_ops:
                    QueuingManager.remove(op)

            # 1. Apply true_fn conditionally
            qscript = qp.tape.make_qscript(true_fn)(*args, **kwargs)

            if qscript.measurements:
                raise ConditionalTransformError(with_meas_err)

            for op in qscript.operations:
                if isinstance(op, (qp.ops.MidMeasure, qp.ops.PauliMeasure)):
                    raise ConditionalTransformError(with_meas_err)
                Conditional(condition, op)

            if false_fn is not None:
                # 2. Apply false_fn conditionally
                else_qscript = qp.tape.make_qscript(false_fn)(*args, **kwargs)

                if else_qscript.measurements:
                    raise ConditionalTransformError(with_meas_err)

                inverted_condition = ~condition

                for op in else_qscript.operations:
                    if isinstance(op, (qp.ops.MidMeasure, qp.ops.PauliMeasure)):
                        raise ConditionalTransformError(with_meas_err)
                    Conditional(inverted_condition, op)

    else:
        raise ConditionalTransformError(
            "Only operations and quantum functions with no measurements can be applied conditionally."
        )

    return wrapper


def _aval_mismatch_error(branch_type, branch_index, i, outval, expected_outval):
    raise ValueError(
        f"Mismatch in output abstract values in {branch_type} branch "
        f"#{branch_index} at position {i}: "
        f"{outval} vs {expected_outval}."
    )


def _validate_abstract_values(
    outvals: list, expected_outvals: list, branch_type: str, branch_index: int
) -> None:
    """Ensure the collected abstract values match the expected ones."""

    if len(outvals) != len(expected_outvals):
        msg = (
            f"Mismatch in number of output variables in {branch_type} branch"
            f" #{branch_index}: {len(outvals)} vs {len(expected_outvals)} "
            f" for {outvals} and {expected_outvals}"
        )
        if jax.config.jax_dynamic_shapes:  # pragma: no cover
            msg += "\n This may be due to different sized shapes when dynamic shapes are enabled."
        raise ValueError(msg)

    for i, (outval, expected_outval) in enumerate(zip(outvals, expected_outvals, strict=True)):
        if jax.config.jax_dynamic_shapes:
            # we need to be a bit more manual with the comparison.
            if type(outval) != type(expected_outval):  # pragma: no cover
                _aval_mismatch_error(branch_type, branch_index, i, outval, expected_outval)
            if getattr(outval, "dtype", None) != getattr(
                expected_outval, "dtype", None
            ):  # pragma: no cover
                _aval_mismatch_error(branch_type, branch_index, i, outval, expected_outval)

            shape1 = getattr(outval, "shape", ())
            shape2 = getattr(expected_outval, "shape", ())
            for s1, s2 in zip(shape1, shape2, strict=True):  # pragma: no cover
                if isinstance(s1, jax.extend.core.Var) != isinstance(s2, jax.extend.core.Var):
                    _aval_mismatch_error(branch_type, branch_index, i, outval, expected_outval)
                elif isinstance(s1, int) and s1 != s2:
                    _aval_mismatch_error(branch_type, branch_index, i, outval, expected_outval)

        elif outval != expected_outval:
            _aval_mismatch_error(branch_type, branch_index, i, outval, expected_outval)


def _validate_jaxpr_returns(jaxpr_branches, false_fn):
    out_avals_true = [out.aval for out in jaxpr_branches[0].outvars]

    if false_fn is None and out_avals_true:
        raise ValueError(
            "The false branch must be provided if the true branch returns any variables"
        )

    for idx, jaxpr_branch in enumerate(jaxpr_branches[1:], start=1):
        out_avals_branch = [out.aval for out in jaxpr_branch.outvars]
        branch_type = "elif" if idx < len(jaxpr_branches) - 1 else "false"
        _validate_abstract_values(out_avals_branch, out_avals_true, branch_type, idx - 1)


cond_prim = QpPrimitive("cond")
cond_prim.multiple_results = True
cond_prim.prim_type = "higher_order"

register_custom_staging_rule(cond_prim, lambda params: params["jaxpr_branches"][0])


@cond_prim.def_abstract_eval
def _cond_abstract_eval(*_, jaxpr_branches, **__):
    return [out.aval for out in jaxpr_branches[0].outvars]


@cond_prim.def_impl
# pylint: disable-next=unused-argument
def _cond_impl(*all_args, jaxpr_branches, consts_slices, args_slice, estimated_probabilities):
    args_slice = slice(*args_slice)
    consts_slices = [slice(*s) for s in consts_slices]

    n_branches = len(jaxpr_branches)
    conditions = all_args[: n_branches - 1]
    args = all_args[args_slice]

    # Find predicates that use mid-circuit measurements.
    mcm_conditions = tuple(pred for pred in conditions if isinstance(pred, qp.ops.MeasurementValue))
    if len(mcm_conditions) != 0:
        if len(mcm_conditions) != len(conditions):
            raise ConditionalTransformError(
                "Cannot use qp.cond with a combination of mid-circuit measurements "
                "and other classical conditions as predicates."
            )
        conditions = qp.measurements.get_mcm_predicates(mcm_conditions)
    else:
        conditions = (*conditions, True)

    for pred, jaxpr, const_slice in zip(conditions, jaxpr_branches, consts_slices, strict=True):
        consts = all_args[const_slice]
        if isinstance(pred, qp.ops.MeasurementValue):
            with qp.queuing.AnnotatedQueue() as q:
                out = qp.capture.eval_jaxpr(jaxpr, consts, *args)
            if len(out) != 0:
                raise ConditionalTransformError(
                    "Only quantum functions without return values can be applied "
                    "conditionally with mid-circuit measurement predicates."
                )
            for wrapped_op in q:
                Conditional(pred, wrapped_op.obj)
        elif pred:
            return qp.capture.eval_jaxpr(jaxpr, consts, *args)

    return ()
