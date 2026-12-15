# Copyright 2025 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""For loop."""

import logging
import warnings
from decimal import Decimal
from typing import Any, Literal

import jax

from pennylane2 import capture, math
from pennylane2.capture import FlatFn, HintedCallable, apply_hint
from pennylane2.capture.custom_primitives import QpPrimitive
from pennylane2.capture.dynamic_shapes import register_custom_staging_rule
from pennylane2.capture.hint import get_hints, process_hints
from pennylane2.compiler.compiler import AvailableCompilers, active_compiler
from pennylane2.exceptions import CaptureWarning

from ._loop_abstract_axes import (
    add_abstract_shapes,
    get_dummy_arg,
    handle_jaxpr_error,
    loop_determine_abstracted_axes,
    promote_consts_to_inputs,
    validate_no_resizing_returns,
)

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


def _reverse_iterator(f, start, step):
    """Produces a new f with positive steps."""

    def new_f(*args):
        new_i = start + step * args[0]
        inputs = args[1:]
        return f(new_i, *inputs)

    return new_f


def _is_reverse_iteration(start, stop, step):
    # without the int() call, when we have a jnp array with a single int
    # in it (jnp.array(1)), performing a comparison will produce a tracer
    if not math.is_tracer(step):
        return int(step) < 0
    return not math.is_tracer(start) and not math.is_tracer(stop) and int(stop) < int(start)


def for_loop(
    start, stop=None, step=1, *, allow_array_resizing: Literal["auto", True, False] = "auto"
):
    """for_loop([start, ]stop[, step])
    A :func:`~.qjit` compatible for-loop for PennyLane programs. When
    used without :func:`~.qjit`, this function will fall back to a standard
    Python for loop.

    This decorator provides a functional version of the traditional
    for-loop, similar to `jax.cond.fori_loop <https://jax.readthedocs.io/en/latest/_autosummary/jax.lax.fori_loop.html>`__.
    That is, any variables that are modified across iterations need to be provided
    as inputs/outputs to the loop body function:

    - Input arguments contain the value of a variable at the start of an
      iteration.

    - output arguments contain the value at the end of the iteration. The
      outputs are then fed back as inputs to the next iteration.

    The final iteration values are also returned from the transformed
    function.

    The semantics of ``for_loop`` are given by the following Python pseudo-code:

    .. code-block:: python

        def for_loop(start, stop, step, loop_fn, *args):
            for i in range(start, stop, step):
                args = loop_fn(i, *args)
            return args

    Unlike ``jax.cond.fori_loop``, the step can be negative if it is known at tracing time
    (i.e., constant). If a non-constant negative step is used, the loop will produce no iterations.

    .. note::

        This function can be used in the following different ways:

        1. ``for_loop(stop)``:  Values are generated within the interval ``[0, stop)``
        2. ``for_loop(start, stop)``: Values are generated within the interval ``[start, stop)``
        3. ``for_loop(start, stop, step)``: Values are generated within the interval ``[start, stop)``,
           with spacing between the values given by ``step``

    Args:
        start (int, optional): starting value of the iteration index.
            The default start value is ``0``
        stop (int): upper bound of the iteration index
        step (int, optional): increment applied to the iteration index at the end of
            each iteration. The default step size is ``1``

    Keyword Args:
        allow_array_resizing (Literal["auto", True, False]): How to handle arrays
            with dynamic shapes that change between iterations

    Returns:
        Callable[[int, ...], ...]: A wrapper around the loop body function.
        Note that the loop body function must always have the iteration index as its first
        argument, which can be used arbitrarily inside the loop body. As the value of the index
        across iterations is handled automatically by the provided loop bounds, it must not be
        returned from the function.

    .. seealso:: :func:`~.while_loop`, :func:`~.qjit`

    **Example**

    .. code-block:: python

        import jax.numpy as jnp

        dev = qp.device("lightning.qubit", wires=1)

        @qp.qnode(dev)
        def circuit(n: int, x: float):

            @qp.for_loop(0, n, 1)
            def loop_rx(i, x):
                # perform some work and update (some of) the arguments
                qp.RX(x, wires=0)

                # update the value of x for the next iteration
                return jnp.sin(x)

            # apply the for loop
            final_x = loop_rx(x)

            return qp.expval(qp.Z(0))

    >>> circuit(7, 1.6)
    Array(0.979...)

    ``for_loop`` is also :func:`~.qjit` compatible; when used with the
    :func:`~.qjit` decorator, the for loop will not be unrolled, and instead
    will be captured as-is during compilation and executed during runtime:

    >>> qp.qjit(circuit)(7, 1.6)
    Array(0.979..., dtype=float64)

    .. note::

        Please see the Catalyst :doc:`quickstart guide <catalyst:dev/quick_start>`,
        as well as the :doc:`sharp bits and debugging tips <catalyst:dev/sharp_bits>`
        page for an overview of using quantum just-in-time compilation.

    .. details::
        :title: Usage Details

        **Compiler hints and Resource Profiling:**

        When running resource analysis on a qjit workflow, loops may appear symbolically. Calling :func:`~.analyze` on the ``circuit`` above, we get

        >>> s = qp.analyze(qp.qjit(circuit))(3, 0.5)
        >>> print(s.resources)
        Symbolic Variables: a
        Quantum operations:
        - Total: a
          - RX: a
        Measurement processes:
        - expval(PauliZ): 1
        Circuit Depth: Not computed

        To resolve symbolic expressions directly, :func:`~.hint` can be used to indicate the likely number of iterations
        on the loop:

        .. code-block:: python

            import jax.numpy as jnp

            dev = qp.device("lightning.qubit", wires=1)

            @qp.qnode(dev)
            def circuit(n: int, x: float):

                @qp.hint({"num-iters": 10})
                @qp.for_loop(0, n, 1)
                def loop_rx(i, x):
                    # perform some work and update (some of) the arguments
                    qp.RX(x, wires=0)

                    # update the value of x for the next iteration
                    return jnp.sin(x)

                # apply the for loop
                final_x = loop_rx(x)

                return qp.expval(qp.Z(0))

        >>> print(qp.analyze(qp.qjit(circuit))(3, 0.5).resources)
        Quantum operations:
        - Total: 10
          - RX: 10
        Measurement processes:
        - expval(PauliZ): 1
        Circuit Depth: Not computed

        See :func:`~.hint` for accepted iteration estimates, fractional-count rounding,
        and limitations when an inner loop depends on the outer loop's index.

        **Dynamic Shapes Support:**

        .. note::

            The following examples may yield different outputs depending on how the
            workflow function is executed. After defining a ``workflow`` below, call
            ``workflow(2)`` to run it directly. Alternatively, trace it with
            ``jaxpr = jax.make_jaxpr(workflow)(2)`` to capture the abstract computational
            graph and shapes, then evaluate it with
            ``qp.capture.eval_jaxpr(jaxpr.jaxpr, jaxpr.consts, 2)``.

        The following discussion applies to :func:`~.qjit`
        with Catalyst.
        See the ``capture`` module for more information.

        A dynamically shaped array is an array whose shape depends on an abstract value. This is
        an experimental jax mode that can be turned on with:

        >>> import jax
        >>> import jax.numpy as jnp
        >>> jax.config.update("jax_dynamic_shapes", True)
        >>> qp.capture.enable()

        ``allow_array_resizing="auto"`` will try and choose between the following two possible modes.
        If the needed mode is ``allow_array_resizing=True``, then this will require re-capturing
        the loop, potentially taking more time.

        When working with dynamic shapes in a ``for_loop``, we have two possible
        options. ``allow_array_resizing=True`` treats every dynamic dimension as independent.

        .. code-block:: python

            @qp.for_loop(3, allow_array_resizing=True)
            def f(i, x, y):
                return jnp.hstack([x, y]), 2*y

            def workflow(i0):
                x0, y0 = jnp.ones(i0), jnp.ones(i0)
                return f(x0, y0)


        Even though ``x`` and ``y`` are initialized with the same shape, the shapes no longer match
        after one iteration. In this circumstance, ``x`` and ``y`` can no longer be combined
        with operations like ``x * y``, as they do not have matching shapes.

        With ``allow_array_resizing=False``, anything that starts with the same dynamic dimension
        must keep the same shape pattern throughout the loop.

        .. code-block:: python

            @qp.for_loop(3, allow_array_resizing=False)
            def f(i, x, y):
                return x * y, 2*y

            def workflow(i0):
                x0 = jnp.ones(i0)
                y0 = jnp.ones(i0)
                return f(x0, y0)


        Note that with ``allow_array_resizing=False``, all arrays can still be resized together, as
        long as the pattern still matches. For example, here both ``x`` and ``y`` start with the
        same shape, and keep the same shape as each other for each iteration.

        .. code-block:: python

            @qp.for_loop(3, allow_array_resizing=False)
            def f(i, x, y):
                x = jnp.hstack([x, y])
                return x, 2*x

            def workflow(i0):
                x0 = jnp.ones(i0)
                y0 = jnp.ones(i0)
                return f(x0, y0)

        Note that new dynamic dimensions cannot yet be created inside a loop.  Only things
        that already have a dynamic dimension can have that dynamic dimension change.
        For example, this is **not** a viable ``for_loop``, as ``x`` is initialized
        with an array with a concrete size. Note that while this example does not currently
        error out, similar code will likely cause XLA lowering errors.

        .. code-block:: python

            def w():
                @qp.for_loop(3)
                def f(i, x):
                    return jax.numpy.append(x, i)

                return f(jnp.array([]))


    """
    if stop is None:
        start, stop = 0, start

    # if there is no active compiler, simply interpret the for loop
    # via the Python interpreter.
    def _decorator(body_fn):
        """Transform that will call the input ``body_fn`` within a for loop defined by the closure variables start, stop, and step.

        Args:
            body_fn (Callable): The function called within the for loop. Note that the loop body
                function must always have the iteration index as its first
                argument, which can be used arbitrarily inside the loop body. As the value of the index
                across iterations is handled automatically by the provided loop bounds, it must not be
                returned from the function.

        Closure Variables:
            start (int): starting value of the iteration index
            stop (int): (exclusive) upper bound of the iteration index
            step (int): increment applied to the iteration index at the end of each iteration
            allow_array_resizing (Literal["auto", True, False])

        Returns:
            Callable: a callable with the same signature as ``body_fn``
        """
        num_iters_hint = get_hints(body_fn, {"num-iters"}).get("num-iters", None)
        if isinstance(body_fn, HintedCallable):
            body_fn = body_fn.f

        return ForLoopCallable(
            start,
            stop,
            step,
            body_fn,
            allow_array_resizing=allow_array_resizing,
            num_iters_hint=num_iters_hint,
        )

    return _decorator


for_loop_prim = QpPrimitive("for_loop")
for_loop_prim.multiple_results = True
for_loop_prim.prim_type = "higher_order"


def _for_loop_setup_env(tracers, params):
    # slice out start, stop, step
    tracers = tracers[3:]
    # tracers now (*consts, *abstract_shapes, *args)
    tracer_consts = tracers[slice(*params["consts_slice"])]
    abstract_shapes_slice = slice(*params["abstract_shapes_slice"])
    tracer_abstract_shapes = tracers[abstract_shapes_slice]
    args_slice = slice(*params["args_slice"])
    tracer_args = tracers[args_slice]

    # invars now (*abstract_shapes, i, *args)
    var_consts = params["jaxpr_body_fn"].constvars
    jaxpr_invars = params["jaxpr_body_fn"].invars

    num_abstract_shapes = abstract_shapes_slice.stop - abstract_shapes_slice.start
    invars_abstract_shapes = jaxpr_invars[:num_abstract_shapes]
    # skip index
    invars_args = jaxpr_invars[num_abstract_shapes + 1 :]

    env = dict(zip(invars_abstract_shapes, tracer_abstract_shapes, strict=True))
    env.update(dict(zip(invars_args, tracer_args, strict=True)))
    env.update(dict(zip(var_consts, tracer_consts, strict=True)))
    return env


register_custom_staging_rule(
    for_loop_prim,
    get_jaxpr_from_params=lambda params: params["jaxpr_body_fn"],
    setup_env=_for_loop_setup_env,
)


@for_loop_prim.def_impl
def _for_loop_impl(  # pylint: disable=too-many-arguments,unused-argument
    start,
    stop,
    step,
    *args,
    jaxpr_body_fn,
    consts_slice,
    args_slice,
    abstract_shapes_slice,
    estimated_iterations,
):
    # Convert tuples back to slices (tuples are used for JAX 0.7.1 hashability)
    consts_slice = slice(*consts_slice)
    args_slice = slice(*args_slice)
    abstract_shapes_slice = slice(*abstract_shapes_slice)

    consts = args[consts_slice]
    init_state = args[args_slice]
    abstract_shapes = args[abstract_shapes_slice]

    # in case start >= stop, return the initial state
    fn_res = init_state

    for i in range(start, stop, step):
        fn_res = capture.eval_jaxpr(jaxpr_body_fn, consts, *abstract_shapes, i, *fn_res)

    return fn_res


@for_loop_prim.def_abstract_eval
# pylint: disable-next=unused-argument
def _for_loop_abstract_eval(start, stop, step, *args, args_slice, abstract_shapes_slice, **_):
    args_slice = slice(*args_slice)
    abstract_shapes_slice = slice(*abstract_shapes_slice)
    return args[abstract_shapes_slice] + args[args_slice]


class ForLoopCallable:  # pylint: disable=too-few-public-methods
    """Base class to represent a for loop. This class
    when called with an initial state will execute the while
    loop via the Python interpreter.

    Args:
        start (int): starting value of the iteration index
        stop (int): (exclusive) upper bound of the iteration index
        step (int): increment applied to the iteration index at the end of each iteration
        body_fn (Callable): The function called within the for loop. Note that the loop body
            function must always have the iteration index as its first
            argument, which can be used arbitrarily inside the loop body. As the value of the index
            across iterations is handled automatically by the provided loop bounds, it must not be
            returned from the function.

    Keyword Args:
        allow_array_resizing (Literal["auto", True, False]): How to handle arrays
            with dynamic shapes that change between iterations

    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        start,
        stop,
        step,
        body_fn,
        *,
        allow_array_resizing: Literal["auto", True, False] = "auto",
        num_iters_hint: int | float | None = None,
    ):
        if num_iters_hint is not None and not Decimal(num_iters_hint).is_finite():
            raise ValueError(f"'num-iters' must be finite, but got {num_iters_hint}.")
        self.start = start
        self.stop = stop
        self.step = step
        self.body_fn = body_fn
        self.allow_array_resizing = allow_array_resizing
        self.num_iters_hint = num_iters_hint

    def _call_capture_disabled(self, *init_state):
        args = init_state
        fn_res = args if len(args) > 1 else args[0] if len(args) == 1 else None

        for i in range(self.start, self.stop, self.step):
            fn_res = self.body_fn(i, *args)
            args = fn_res if len(args) > 1 else (fn_res,) if len(args) == 1 else ()
            if len(args) == 0 and fn_res:
                raise ValueError(
                    "The for_loop function should not return anything if it only accepts the loop index."
                    f" Got output {fn_res} even though the function accepted no additional inputs."
                )

        return fn_res

    def _get_jaxpr(self, init_state, allow_array_resizing):

        f_consts_extracted, dynamic_consts = promote_consts_to_inputs(self.body_fn)

        # need in_tree to include index so flat_fn will repack args correctly
        flat_args, in_tree = jax.tree_util.tree_flatten(((0, *init_state), dynamic_consts))

        # slice out the index so shape_locations indexes from non-index args/ results
        flat_args = flat_args[1:]
        tmp_array_resizing = False if allow_array_resizing == "auto" else allow_array_resizing
        abstracted_axes, abstract_shapes, shape_locations = loop_determine_abstracted_axes(
            tuple(flat_args), allow_array_resizing=tmp_array_resizing
        )

        flat_fn = FlatFn(f_consts_extracted, in_tree=in_tree)

        if abstracted_axes:  # pragma: no cover
            new_body_fn = add_abstract_shapes(flat_fn, shape_locations)
            dummy_init_state = [get_dummy_arg(arg) for arg in flat_args]
            abstracted_axes = ({},) + abstracted_axes  # add in loop index
        else:
            new_body_fn = flat_fn
            dummy_init_state = flat_args

        if _is_reverse_iteration(self.start, self.stop, self.step):
            # MLIR does not support reverse iteration of for loops
            new_body_fn = _reverse_iterator(new_body_fn, self.start, self.step)

        try:
            jaxpr_body_fn = jax.make_jaxpr(new_body_fn, abstracted_axes=abstracted_axes)(
                0, *dummy_init_state
            )
        except ValueError as e:  # pragma: no cover
            handle_jaxpr_error(e, (self.body_fn,), self.allow_array_resizing, "for_loop")

        error_msg = validate_no_resizing_returns(jaxpr_body_fn.jaxpr, shape_locations, "for_loop")
        if error_msg:  # pragma: no cover
            if allow_array_resizing == "auto":
                # didn't work, so try with array resizing.
                return self._get_jaxpr(init_state, allow_array_resizing=True)
            raise ValueError(error_msg)

        assert flat_fn.out_tree
        return jaxpr_body_fn, abstract_shapes, flat_args, flat_fn.out_tree

    def _call_capture_enabled(self, *init_state):

        try:
            jaxpr_body_fn, abstract_shapes, flat_args, out_tree = self._get_jaxpr(
                init_state, allow_array_resizing=self.allow_array_resizing
            )
        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.exception(e, exc_info=True)
            warnings.warn(
                (
                    "Structured capture of qp.for_loop failed with error:"
                    f"\n\n{e}.\n\nFull error logged at exception level. "
                    "Use qp.logging.enable_logging() to view."
                    "\nFalling back to unrolled Python for loop."
                ),
                CaptureWarning,
            )
            return self._call_capture_disabled(*init_state)

        # don't fallback with this error, as will get similar error
        if (ni := len(jaxpr_body_fn.in_avals)) != ((no := len(jaxpr_body_fn.out_avals)) + 1):
            raise ValueError(
                "The number of inputs must be one greater than the number of"
                " outputs for the for_loop function. The additional input "
                f"is the loop index. Got num_inputs {ni} and num_outputs {no}."
            )

        consts_slice = slice(0, len(jaxpr_body_fn.consts))
        abstract_shapes_slice = slice(consts_slice.stop, consts_slice.stop + len(abstract_shapes))
        args_slice = slice(abstract_shapes_slice.stop, None)

        if _is_reverse_iteration(self.start, self.stop, self.step):
            # mlir does not support reverse iteration of for loops
            num_iterations = math.ceil((self.stop - self.start) / self.step).astype(int)
            start, stop, step = 0, num_iterations, 1
        else:
            start, stop, step = self.start, self.stop, self.step

        results = for_loop_prim.bind(
            start,
            stop,
            step,
            *jaxpr_body_fn.consts,
            *abstract_shapes,
            *flat_args,
            jaxpr_body_fn=jaxpr_body_fn.jaxpr,
            consts_slice=consts_slice,
            args_slice=args_slice,
            abstract_shapes_slice=abstract_shapes_slice,
            estimated_iterations=self.num_iters_hint,
        )

        results = results[-out_tree.num_leaves :]
        # [0] to slice out the consts extracted by promote_consts_to_inputs
        return jax.tree_util.tree_unflatten(out_tree, results)[0]

    def __call__(self, *init_state):

        if active_jit := active_compiler():
            allow_array_resizing = (
                False if self.allow_array_resizing == "auto" else self.allow_array_resizing
            )
            compilers = AvailableCompilers.names_entrypoints
            ops_loader = compilers[active_jit]["ops"].load()
            return ops_loader.for_loop(
                self.start, self.stop, self.step, allow_array_resizing=allow_array_resizing
            )(self.body_fn)(*init_state)

        start_equals_stop = (
            isinstance(self.stop, int) and isinstance(self.start, int) and self.stop == self.start
        )

        if capture.enabled() and not start_equals_stop:
            return self._call_capture_enabled(*init_state)
        return self._call_capture_disabled(*init_state)


@apply_hint.register
def _apply_hint_to_for_loop(
    f: ForLoopCallable, hints: dict[Literal["num-iters"], Any]
) -> ForLoopCallable:
    hints = process_hints(hints, {"num-iters"})
    return ForLoopCallable(
        f.start,
        f.stop,
        f.step,
        f.body_fn,
        allow_array_resizing=f.allow_array_resizing,
        num_iters_hint=hints.get("num-iters", f.num_iters_hint),
    )
