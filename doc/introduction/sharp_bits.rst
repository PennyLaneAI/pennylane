.. _sharp_bits:

Sharp bits with PennyLane2
==========================

PennyLane2 programs are compiled with :func:`~.qjit`, which provides large speed-ups, but it also
comes with some restrictions. This page lists the ones that most often cause errors, and how to work
around them.

.. note::

    For an introduction to compiling workflows, see :doc:`/introduction/compiling_workflows`. The
    examples below assume ``import pennylane2 as qp``, ``import jax`` and
    ``import jax.numpy as jnp``.

Compile time vs. runtime
------------------------

When a :func:`~.qjit` function is first called, PennyLane2 *traces* it: it runs the Python code once
with placeholder values, called tracers, standing in for the arguments. The traced program is then
compiled, and the compiled binary is run with the real values.

Code that runs while tracing happens at *compile time*. Code in the compiled binary runs at
*runtime*. A tracer carries a type and a shape, but no value, so the Python ``print`` below runs
only on the first call, and shows a tracer rather than a number:

.. code-block:: python

    @qp.qjit
    def f(x):
        print("x =", x)
        return x ** 2

>>> f(2.0)
x = JitTracer<~float64[]>
Array(4., dtype=float64)
>>> f(3.0)
Array(9., dtype=float64)

To print values at runtime, use :func:`catalyst.debug.print`. To assert on values at runtime, use
:func:`catalyst.debug_assert`. The Python statements ``raise`` and ``assert`` are evaluated
at compile time.

.. code-block:: python

    from catalyst import debug

    @qp.qjit
    def f(x):
        debug.print("Value of x = {x}", x=x)
        return x ** 2

>>> f(2.0)
Value of x = 2.0
Array(4., dtype=float64)

:func:`~.debug_state` is not available inside :func:`~.qjit`. To inspect the state of a circuit,
return :func:`~.state` from the QNode instead.

Classical code at compile time
------------------------------

Because tracing runs Python code once, ordinary Python and NumPy code behave differently inside a
:func:`~.qjit` function:

* NumPy and SciPy functions only run at compile time, so they cannot be applied to tracers. Use
  ``jax.numpy`` for values that are only known at runtime:

  .. code-block:: python

      import numpy as np

      @qp.qjit
      def f(x):
          return np.sin(x)

  Calling ``f(0.3)`` raises a ``TracerArrayConversionError``. Replace ``np.sin`` with ``jnp.sin``.

* A global variable that is read inside a compiled function keeps the value it had when the
  function was compiled. Changing it afterwards has no effect until the function is recompiled.

* JAX arrays are immutable, so ``x[0] = 1.0`` raises a ``TypeError``. Use ``x.at[0].set(1.0)``.

Control flow
------------

Python control flow is evaluated at compile time, so it can only depend on values that are known
while tracing. For example, a Python ``if`` on a function argument fails, because the argument is a
tracer:

.. code-block:: python

    @qp.qjit
    def f(x):
        if x > 5:
            x = x / 2
        return x ** 2

>>> f(2.0)  # doctest: +SKIP
TracerBoolConversionError: Attempted boolean conversion of traced array with shape bool[]...

Additionally, a Python ``for`` loop over a fixed range won't cause errors, but its structure is
unrolled at compile time, which makes long loops expensive. A Python ``for`` loop over a range
whose bound is a function argument fails, because ``range`` needs a concrete integer:

.. code-block:: python

    @qp.qjit
    def f(n):
        total = 0.0
        for i in range(n):
            total += i
        return total

>>> f(3)  # doctest: +SKIP
TracerIntegerConversionError: The __index__() method was called on traced array with shape int64[]...

Inside a QNode, the same loop raises a ``CaptureError``:

.. code-block:: python

    @qp.qjit
    @qp.qnode(qp.device("lightning.qubit", wires=1))
    def circuit(n):
        for i in range(n):
            qp.RX(0.1, wires=0)
        return qp.expval(qp.Z(0))

>>> circuit(3)  # doctest: +SKIP
CaptureError: Autograph must be used when Python control flow is dependent on a dynamic variable (a function input)...

To preserve program structure and still have fully functional control flow, use :func:`~.cond`,
:func:`~.for_loop` and :func:`~.while_loop` instead. Here is an example using :func:`~.cond`, where
the conditional predicate is based on a function argument:

.. code-block:: python

    @qp.qjit
    def f(x):

        @qp.cond(x > 1.5)
        def branch():
            return x ** 2

        @branch.otherwise
        def otherwise():
            return 6.0

        return branch()

>>> f(1.0)
Array(6., dtype=float64)
>>> f(2.0)
Array(4., dtype=float64)

A few rules apply:

* If the ``True`` branch of :func:`~.cond` returns a value, a false branch must be provided. Both
  branches must return values of the same type, otherwise a ``ValueError`` is raised. For example,
  a branch that returns an integer and one that returns a float are not compatible, so write ``2.0``
  rather than ``2``.
* A branch should apply operators rather than return them. Returning an operator, as in
  ``qp.cond(m, lambda: qp.X(0))``, raises a ``ValueError``. Pass the operator class instead, as in
  ``qp.cond(m, qp.X)(0)``.
* Recursion is not supported, because tracing never finishes when the recursion depends on a
  tracer. Rewrite the recursive expression with :func:`~.while_loop`.

AutoGraph: Use Python control flow and preserve structure
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

By using ``@qp.qjit(autograph=True)``, PennyLane2 converts Python control flow under the hood into
the equivalent functions above. By default, ``autograph=False``. For example, the ``if`` example
above works with AutoGraph:

>>> @qp.qjit(autograph=True)
... def f(x):
...     if x > 5:
...         x = x / 2
...     return x ** 2
>>> f(2.0)
Array(4., dtype=float64)
>>> f(6.0)
Array(9., dtype=float64)

Without AutoGraph, a Python ``if`` on a function argument inside a QNode raises a ``CaptureError``
that asks for it.

For its limitations, see the :doc:`AutoGraph guide <catalyst:dev/autograph>`.

Avoiding recompilation
----------------------

A compiled function is recompiled when the *types* or *shapes* of its arguments change. A change
that promotes to the compiled type, such as an integer where a float was compiled, does not trigger
a recompile:

.. code-block:: python

    @qp.qjit
    def f(x, y):
        print("Compiling...")
        return x ** 2 + y

>>> f(0.4, 1)
Compiling...
Array(1.16, dtype=float64)
>>> f(0.2, 3)
Array(3.04, dtype=float64)
>>> f(0.15, 0.65)
Compiling...
Array(0.6725, dtype=float64)
>>> f(2, 4.65)
Array(8.65, dtype=float64)

Changing the shape of an array argument also triggers a recompile. To compile once for arrays of any
length, see :ref:`dynamic shapes <sharp_bits_dynamic_shapes>`.

To treat an argument as a compile-time constant, use ``static_argnums`` (``static_argnames`` is also
accepted, and is converted to the matching index). The function is then recompiled only when the
hash of that argument changes. In the example below, ``static_argnums=(1,)`` refers to the second
argument (zero-indexed) of the compiled function:

.. code-block:: python

    @qp.qjit(static_argnums=(1,))
    def f(x, y):
        print(f"Compiling with y={y}")
        return x + y

>>> f(0.5, 0.3)
Compiling with y=0.3
Array(0.8, dtype=float64)
>>> f(0.1, 0.3)
Array(0.4, dtype=float64)
>>> f(0.1, 0.4)
Compiling with y=0.4
Array(0.5, dtype=float64)

A static argument must be passed by position. Calling the function with it as a keyword argument
fails to compile, with either option.

To compile ahead of time, annotate the arguments with types, such as ``x: float`` or
``x: jax.core.ShapedArray((3,), jnp.float64)``. The function is then compiled when it is decorated.
Calling it with arguments that do not match the annotations triggers a recompilation, with a
warning.

>>> @qp.qjit
... def f(x: float):
...     print("Compiling...")
...     return x ** 2
Compiling...
>>> f(2.0)
Array(4., dtype=float64)

To keep the annotations but compile on the first call instead, pass
``enable_aot_compilation=False``:

>>> @qp.qjit(enable_aot_compilation=False)
... def g(x: float):
...     print("Compiling...")
...     return x ** 2
>>> g(2.0)
Compiling...
Array(4., dtype=float64)

A function with static arguments is never compiled ahead of time, because the values of the static
arguments are needed to compile it.

Function and operator arguments
-------------------------------

Compiled functions, and the arguments of operators inside them, must be
`pytrees <https://docs.jax.dev/en/latest/pytrees.html>`__ whose leaves are JAX-compatible:
``jax.numpy`` arrays, NumPy arrays, Booleans, integers, floats, and complex numbers.

Strings and Python lists are not valid leaves. For example, a string cannot be returned from a
compiled function, and a list cannot be passed to :class:`~.QubitUnitary`, either by position or by
keyword. Use an array:

.. code-block:: python

    @qp.qjit
    @qp.qnode(qp.device("lightning.qubit", wires=2))
    def circuit():
        qp.QubitUnitary(jnp.array([[1, 0], [0, 1]]), wires=0)
        return qp.state()

>>> circuit()
Array([1.+0.j, 0.+0.j, 0.+0.j, 0.+0.j], dtype=complex128)

Passing ``[[1, 0], [0, 1]]`` instead raises ``TypeError: Argument '[[1, 0], [0, 1]]' of type
'<class 'list'>' is not a valid JAX type``.

Operators are themselves pytrees, so an operator inside a compiled function can take another
operator as an argument. An operator cannot be passed as an argument to the compiled function
itself.

>>> @qp.qjit
... @qp.qnode(qp.device("lightning.qubit", wires=2))
... def circuit(x):
...     qp.adjoint(qp.RX(x, wires=0))
...     qp.ctrl(qp.RY(x, wires=1), control=0)
...     return qp.expval(qp.Z(0) @ qp.Z(1) + 0.5 * qp.X(0))
>>> circuit(0.3)
Array(0.9563339, dtype=float64)

Custom objects can be used as arguments if they are registered as pytrees with
``jax.tree_util.register_pytree_node``. Their dynamic data goes in the leaves, and their static
data in the auxiliary data. The function is recompiled only when the static data changes.

Devices and wires
-----------------

For a list of supported devices, see :doc:`/introduction/devices`.

A device used inside :func:`~.qjit` must have its wires specified, and the wire labels must be
integers:

.. code-block:: python

    @qp.qjit
    @qp.qnode(qp.device("lightning.qubit"))
    def circuit():
        qp.Hadamard(0)
        return qp.state()

>>> circuit()  # doctest: +SKIP
NotImplementedError: devices must specify wires for integration with program capture.

Inside :func:`~.qjit`, wires requested with :func:`~.allocate` are *added* to the device wires rather
than taken from them. For example, the circuit below allocates a new wire on the device
(initialized with a single wire):

.. code-block:: python

    @qp.qjit
    @qp.qnode(qp.device("lightning.qubit", wires=1))
    def circuit():
        with qp.allocate(1) as q:
            qp.X(q[0])
            qp.CNOT(wires=[q[0], 0])
            qp.X(q[0])
        return qp.probs(wires=0)

>>> circuit()
Array([0., 1.], dtype=float64)

The ``state="any"`` option of :func:`~.allocate` is not supported, and raises a
``CompileError``. The default ``state="zero"`` must be used. Lastly, the ``restored=True/False``
toggle is not used; subsequent calls to :func:`~.allocate` will always allocate new wires.

Gradients and JAX transforms
----------------------------

Inside a :func:`~.qjit` function, differentiate quantum code with :func:`qp.grad <~.grad>` and
:func:`qp.jacobian <~.jacobian>`, not ``jax.grad`` or ``jax.jacobian``. The ``adjoint`` and
``parameter-shift`` differentiation methods are supported, as are :func:`~pennylane2.vjp` and
:func:`~pennylane2.jvp`.

.. code-block:: python

    @qp.qjit
    def workflow(x):

        @qp.qnode(qp.device("lightning.qubit", wires=1), diff_method="adjoint")
        def circuit(x):
            qp.RX(x, wires=0)
            return qp.expval(qp.Z(0))

        return qp.grad(circuit)(x)

>>> workflow(jnp.pi / 4)
Array(-0.70710678, dtype=float64)

``jax.grad`` and the other JAX transforms can be used on classical functions, but applying them
to quantum code raises a ``NotImplementedError``. Applying ``jax.grad`` to a compiled function from
outside :func:`~.qjit` also fails, with an ``AttributeError``. Gradients of circuits with mid-circuit
measurements are not supported.

Some control flow cannot be differentiated, with either the ``adjoint`` or ``parameter-shift``
method. A circuit that calls :func:`~.adjoint` on an operator *class* or a quantum function, as in
``qp.adjoint(qp.RY)(x, wires=0)``, fails to compile, even when the adjoint operator has no trainable
parameters:

.. code-block:: python

    @qp.qnode(qp.device("lightning.qubit", wires=1), diff_method="adjoint")
    def circuit(x):
        qp.adjoint(qp.RY)(x, wires=0)
        return qp.expval(qp.Z(0))

>>> qp.qjit(qp.grad(circuit))(0.5)  # doctest: +SKIP
CompileError: catalyst failed with error code 1: ...

Pass an operator instance instead, as in ``qp.adjoint(qp.RY(x, wires=0))``.

A :func:`~.while_loop` whose body depends on a trainable parameter also fails to compile:

.. code-block:: python

    @qp.qnode(qp.device("lightning.qubit", wires=1), diff_method="adjoint")
    def circuit(x):

        @qp.while_loop(lambda i: i < 3)
        def loop(i):
            qp.RX(x, wires=0)
            return i + 1

        loop(0)
        return qp.expval(qp.Z(0))

>>> qp.qjit(qp.grad(circuit))(0.5)  # doctest: +SKIP
CompileError: catalyst failed with error code 1: Failed to run pipeline: GradientLoweringStage...

When the number of iterations is known, use :func:`~.for_loop` instead. :func:`~.for_loop`,
:func:`~.cond` and :func:`~.ctrl` can be differentiated.

.. _sharp_bits_broadcasting:

Parameter broadcasting
~~~~~~~~~~~~~~~~~~~~~~

Passing an array as an operator parameter, which broadcasts the circuit over the array, is not
supported. Use ``jax.vmap`` on the compiled function instead. ``jax.vmap`` cannot be used *inside* a
:func:`~.qjit` function.

.. code-block:: python

    @qp.qnode(qp.device("lightning.qubit", wires=1))
    def circuit(x):
        qp.RX(x, wires=0)
        return qp.expval(qp.Z(0))

>>> jax.vmap(qp.qjit(circuit))(jnp.array([0.1, 0.2, 0.3]))
Array([0.99500417, 0.98006658, 0.95533649], dtype=float64)

Transforms
----------

Only transforms that have a compiled implementation can be used with :func:`~.qjit`, such as
:func:`~.transforms.cancel_inverses`, :func:`~.transforms.merge_rotations`,
:func:`~.transforms.combine_global_phases`, and :func:`~.transforms.decompose`. Transforms that are
defined only for tapes, including custom transforms made with :func:`~.transform`, raise a
``ValueError`` when applied to a QNode inside :func:`~.qjit`. For the list, see the "Unsupported
PennyLane Classic transforms" section of :doc:`/introduction/coming_from_classic`.

Compiled transforms also do not accept every Python option. For example,
``cancel_inverses(recursive=True)`` fails to compile.

Shot vectors
------------

Shot vectors, such as ``qp.set_shots((5, 5))``, are not supported:

.. code-block:: python

    @qp.qjit
    @qp.set_shots((5, 5))
    @qp.qnode(qp.device("lightning.qubit", wires=1))
    def circuit():
        qp.Hadamard(0)
        return qp.expval(qp.Z(0))

>>> circuit()  # doctest: +SKIP
NotImplementedError: shot vectors are not yet supported for catalyst conversion.

To get one estimate per batch of shots, take samples with the total number of shots and split them
into batches:

.. code-block:: python

    @qp.qjit
    def batched_expval():

        @qp.set_shots(10)
        @qp.qnode(qp.device("lightning.qubit", wires=1))
        def circuit():
            qp.Hadamard(0)
            return qp.sample(wires=0)

        samples = circuit().reshape(2, 5)
        return jnp.mean(1 - 2 * samples, axis=1)

>>> batched_expval()  # doctest: +SKIP
Array([-0.2,  0.2], dtype=float64)

.. _sharp_bits_dynamic_shapes:

Dynamic shapes
--------------

Arrays whose shape depends on a runtime value are generally not supported. A few cases do work,
such as classical code, including inside a QNode, for example to compute a scalar parameter or a
loop bound. Because the shape is not fixed at compile time, changing it does not trigger a
recompile:

>>> @qp.qjit
... def f(size):
...     return jnp.ones([size], dtype=float)
>>> f(3)
Array([1., 1., 1.], dtype=float64)
>>> f(4)
Array([1., 1., 1., 1.], dtype=float64)

To pass arrays of varying shape as arguments, specify which axes are dynamic with
``abstracted_axes``:

>>> @qp.qjit(abstracted_axes={0: "n"})
... def total(x):
...     return jnp.sum(x)
>>> total(jnp.array([1.0, 0.5]))
Array(1.5, dtype=float64)
>>> total(jnp.array([1.0, 0.5, 0.6]))
Array(2.1, dtype=float64)

Operator parameters keep their usual restrictions: an array of any shape cannot be passed to an
operator that takes a scalar, see :ref:`parameter broadcasting <sharp_bits_broadcasting>`. Some
functions also still require a static shape. For example, ``jnp.linspace`` with a traced length
raises a ``ConcretizationTypeError``, while ``jnp.arange`` is supported.

Inside a :func:`~.for_loop` or :func:`~.while_loop`, the shape of a value can change across
iterations. By default (``allow_array_resizing="auto"``), PennyLane2 chooses how to handle the
change. See the :func:`~.for_loop` documentation for the other options.

Operators and decompositions
----------------------------

Decompositions are evaluated at compile time, so control flow in a decomposition that depends on a
runtime value must use :func:`~.cond`, :func:`~.for_loop` and :func:`~.while_loop`. For how to
write operators and their decompositions, see :doc:`/development/adding_operators`.
