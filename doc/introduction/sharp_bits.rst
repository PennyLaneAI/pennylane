.. _sharp_bits:

Sharp bits with PennyLane2
==========================

PennyLane2 programs are compiled with :func:`~.qjit`: the Python function is traced once, compiled,
and then run as native code. Compiling gives large speed-ups, but it also comes with restrictions.
This page lists the ones that most often cause errors, and how to work around them.

.. note::

    For an introduction to compiling workflows, see :doc:`/introduction/compiling_workflows`. For
    more detail on the compiler, see the :doc:`Catalyst documentation <catalyst:index>`. The
    examples below assume ``import pennylane as qp``, ``import jax`` and ``import jax.numpy as jnp``.

Compile time vs. runtime
------------------------

When a :func:`~.qjit` function is first called, PennyLane2 *traces* it: it runs the Python code once
with placeholder values, called tracers, standing in for the arguments. The traced program is then
compiled, and the compiled binary is run with the real values. Later calls reuse the binary.

Code that runs while tracing happens at *compile time*. Code in the compiled binary runs at
*runtime*. A tracer carries a type and a shape, but no value, so the Python ``print`` below runs only
on the first call, and shows a tracer rather than a number:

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
:func:`catalyst.debug.debug_assert`. The Python statements ``raise`` and ``assert`` are evaluated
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

Control flow
------------

Python control flow is evaluated at compile time, so it can only depend on values that are known
while tracing. A Python ``if`` on a function argument fails, because the argument is a tracer:

.. code-block:: python

    @qp.qjit
    def f(x):
        if x > 5:
            x = x / 2
        return x ** 2

>>> f(2.0)
TracerBoolConversionError: Attempted boolean conversion of traced array with shape bool[]...

A Python ``for`` loop over a fixed range is fine, but it is unrolled at compile time, which makes
long loops expensive to compile.

Use :func:`~.cond`, :func:`~.for_loop` and :func:`~.while_loop` instead. Both branches of a
:func:`~.cond` are compiled, and the condition is evaluated at runtime:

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

* If the ``True`` branch of :func:`~.cond` returns a value, a false branch must be provided that
  returns the same type. Otherwise a ``ValueError`` is raised.
* When the condition is a mid-circuit measurement, :func:`~.cond` cannot be used as a decorator. Use
  the form ``qp.cond(m, true_fn)(*args)`` instead.
* Recursion is not supported, because tracing never finishes when the recursion depends on a
  tracer. Rewrite the function with :func:`~.while_loop`.

AutoGraph
~~~~~~~~~

With ``@qp.qjit(autograph=True)``, PennyLane2 converts Python control flow that depends on a tracer
into the equivalents above. AutoGraph is off by default. Without it, the ``if`` example above
raises a ``CaptureError`` that asks for AutoGraph. For its limitations, see the
:doc:`AutoGraph guide <catalyst:dev/autograph>`.

Avoiding recompilation
----------------------

A compiled function is recompiled when the *types* or *shapes* of its arguments change. A change that
promotes to the compiled type, such as an integer where a float was compiled, does not trigger a
recompile:

.. code-block:: python

    @qp.qjit
    def f(x, y):
        print("Tracing")
        return x ** 2 + y

>>> f(0.4, 1)
Tracing
Array(1.16, dtype=float64)
>>> f(0.2, 3)
Array(3.04, dtype=float64)
>>> f(0.15, 0.65)
Tracing
Array(0.6725, dtype=float64)
>>> f(2, 4.65)
Array(8.65, dtype=float64)

Changing the shape of an array argument also triggers a recompile. To compile once for arrays of any
length, see :ref:`dynamic shapes <sharp_bits_dynamic_shapes>`.

To treat an argument as a compile-time constant, use ``static_argnums`` (or ``static_argnames``). The
function is then recompiled only when the hash of that argument changes:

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

Function and operator arguments
-------------------------------

Compiled functions, and the arguments of operators inside them, must be
`pytrees <https://docs.jax.dev/en/latest/pytrees.html>`__ whose leaves are JAX-compatible: ``jax.numpy``
arrays, NumPy arrays, Booleans, and Python numbers.

Strings and Python lists are not valid leaves. For example, a list cannot be passed to
:class:`~.QubitUnitary`, either by position or by keyword. Use an array:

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

Custom objects can be used as arguments if they are registered as pytrees with
``jax.tree_util.register_pytree_node``. Their dynamic data goes in the leaves, and their static
data in the auxiliary data. The function is recompiled only when the static data changes.

Devices and wires
-----------------

A device used inside :func:`~.qjit` must have its wires specified, and the wire labels must be
integers:

>>> @qp.qjit
... @qp.qnode(qp.device("lightning.qubit"))
... def circuit():
...     qp.Hadamard(0)
...     return qp.state()
NotImplementedError: devices must specify wires for integration with program capture.

For the supported devices, see :doc:`/introduction/devices`.

Gradients and JAX transforms
----------------------------

Inside a :func:`~.qjit` function, differentiate quantum code with :func:`~.grad` and
:func:`~.jacobian`, not ``jax.grad`` or ``jax.jacobian``. The ``adjoint`` and ``parameter-shift``
differentiation methods are supported.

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

To use finite differences, pass ``method="fd"`` to :func:`~.grad`. Calling :func:`~.grad` without
it on a QNode with ``diff_method="finite-diff"`` fails to compile.

``jax.grad`` and the other JAX transforms can be used on classical functions, but applying them
to quantum code raises a ``NotImplementedError``.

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

.. _sharp_bits_full_workflow:

Compile the whole workflow
~~~~~~~~~~~~~~~~~~~~~~~~~~

The largest speed-ups come from compiling the entire workflow, not just the QNode. Compiling the
optimization loop together with the circuit removes the round trips to Python. In the following,
:func:`~.for_loop` runs 200 gradient-descent steps inside a single compiled function:

.. code-block:: python

    import numpy as np

    dev = qp.device("lightning.qubit", wires=4)

    @qp.qnode(dev, diff_method="adjoint")
    def cost(weights, data):

        @qp.for_loop(0, 4, 1)
        def load(k):
            qp.RX(data[k], wires=k)

        load()

        @qp.for_loop(0, weights.shape[0], 1)
        def layer(i):
            x = weights[i]

            @qp.for_loop(0, 4, 1)
            def rotate(j):

                @qp.cond(x[j] > 0)
                def positive():
                    qp.RX(x[j], wires=j)

                @positive.else_if(x[j] < 0)
                def negative():
                    qp.RY(x[j], wires=j)

                positive.otherwise(lambda: None)
                positive()

            @qp.for_loop(0, 4, 1)
            def entangle(j):
                qp.CNOT(wires=[j, jnp.mod(j + 1, 4)])

            rotate()
            entangle()

        layer()
        return qp.expval(qp.Z(0) + qp.Z(3))

    @qp.qjit
    def optimize(weights, data, steps):

        def update(i, weights):
            return weights - 0.4 * qp.grad(cost)(weights, data)

        return qp.for_loop(0, steps, 1)(update)(weights)

>>> rng = np.random.RandomState(42)
>>> weights = jnp.array(2 * rng.random_sample([5, 4]) - 1)
>>> data = jnp.array(rng.random_sample([4]))
>>> qp.qjit(cost)(weights, data)
Array(-0.05804514, dtype=float64)
>>> optimized = optimize(weights, data, 200)
>>> qp.qjit(cost)(optimized, data)
Array(-1.99649575, dtype=float64)

Transforms
----------

Only transforms that have a compiled implementation can be used with :func:`~.qjit`, such as
:func:`~.transforms.cancel_inverses`, :func:`~.transforms.merge_rotations`,
:func:`~.transforms.combine_global_phases`, and :func:`~.transforms.decompose`.

Transforms that are defined only for tapes raise a ``ValueError`` when applied to a QNode inside
:func:`~.qjit`. This includes :func:`~.transforms.commute_controlled`,
:func:`~.transforms.merge_amplitude_embedding`, :func:`~.transforms.pattern_matching_optimization`,
:func:`~.transforms.match_relative_phase_toffoli`,
:func:`~.transforms.match_controlled_iX_gate`, :func:`~.transforms.remove_barrier`,
:func:`~.transforms.single_qubit_fusion`, :func:`~.transforms.transpile`,
:func:`~.transforms.unitary_to_rot`, :func:`~.transforms.rz_phase_gradient`,
:func:`~.transforms.undo_swaps`, :func:`~.transforms.rowcol`,
:func:`~.transforms.split_non_commuting`, :func:`~.transforms.defer_measurements`, the
:mod:`~.transforms.zx` transforms, and custom tape transforms made with :func:`~.transform`.

Measurements
------------

Mid-circuit measurements
~~~~~~~~~~~~~~~~~~~~~~~~

Statistics measured after a :func:`~.measure` are conditioned on the outcome that was sampled, and
the sampled outcome changes between executions. They are not averaged over the possible outcomes.
Running the circuit repeatedly gives both ``1.0`` and ``-1.0``, rather than their average:

>>> @qp.qjit
... @qp.qnode(qp.device("lightning.qubit", wires=1))
... def circuit():
...     qp.Hadamard(0)
...     qp.measure(0)
...     return qp.expval(qp.Z(0))
>>> sorted({float(circuit()) for _ in range(20)})
[-1.0, 1.0]

Returning different measurements
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A QNode cannot return different measurement types from different branches of :func:`~.cond`.
Compilation fails, because the branches return values of different types and shapes. Create
separate QNodes, or return all of the measurements from one return statement:

.. code-block:: python

    @qp.qjit
    @qp.set_shots(10)
    @qp.qnode(qp.device("lightning.qubit", wires=2))
    def circuit(x):
        qp.RX(x, wires=0)
        return {"samples": qp.sample(), "expval": qp.expval(qp.Z(0))}

Shot vectors, such as ``qp.set_shots((5, 5))``, are not supported.

.. _sharp_bits_dynamic_shapes:

Dynamic shapes
--------------

Arrays whose shape depends on a runtime value are supported. Because the shape is not fixed at
compile time, changing it does not trigger a recompile:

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

Inside a :func:`~.for_loop` or :func:`~.while_loop`, the shape of a value must be the same at every
iteration. To change the shape of a value across iterations, pass ``allow_array_resizing=True``.

Operators and decompositions
----------------------------

Decompositions are evaluated at compile time, so control flow in a decomposition that depends on a
runtime value must use :func:`~.cond`, :func:`~.for_loop` and :func:`~.while_loop`. For how to
write operators and their decompositions, see :doc:`/development/adding_operators`.

Wires allocated with :func:`~.allocate` are treated differently from wires of the device:

* ``state="any"`` is not supported. Use ``state="zero"`` (the default), ``state="magic-T"``, or
  ``state="magic-T-adj"``.
* Allocated wires are in addition to the wires of the device, rather than being taken from them. A
  device with one wire can still allocate more wires.

Drawing circuits
----------------

:func:`~.draw` and :func:`~.draw_mpl` work on compiled QNodes. The drawn circuit is a straight line:
loops are unrolled, and the branch taken by a :func:`~.cond` on a classical value is drawn as a
plain gate.

>>> @qp.qjit
... @qp.qnode(qp.device("lightning.qubit", wires=2))
... def circuit(x):
...
...     @qp.for_loop(0, 3, 1)
...     def loop(i, y):
...         qp.RX(y, wires=0)
...         qp.CNOT(wires=[0, 1])
...         return y * 2
...
...     loop(x)
...     return qp.expval(qp.Z(0))
>>> print(qp.draw(circuit)(0.3))
0: ──RX(0.30)─╭●──RX(0.60)─╭●──RX(1.20)─╭●─┤  <Z>
1: ───────────╰X───────────╰X───────────╰X─┤

For more ways to inspect circuits, see :doc:`/introduction/inspecting_circuits`.
