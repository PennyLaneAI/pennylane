.. role:: html(raw)
   :format: html

.. _intro_ref_compile_worklfows:

Compiling workflows
===================

In addition to :doc:`quantum circuit transformations </introduction/compiling_circuits>`, PennyLane also supports full
hybrid just-in-time (JIT) compilation via the :func:`~.qjit` decorator and various
hybrid compilers, which can be installed separately.

The best supported and default compiler is the `Catalyst hybrid compiler
<https://github.com/pennylaneai/catalyst>`__. Catalyst allows you to compile the entire
quantum-classical workflow, including any optimization loops. This maximizes
performance and enables running the entire workflow on accelerator devices.

Installing compilers
--------------------

Currently, Catalyst must be installed separately, and only supports the JAX
interface and select devices. Supported backend devices for Catalyst include
``lightning.qubit``, ``lightning.kokkos``, ``lightning.gpu``, and ``braket.aws.qubit``,
but **not** ``default.qubit``.
For a full list of supported devices, please see :doc:`catalyst:dev/devices`.

On MacOS and Linux, Catalyst can be installed with ``pip``:

.. code-block:: console

    pip install pennylane-catalyst

Check out the Catalyst documentation for
:doc:`installation instructions <catalyst:dev/installation>`.

Just-in-time compilation
------------------------

Using Catalyst with PennyLane is as simple as using the :func:`@qjit <.qjit>` decorator to
compile your hybrid workflows:

.. code-block:: python

    from jax import numpy as jnp

    dev = qp.device("lightning.qubit", wires=2)

    @qp.qjit
    @qp.set_shots(shots=1000)
    @qp.qnode(dev)
    def circuit(params):
        qp.Hadamard(0)
        qp.RX(jnp.sin(params[0]) ** 2, wires=1)
        qp.CRY(params[0], wires=[0, 1])
        qp.RX(jnp.sqrt(params[1]), wires=1)
        return qp.expval(qp.Z(1))

The :func:`~.qjit` decorator can also be used on hybrid functions --
that is, functions that include both QNodes and classical processing.

.. code-block:: python

    @qp.qjit
    def hybrid_function(params, x):
        grad = qp.grad(circuit)(params)
        return jnp.abs(grad - x) ** 2

In addition, functions that are compiled with ``@jax.jit`` can contain calls
to qjit-compiled functions. For example, below we compile a full optimization loop,
using ``@jax.jit``:

.. code-block:: python

    import jaxopt

    @jax.jit
    def optimization():
        # initial parameter
        params = jnp.array([0.54, 0.3154])

        # define the optimizer using a qjit-decorated function
        opt = jaxopt.GradientDescent(circuit, stepsize=0.4)
        update = lambda i, args: tuple(opt.update(*args))

        # perform optimization loop
        state = opt.init_state(params)
        (params, _) = jax.lax.fori_loop(0, 100, update, (params, state))

        return params

Compiling the entire hybrid workflow using ``@qp.qjit`` however will lead to better
performance.

Compiling the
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

Control flow
------------

The Catalyst compiler also supports capturing imperative Python control flow
in compiled programs, resulting in control flow being interpreted at runtime
rather than in Python at compile time. You can enable this feature via the
``autograph=True`` keyword argument.

.. code-block:: python

    @qp.qjit(autograph=True)
    @qp.qnode(dev)
    def circuit(x: int):

        if x < 5:
            qp.Hadamard(wires=0)
        else:
            qp.T(wires=0)

        return qp.expval(qp.Z(0))

>>> circuit(3)
array(0.)
>>> circuit(5)
array(1.)

Note that AutoGraph results in additional restrictions, in particular whenever
global state is involved.
Please refer to the :doc:`AutoGraph guide<catalyst:dev/autograph>` for a
complete discussion of the supported and unsupported use-cases.

Additional resources
--------------------

For more details on using the :func:`~.qjit` decorator and Catalyst
with PennyLane, please refer to the Catalyst
:doc:`quickstart guide <catalyst:dev/quick_start>`, as well as the :doc:`sharp bits </introduction/sharp_bits>` page for an overview of
the restrictions of compiled workflows, and how to best structure
your workflows to improve performance.

To make your own compiler compatible with PennyLane, please see
the :mod:`~.compiler` module documentation.
