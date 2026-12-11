.. role:: html(raw)
   :format: html

.. _intro_resource_profiling:

Resource profiling
==================

PennyLane2 can profile the resources of :func:`~pennylane2.qjit`-compiled workflows, such as their
gate counts.

:html:`<div class="summary-table">`

.. autosummary::
    :nosignatures:

    ~pennylane2.estimate
    ~pennylane2.analyze
    ~pennylane2.track

:html:`</div>`

Estimating resources
--------------------

The :func:`~pennylane2.estimate` function projects the resources of a circuit onto a ``target``
gate set, by analyzing the :ref:`decomposition pathways <circuit_decomp>` of each of its
operations. The circuit is neither executed nor *fully* compiled, which allows for obtaining
results fast.

For example, consider the following circuit, which contains a
:func:`~pennylane2.transforms.cancel_inverses` pass that removes the two adjacent ``Toffoli`` gates:

.. code-block:: python

    dev = qp.device("lightning.qubit", wires=4)

    @qp.qjit
    @qp.transforms.cancel_inverses
    @qp.qnode(dev)
    def circuit(x):
        qp.QFT(wires=range(3))
        qp.Toffoli(wires=[0, 1, 2])
        qp.Toffoli(wires=[0, 1, 2])
        qp.RX(x, wires=3)
        qp.MultiRZ(x, wires=[0, 1, 2, 3])
        return qp.expval(qp.Z(0))

>>> target = {"RZ", "Hadamard", "CNOT", "T", "Adjoint(T)", "GlobalPhase"}
>>> resources = qp.estimate(circuit, target=target)(0.5)
>>> print(resources)
Device: lightning.qubit
Device wires: 4
Shots: Shots(total=None)
Level: top
<BLANKLINE>
Quantum operations:
- Total: 64
  - Adjoint(T): 6
  - CNOT: 27
  - GlobalPhase: 3
  - Hadamard: 9
  - RZ: 11
  - T: 8
Measurement processes:
- expval(PauliZ): 1
Circuit Depth: Not computed

The estimate starts from the circuit as written (``level="top"``), so both ``Toffoli`` gates are
counted, even though :func:`~pennylane2.transforms.cancel_inverses` removes them during compilation.

Instead of a gate set, the ``target`` can be a level of the compile pipeline, such as ``"user"``
(the default) or ``"device"``. The resources are then projected onto the gate set expected at that
level. For example, with ``target="device"``, they are projected onto the gates supported by the
device:

>>> resources = qp.estimate(circuit, target="device")(0.5)
>>> resources.resources.quantum_operations
{'ControlledPhaseShift': 3, 'Hadamard': 3, 'MultiRZ': 1, 'RX': 1, 'SWAP': 1, 'Toffoli': 2}

With a level as ``target``, only the :func:`~pennylane2.decompose` transforms before that level are
applied, including their ``fixed_decomps`` and ``exclude_decomps`` arguments. Other transforms, such
as :func:`~pennylane2.transforms.cancel_inverses`, are skipped. With a gate set as ``target``, the
``fixed_decomps`` and ``exclude_decomps`` arguments of :func:`~pennylane2.decompose` are ignored, with
a warning.

Using abstract types
~~~~~~~~~~~~~~~~~~~~

Resource estimation can often still be performed with abstract data; the shapes of inputs rather
than all known values. Instead of concrete values, operators can take *abstract* inputs from the
:doc:`typing </code/qp_typing>` module, such as ``qp.typing.Float`` for real-valued data and
``qp.typing.Wire`` for wires. This removes the need to load or prepare data that only affects the
numerical result, not the gate counts.

For example, the following circuit prepares a state on 5 wires, applies one ``Toffoli`` per wire,
and measures a ``Z`` observable. No state vector, wire labels or angles are defined:

.. code-block:: python

    import pennylane2 as qp

    num_wires = 5

    @qp.qjit
    @qp.qnode(qp.device("lightning.qubit", wires=num_wires))
    def circuit():
        qp.MultiplexerStatePreparation(
            qp.typing.Float[2**num_wires], wires=qp.typing.Wire[num_wires]
        )

        for _ in range(num_wires):
            qp.Toffoli(qp.typing.Wire[3])

        return qp.expval(qp.Z(qp.typing.Wire[1]))

Here ``qp.typing.Float[2**num_wires]`` stands for a real array with ``2**num_wires`` entries, and
``qp.typing.Wire[3]`` for three wires. Passing the circuit to :func:`~pennylane2.estimate` projects it
onto the ``CLIFFORD_T_PLUS_RZ`` gate set:

>>> target = qp.gate_sets.CLIFFORD_T_PLUS_RZ
>>> resources = qp.estimate(circuit, target=target)()
>>> print(resources)
Device: lightning.qubit
Device wires: 5
Shots: Shots(total=None)
Level: top
<BLANKLINE>
Quantum operations:
- Total: 156
  - Adjoint(S): 5
  - Adjoint(T): 15
  - CNOT: 60
  - Hadamard: 20
  - RZ: 31
  - S: 5
  - T: 20
Measurement processes:
- expval(PauliZ): 1
Circuit Depth: Not computed

Analyzing resources of compiled programs
----------------------------------------

The :func:`~pennylane2.analyze` function performs a compile-time resource analysis of the program
at a given stage of compilation (``level``), without executing it, where

* ``level="top"`` (or ``0``): the circuit as written, before any compilation pass is applied.
* ``level="user"``: the circuit after all user-specified passes are applied.
* ``level="device"``: the circuit after *all* compilation passes are applied, including those
  performed during device preprocessing.

For example, consider the following circuit, which contains a
:func:`~pennylane2.transforms.cancel_inverses` pass that removes the two adjacent ``Toffoli`` gates:

.. code-block:: python

    dev = qp.device("lightning.qubit", wires=4)

    @qp.qjit
    @qp.transforms.cancel_inverses
    @qp.qnode(dev)
    def circuit(x):
        qp.QFT(wires=range(3))
        qp.Toffoli(wires=[0, 1, 2])
        qp.Toffoli(wires=[0, 1, 2])
        qp.RX(x, wires=3)
        qp.MultiRZ(x, wires=[0, 1, 2, 3])
        return qp.expval(qp.Z(0))

Passing a sequence of levels shows how each compilation pass changes the resources of the circuit:

>>> resources = qp.analyze(circuit, level=["top", "user", "device"])(0.5)
>>> print(resources)
Device: lightning.qubit
Device wires: 4
Shots: Shots(total=None)
Levels:
- 0: Before MLIR Passes
- 1: After cancel-inverses
- 2: After Device Preprocessing
<BLANKLINE>
↓Metric           Level→ |  0 |  1 |  2
---------------------------------------
Quantum operations:      |
- Total                  |  5 |  3 |  9
  - MultiRZ              |  1 |  1 |  1
  - QFT                  |  1 |  1 |  0
  - RX                   |  1 |  1 |  1
  - Toffoli              |  2 |  0 |  0
  - ControlledPhaseShift |  0 |  0 |  3
  - Hadamard             |  0 |  0 |  3
  - SWAP                 |  0 |  0 |  1
Measurement processes:   |
- expval(PauliZ)         |  1 |  1 |  1

.. _resource_profiling_symbolic:

Symbolic resources
------------------

Since :func:`~pennylane2.estimate` and :func:`~pennylane2.analyze` do not execute the circuit, a
loop whose number of iterations depends on a runtime argument is counted *symbolically*. For
example:

.. code-block:: python

    dev = qp.device("lightning.qubit", wires=4)

    @qp.qjit(autograph=True)
    @qp.qnode(dev)
    def loop_circuit(n):
        qp.Hadamard(0)
        for _ in range(n):  # will generate a symbolic resource estimate
            qp.Toffoli(wires=[0, 1, 2])
        return qp.expval(qp.Z(0))

Because the ``for`` loop in the circuit has a range determined by ``n``, resolved at runtime, the
resulting resource estimates contain a symbolic variable:

>>> target = {"RZ", "Hadamard", "CNOT", "T", "Adjoint(T)", "GlobalPhase"}
>>> resources = qp.estimate(loop_circuit, target=target)(5)
>>> print(resources)
Device: lightning.qubit
Device wires: 4
Shots: Shots(total=None)
Level: top
<BLANKLINE>
Symbolic Variables: a
Quantum operations:
- Total: 15*a + 1
  - Adjoint(T): 3*a
  - CNOT: 6*a
  - Hadamard: 2*a + 1
  - T: 4*a
Measurement processes:
- expval(PauliZ): 1
Circuit Depth: Not computed
>>> resources = qp.analyze(loop_circuit, level="top")(5)
>>> print(resources)
Device: lightning.qubit
Device wires: 4
Shots: Shots(total=None)
Level: Before MLIR Passes
<BLANKLINE>
Symbolic Variables: a
Quantum operations:
- Total: a + 1
  - Hadamard: 1
  - Toffoli: a
Measurement processes:
- expval(PauliZ): 1
Circuit Depth: Not computed

A value can be substituted for each symbolic variable with ``subs``:

>>> print(resources.resources.subs(a=1000))
Quantum operations:
- Total: 1,001
  - Hadamard: 1
  - Toffoli: 1,000
Measurement processes:
- expval(PauliZ): 1
Circuit Depth: Not computed

Tracking executions
-------------------

The :func:`~pennylane2.track` function counts the operations of an *executed* workflow:

.. code-block:: python

    dev = qp.device("lightning.qubit", wires=4)

    @qp.qjit
    @qp.transforms.cancel_inverses
    @qp.qnode(dev)
    def circuit(x):
        qp.QFT(wires=range(3))
        qp.Toffoli(wires=[0, 1, 2])
        qp.Toffoli(wires=[0, 1, 2])
        qp.RX(x, wires=3)
        qp.MultiRZ(x, wires=[0, 1, 2, 3])
        return qp.expval(qp.Z(0))

>>> result, resources = qp.track(circuit)(0.5)
>>> print(result)
0.0
>>> print(resources)
Device: lightning.qubit
Device wires: 4
Shots: Shots(total=None)
Level: device
<BLANKLINE>
Quantum operations:
- Total: 9
  - MultiRZ: 1
  - RX: 1
  - SWAP: 1
  - ControlledPhaseShift: 3
  - Hadamard: 3
Measurement processes:
- expval(PauliZ): 1
Circuit Depth: 7

The resources are tracked by mock-executing the workflow on ``null.qubit``, so ``result`` has the
shape and type of the real result, but not its value.

Since the circuit is executed, all runtime variables are resolved to their given values, and
resources can be counted without symbolic expressions in the output. For example, for the
``loop_circuit`` from :ref:`resource_profiling_symbolic`:

>>> result, resources = qp.track(loop_circuit)(5)
>>> print(resources)
Device: lightning.qubit
Device wires: 4
Shots: Shots(total=None)
Level: device
<BLANKLINE>
Quantum operations:
- Total: 6
  - Toffoli: 5
  - Hadamard: 1
Measurement processes:
- expval(PauliZ): 1
Circuit Depth: 6

Additional resources
--------------------

For debugging compiled programs, see :doc:`inspecting circuits <inspecting_circuits>`. For more
details on decompositions and on specifying a gate set, see
:doc:`compiling circuits <compiling_circuits>`.
