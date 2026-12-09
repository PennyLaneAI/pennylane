.. role:: html(raw)
   :format: html

.. _intro_ref_compile_circuits:

Compiling circuits
==================

The :doc:`/introduction/compiling_workflows` page provides an overview of quantum
just-in-time compilation with :func:`~pennylane2.qjit`. Here, "compilation" means
*quantum circuit transformations*, which can include pattern matching, gate
cancellations, gate decomposition, and more.

PennyLane2 includes a growing library of quantum circuit transforms:

:html:`<div class="summary-table">`

.. autosummary::
    :nosignatures:

    ~pennylane2.transforms.decompose
    ~pennylane2.gridsynth
    ~pennylane2.clifford_t_decomposition
    ~pennylane2.transforms.parity_synth
    ~pennylane2.transforms.merge_rotations
    ~pennylane2.transforms.cancel_inverses
    ~pennylane2.transforms.combine_global_phases
    ~pennylane2.transforms.disentangle_cnot
    ~pennylane2.transforms.disentangle_swap
    ~pennylane2.transforms.to_ppr
    ~pennylane2.transforms.ppm_compilation
    ~pennylane2.transforms.ppr_to_ppm
    ~pennylane2.transforms.merge_ppr_ppm
    ~pennylane2.transforms.reduce_t_depth
    ~pennylane2.transforms.commute_ppr
    ~pennylane2.transforms.decompose_arbitrary_ppr

:html:`</div>`

Applying compilation passes
---------------------------

Transforms can be applied on QNodes using the decorator syntax, then decorated
with :func:`~pennylane2.qjit`:

.. code-block:: python

    import pennylane2 as qp

    dev = qp.device("lightning.qubit", wires=1)

    @qp.qjit
    @qp.transforms.gridsynth(epsilon=1e-4)
    @qp.qnode(dev)
    def circuit(x):
        qp.Hadamard(0)
        qp.RZ(x, wires=0)
        return qp.expval(qp.X(0))

>>> qp.analyze(circuit)(0.1).resources.quantum_operations
{'Adjoint(S)': 1, 'GlobalPhase': 1, 'Hadamard': 43, 'Identity': 1, 'PauliX': 1, 'PauliY': 1, 'PauliZ': 1, 'S': 21, 'T': 42}

Transforms can be stacked, allowing for the application of multiple compilation
passes on a QNode:

.. code-block:: python

    dev = qp.device("lightning.qubit", wires=1)

    @qp.qjit
    @qp.transforms.merge_rotations
    @qp.transforms.cancel_inverses
    @qp.qnode(device=dev)
    def circuit(x, y):
        qp.X(wires=0)
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=0)
        qp.X(wires=0)
        qp.RX(x, wires=0)
        qp.RX(y, wires=0)
        return qp.expval(qp.Z(0))

>>> qp.analyze(circuit, level="all")(0.1, 0.2)
Device: lightning.qubit
Device wires: 1
Shots: Shots(total=None)
Levels:
- 0: Before MLIR Passes
- 1: After cancel-inverses
- 2: After merge-rotations
- 3: After Device Preprocessing
<BLANKLINE>
↓Metric         Level→ |  0 |  1 |  2 |  3
------------------------------------------
Quantum operations:    |
- Total                |  6 |  2 |  1 |  1
  - Hadamard           |  2 |  0 |  0 |  0
  - PauliX             |  2 |  0 |  0 |  0
  - RX                 |  2 |  2 |  1 |  1
Measurement processes: |
- expval(PauliZ)       |  1 |  1 |  1 |  1
Total wires            |  1 |  1 |  1 |  1

Alternatively, multiple transforms can be chained together into custom
compilation pipelines with :class:`~.CompilePipeline`.

.. code-block:: python

    pipeline = qp.CompilePipeline(
        qp.transforms.cancel_inverses,
        qp.transforms.merge_rotations,
    )

    @qp.qjit
    @pipeline
    @qp.qnode(qp.device("lightning.qubit", wires=2))
    def circuit(x, y):
        qp.RX(x, wires=0)
        qp.CNOT(wires=[0, 1])
        qp.Hadamard(wires=1)
        qp.Hadamard(wires=1)
        qp.CNOT(wires=[0, 1])
        qp.RX(y, wires=0)
        return qp.expval(qp.Z(0))

For more details on :class:`~.CompilePipeline` and available compilation passes,
visit the :doc:`compilation documentation </code/qp_transforms>`.

.. _circuit_decomp:

Circuit decomposition
---------------------

It is a common part of most workflows to decompose the circuit into a
set of specific operators. Every operator can have multiple different
decompositions into other operators, and the :func:`~pennylane2.transforms.decompose`
compilation pass finds the most resource-efficient decomposition pathway to the
desired target.

The example below demonstrates how a three-wire circuit can be decomposed using
a pre-defined set of gates:

.. code-block:: python

    dev = qp.device("lightning.qubit", wires=3)
    allowed_gates = {qp.Toffoli, qp.RX, qp.RZ, qp.GlobalPhase}

    @qp.qjit
    @qp.decompose(gate_set=allowed_gates)
    @qp.qnode(dev)
    def circuit():
        qp.Hadamard(wires=[0])
        qp.Toffoli(wires=[0,1,2])
        return qp.expval(qp.Z(0))

The :class:`~pennylane2.Hadamard` will be decomposed into rotation gates and a
global phase, while :class:`~pennylane2.Toffoli` remains since it is in the
target gate set.

>>> qp.analyze(circuit)().resources.quantum_operations
{'GlobalPhase': 1, 'RX': 1, 'RZ': 2, 'Toffoli': 1}

Gates in the gate set can also be specified by name. The example below
decomposes a :class:`~.Toffoli` gate into a subset of Clifford + T gates:

.. code-block:: python

    @qp.qjit
    @qp.decompose(gate_set={"H", "T", "Adjoint(T)", "CNOT"})
    @qp.qnode(dev)
    def circuit():
        qp.Toffoli(wires=[0,1,2])
        return qp.expval(qp.Z(0))

>>> qp.analyze(circuit)().resources.quantum_operations
{'Adjoint(T)': 3, 'CNOT': 6, 'Hadamard': 2, 'T': 4}

Influencing decomposition pathways
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Briefly, the :func:`~pennylane2.transforms.decompose` compilation pass works by constructing
a weighted graph and finding the "shortest" (least resource-intensive) path
between source nodes (original operators in the circuit) and target nodes
(operators in the target gate set). This algorithm can be influenced in several
ways, including:

* :func:`qp.decompose(..., exclude_decomps={...}) <pennylane2.transforms.decompose>`:
  The ``exclude_decomps`` argument excludes given decomposition rules from the
  decomposition pathway—they cannot be explored as a path to the target gate
  set.
* :func:`qp.decompose(..., fixed_decomps={...}) <pennylane2.transforms.decompose>`:
  The ``fixed_decomps`` argument fixes the exploration of decomposition pathways
  that only use the given decomposition rules (if the given operator is not in
  the target gate set).

  Below is an example using ``fixed_decomps`` and ``exclude_decomps``.

  .. code-block:: python

      dev = qp.device("lightning.qubit", wires=3)
      gate_set = {qp.CNOT, qp.CZ, qp.GlobalPhase, qp.RX, qp.RY, qp.RZ}

      @qp.qjit
      @qp.decompose(
          gate_set=gate_set,
          fixed_decomps={qp.Hadamard: "to_rz_rx"},
          exclude_decomps={qp.CRX: ["to_rx_cz"]},
      )
      @qp.qnode(dev)
      def circuit(x, y):
          qp.Hadamard(wires=0)
          qp.CRX(x, wires=[0, 1])
          qp.CRY(y, wires=[1, 2])
          return qp.expval(qp.Z(2))

  Here, the :class:`~.Hadamard` gate is forced to be decomposed into :class:`~pennylane2.RZ` :math:`\otimes` :class:`~pennylane2.RX` :math:`\otimes` :class:`~pennylane2.RZ` (modulo global phases),
  corresponding to its ``to_rz_rx`` decomposition rule. The :class:`~.CRX` gate is forced to avoid its
  ``to_rx_cz`` decomposition rule (the cheapest in this case), which engages other decomposition pathways.
  Of its remaining rules, the cheapest remaining path is ``to_rz_ry``, with two :class:`~pennylane2.RY`, two
  :class:`~pennylane2.RZ`, and two :class:`~pennylane2.CNOT` gates.

  .. code-block:: pycon

    >>> qp.analyze(circuit)(0.5, 0.3).resources.quantum_operations
    {'CNOT': 4, 'GlobalPhase': 1, 'RX': 1, 'RY': 4, 'RZ': 4}

* **Target gate set weights**: It is typical for certain gates to be more costly
  than others (e.g., :class:`~pennylane2.T` and :class:`~pennylane2.Toffoli` gates
  are typically more expensive than :class:`~pennylane2.H`). Gate-by-gate costs
  can be given to target gates to influence the resource intensiveness of certain
  decomposition pathways. In the example below, the :class:`~pennylane2.H` gate
  is decomposed into :class:`~pennylane2.RZ` :math:`\otimes` :class:`~pennylane2.RY`
  instead of :class:`~pennylane2.RZ` :math:`\otimes` :class:`~pennylane2.RX`
  :math:`\otimes` :class:`~pennylane2.RZ` (modulo global phases) since
  :class:`~pennylane2.RX` is 100-times more costly.

  .. code-block:: python

    dev = qp.device("lightning.qubit", wires=3)
    allowed_gates = {qp.Toffoli: 1, qp.RX: 100, qp.RY: 1, qp.RZ: 1, qp.GlobalPhase: 1}

    @qp.qjit
    @qp.decompose(gate_set=allowed_gates)
    @qp.qnode(dev)
    def circuit():
        qp.Hadamard(wires=[0])
        qp.Toffoli(wires=[0,1,2])
        return qp.expval(qp.Z(0))

  .. code-block:: pycon

    >>> qp.analyze(circuit)().resources.quantum_operations
    {'GlobalPhase': 1, 'RY': 1, 'RZ': 1, 'Toffoli': 1}
