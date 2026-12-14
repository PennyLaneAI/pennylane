.. role:: html(raw)
   :format: html

.. _intro_ref_meas:

Measurements
============

.. currentmodule:: pennylane2.measure

A circuit in PennyLane2 can return different types of terminal measurement
results, including the expectation of an observable, its variance, samples of a
single measurement, or computational basis state probabilities.

The available measurement functions in PennyLane2 are

:html:`<div class="summary-table">`

.. autosummary::

    ~pennylane2.expval
    ~pennylane2.sample
    ~pennylane2.counts
    ~pennylane2.var
    ~pennylane2.probs
    ~pennylane2.state

:html:`</div>`

These different terminal measurements can be placed in the ``return`` statement
of a QNode:

.. code-block:: python

    import numpy as np
    import pennylane2 as qp

    @qp.qjit
    @qp.qnode(qp.device("lightning.qubit", wires=2))
    def my_quantum_function(x, y):
        qp.RZ(x, wires=0)
        qp.CNOT(wires=[0, 1])
        qp.RY(y, wires=1)
        return qp.expval(qp.Z(1))

Below are example outputs from the circuit above when varying the terminal
measurement function.

.. list-table::
   :header-rows: 1
   :widths: 24 52 12 12
   :align: center
   :class: docstable

   * - Measurement
     - Example output
     - Analytic mode support
     - Finite-shots support
   * - :func:`qp.expval(qp.Z(1)) <pennylane2.expval>`
     - ``0.9928``
     - ✓
     - ✓
   * - :func:`qp.var(qp.Z(1)) <pennylane2.var>`
     - ``0.0143``
     - ✓
     - ✓
   * - :func:`qp.sample(qp.Z(1)) <pennylane2.sample>`
     - ``[1., 1., 1., 1., 1.]``
     - ✗
     - ✓
   * - :func:`qp.counts(qp.Z(1)) <pennylane2.counts>`
     - ``{-1.0: 4, 1.0: 996}``
     - ✗
     - ✓
   * - :func:`qp.probs(wires=(0, 1)) <pennylane2.probs>`
     - ``[0.9964, 0.0036, 0., 0.]``
     - ✓
     - ✓
   * - :func:`qp.state() <pennylane2.state>`
     - ``[0.962-0.2663j, 0.0578-0.016j, 0.+0.j, 0.+0.j]``
     - ✓
     - ✗

.. note::
  
  - PennyLane2 supports computational-basis :func:`~.probs` and :func:`~.state`. For probabilities in another basis, rotate the wires first and then call ``qp.probs(wires=...)``.
  - :func:`~.counts` returns two integer arrays for outcomes and counts, including outcomes with zero counts.

Analytic and finite-shots
-------------------------

If ``shots`` is not specified in a workflow anywhere, the workflow will run
analytically by default (analytic mode). A finite-shot simulation will be
performed if ``shots`` is set to a positive integer. The shot number can be
changed using the :func:`~.pennylane2.set_shots` decorator, which can also be
directly applied to a QNode.

.. code-block:: python

    dev = qp.device("lightning.qubit", wires=1)

    @qp.qjit
    @qp.set_shots(shots=10)
    @qp.qnode(dev)
    def circuit(x, y):
        qp.RX(x, wires=0)
        qp.RY(y, wires=0)
        return qp.expval(qp.PauliZ(0))

    # execute the QNode using 10 shots
    result = circuit(0.54, 0.1)

Mid-circuit measurements
^^^^^^^^^^^^^^^^^^^^^^^^

A wire can also be measured in the middle of a circuit with
:func:`~pennylane2.measure` (a mid-circuit measurement, MCM), and subsequent
operations can be conditioned on the outcome with :func:`~pennylane2.cond`.
Two MCM methods are supported with ``qp.qjit``:

* ``"one-shot"``: the circuit is executed once per shot, each shot
  sampling its own outcomes, and the results are combined. It requires
  finite-shots, and it supports returning statistics of MCM outcomes, such as
  ``qp.probs(op=m)``.

* ``"single-branch-statistics"``: each execution samples a single outcome per
  MCM and follows that one branch *only*. It works in analytic and finite-shots
  mode. This is typically useful in repeat-until-success circuits or real-time
  feedback, where one shot is typically all that is needed.

The MCM method is specified in the QNode via the ``mcm_method`` argument.

For example, with 1000 shots, ``"one-shot"`` averages over both outcomes of the
MCM:

.. code-block:: python

    dev = qp.device("lightning.qubit", wires=2)

    @qp.qjit(autograph=True, seed=37)
    @qp.set_shots(shots=1000)
    @qp.qnode(dev, mcm_method="one-shot")
    def circuit(x):
        qp.RY(x, wires=0)
        m = qp.measure(0)
        if m:
            qp.X(wires=1)
        return qp.expval(qp.Z(1)), qp.probs(op=m)

>>> circuit(1.2)
(Array(0.386, dtype=float64), Array([0.693, 0.307], dtype=float64))

With ``mcm_method="single-branch-statistics"``, all 1000 shots instead follow
the single branch sampled for ``m``:

.. code-block:: python

    @qp.qjit(autograph=True, seed=37)
    @qp.set_shots(shots=1000)
    @qp.qnode(dev, mcm_method="single-branch-statistics")
    def single_branch(x):
        qp.RY(x, wires=0)
        m = qp.measure(0)
        if m:
            qp.X(wires=1)
        return qp.expval(qp.Z(1))

>>> single_branch(1.2)
Array(1., dtype=float64)
