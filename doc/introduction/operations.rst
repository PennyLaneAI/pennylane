.. role:: html(raw)
   :format: html

.. _intro_ref_ops:

Elementary quantum operations
=============================

.. currentmodule:: pennylane2.ops

PennyLane2 supports a wide variety of quantum operations.

Qubit operations
----------------

.. _intro_ref_ops_nonparam:

Non-parametrized gates and operations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:html:`<div class="summary-table">`

.. autosummary::
    :nosignatures:

    ~pennylane2.Identity
    ~pennylane2.Hadamard
    ~pennylane2.S
    ~pennylane2.CNOT
    ~pennylane2.T
    ~pennylane2.Toffoli
    ~pennylane2.PauliX
    ~pennylane2.PauliY
    ~pennylane2.PauliZ
    ~pennylane2.measure
    ~pennylane2.PPR_2
    ~pennylane2.PPR_4
    ~pennylane2.PPR_8
    ~pennylane2.pauli_measure
    ~pennylane2.SX
    ~pennylane2.CY
    ~pennylane2.CZ
    ~pennylane2.CH
    ~pennylane2.CCZ
    ~pennylane2.SWAP
    ~pennylane2.ISWAP
    ~pennylane2.CSWAP
    ~pennylane2.SISWAP
    ~pennylane2.SQISW
    ~pennylane2.ECR
    ~pennylane2.MultiControlledX

:html:`</div>`

.. _intro_ref_ops_qparam:

Parametrized gates
^^^^^^^^^^^^^^^^^^

:html:`<div class="summary-table">`

.. autosummary::
    :nosignatures:

    ~pennylane2.Rot
    ~pennylane2.RX
    ~pennylane2.RY
    ~pennylane2.RZ
    ~pennylane2.MultiRZ
    ~pennylane2.PauliRot
    ~pennylane2.PhaseShift
    ~pennylane2.ControlledPhaseShift
    ~pennylane2.CPhase
    ~pennylane2.PCPhase
    ~pennylane2.CRX
    ~pennylane2.CRY
    ~pennylane2.CRZ
    ~pennylane2.CRot
    ~pennylane2.U1
    ~pennylane2.U2
    ~pennylane2.U3
    ~pennylane2.IsingXX
    ~pennylane2.IsingXY
    ~pennylane2.IsingYY
    ~pennylane2.IsingZZ
    ~pennylane2.GlobalPhase

:html:`</div>`

.. _intro_ref_ops_other:

Other gates
^^^^^^^^^^^

:html:`<div class="summary-table">`

.. autosummary::
    :nosignatures:

    ~pennylane2.SingleExcitation
    ~pennylane2.QubitUnitary
    ~pennylane2.ControlledQubitUnitary
    ~pennylane2.DiagonalQubitUnitary
    ~pennylane2.BlockEncode
    ~pennylane2.BasisState
    ~pennylane2.ops.ChangeOpBasis2

:html:`</div>`

Observables
^^^^^^^^^^^

The following operations can be the argument of certain
:doc:`terminal measurements <measurements>`, like :func:`~.expval` and
:func:`~.sample`.

:html:`<div class="summary-table">`

.. autosummary::
    :nosignatures:

    ~pennylane2.Identity
    ~pennylane2.Hadamard
    ~pennylane2.PauliX
    ~pennylane2.PauliY
    ~pennylane2.PauliZ
    ~pennylane2.ops.LinearCombination

:html:`</div>`

Unsupported operators
---------------------

Some operators available in PennyLane Classic (v0.45.1 and lower) are not yet
supported in PennyLane2. A complete list of these operators is available in the
:ref:`Coming from PennyLane Classic <unsupported_classic_subroutines>` documentation page.

.. _intro_ref_ops_funcs:

Operator functions
------------------

Various functions are available for manipulating operators. These can be broken
down into two main categories:

Gate modifiers
^^^^^^^^^^^^^^

These functions create valid quantum circuit operations from other operators.

.. autosummary::

    ~pennylane2.adjoint
    ~pennylane2.ctrl
    ~pennylane2.cond
    ~pennylane2.exp
    ~pennylane2.pow
    ~pennylane2.prod
    ~pennylane2.evolve

For example,

.. code-block:: python

    import pennylane2 as qp

    @qp.qjit
    @qp.qnode(qp.device("lightning.qubit", wires=2))
    def circuit(x):
        qp.adjoint(qp.S)(wires=0)
        qp.ctrl(qp.RX, control=0)(x, wires=1)
        qp.pow(qp.T(wires=1), z=2)
        qp.evolve(qp.X(0) @ qp.X(1), x)
        return qp.expval(qp.Z(1))

>>> print(qp.analyze(circuit)(0.5))
Device: lightning.qubit
Device wires: 2
Shots: Shots(total=None)
Level: Before MLIR Passes
<BLANKLINE>
Quantum operations:
- Total: 4
  - 1C(RX): 1
  - Adjoint(S): 1
  - Evolution: 1
  - Pow2: 1
Measurement processes:
- expval(PauliZ): 1
Total wires: 2
Circuit Depth: Not computed

Utility functions
^^^^^^^^^^^^^^^^^

These functions are useful for back-of-the-napkin calculations, data processing,
and more.

.. autosummary::

    ~pennylane2.generator
    ~pennylane2.simplify
    ~pennylane2.dot
    ~pennylane2.map_wires
    ~pennylane2.s_prod
    ~pennylane2.sum
    ~pennylane2.matrix
    ~pennylane2.eigvals
    ~pennylane2.is_commuting
    ~pennylane2.is_hermitian
    ~pennylane2.is_unitary
    ~pennylane2.pauli_decompose

For example,

>>> qp.dot([0.5, 0.3], [qp.X(0), qp.Z(0) @ qp.Z(1)])
0.5 * X(0) + 0.3 * (Z(0) @ Z(1))
>>> qp.simplify(qp.X(0) @ qp.X(0) @ qp.Z(1))
Z(1)
>>> qp.map_wires(qp.CNOT([0, 1]), {0: "a", 1: "b"})
CNOT(wires=['a', 'b'])
>>> qp.matrix(qp.Hadamard(0))
array([[ 0.70710678,  0.70710678],
       [ 0.70710678, -0.70710678]])
>>> qp.is_commuting(qp.X(0), qp.Z(1))
True
>>> qp.pauli_decompose(qp.math.array([[1, 1], [1, -1]]))
1.0 * X(0) + 1.0 * Z(0)
