.. _deprecations:

Deprecations
============

All PennyLane2 deprecations will raise a ``qp.exceptions.PennyLaneDeprecationWarning``. Pending and completed
deprecations are listed below.

Pending deprecations
--------------------

* The ``Operation.single_qubit_rot_angles()`` method is deprecated in favour of the new ``qp.single_qubit_zyz_angles(op)`` function, and will be removed in a future release.

  - Deprecated in v2.0.0b1
  - Will be removed in a future release

* The ``simplify`` method in ``PauliSentence``, ``FermiSentence``, and ``BoseSentence`` are deprecated in favour of ``prune``, and will be removed in a future release.

  - Deprecated in v2.0.0b1
  - Will be removed in a future release

* The ``Operator.hash`` and ``MeasurementProcess.hash`` properties have been deprecated and will be removed
  in a future release. Please use the Python builtin ``hash(obj)`` function instead.

  - Deprecated in v2.0.0b1
  - Will be removed in a future release

* ``Operation.basis`` is now deprecated. :func:`~pennylane2.is_commuting` can instead be used to determine
  whether or not two operations commute. For example, ``qp.is_commuting(op, qp.X(op.wires[0]))`` can
  be used to determine if ``op`` is in the X basis.

  - Deprecated in v2.0.0b1
  - Will be removed in a future release

* Using :func:`qp.templates.layer <.templates.layer>` is deprecated and will be removed in a future release. Instead, please apply
  your unitary in a for loop.

  - Deprecated in v2.0.0b1
  - Will be removed in a future release

* Deactivating queuing of an ``Operator`` by setting its
  :attr:`~pennylane2.operation.Operator._queue_category` to ``None``
  has been deprecated and will be removed in a future release. If necessary, the
  :attr:`~pennylane2.operation.Operator.queue` method can be overwritten for
  subclasses of ``Operator``.

  - Deprecated in v2.0.0b1
  - Will be removed in a future release

Completed deprecation cycles
----------------------------
