.. _contributing_operators:

Adding new operators
====================

The following steps will help you to create custom operators, and to
potentially add them to PennyLane.

Note that in PennyLane, a circuit ansatz consisting of multiple gates is also an operator --- one whose
action is defined by specifying a representation as a combination of other operators.
For historical reasons, you find circuit ansaetze in the ``pennylane2/templates/`` folder,
while all other operations are found in ``pennylane2/ops/``.

The base classes to construct operators are found in ``pennylane2/core/operator/``.
Use :class:`~.Operator2` to define operators with explicit argument categories for
:func:`~.qjit`. The :ref:`legacy_operator_api` sections below describe the older
:class:`~.Operator` and :class:`~.Operation` interfaces.

.. note::

  Check :doc:`/code/qp_measurements` for documentation on how to create new measurements.

Declaring operator arguments
###########################

An :class:`~.Operator2` subclass must classify every constructor argument using the
following class attributes:

* :attr:`~.Operator2.wire_argnames` names arguments containing wires. Values are wrapped
  in :class:`~.Wires` objects. The default is ``("wires",)``.
* :attr:`~.Operator2.dynamic_argnames` names numerical arguments, such as rotation angles
  or matrices, whose values can vary at runtime. Their shapes and data types are known
  at compile time.
* :attr:`~.Operator2.hybrid_argnames` names pytrees containing dynamic data, such as a
  list of operators. Dynamic leaves are forwarded to the compiler while the structure
  is represented by a UID.
* :attr:`~.Operator2.static_argnames` names compile-time constants, including arbitrary
  Python objects, whose values are represented by a UID rather than exposed in MLIR.
* :attr:`~.Operator2.compilable_argnames` names compile-time constants whose values are
  exposed in MLIR, such as numbers, strings, and lists, tuples, or dictionaries thereof.

An operator may declare static and hybrid arguments together, but cannot combine
either category with compilable arguments, even when the argument names differ.
Category names must otherwise be disjoint, except that a wire argument containing a
pytree must also appear in ``hybrid_argnames``. Subclasses must wrap the wire leaves
of such pytrees in :class:`~.Wires` before passing them to the parent constructor.

Names within each category are automatically sorted into constructor-signature order.
In particular, wire arguments contribute to ``op.wires`` in signature order,
regardless of their order in the original ``wire_argnames`` declaration.

For example, this operator declares a dynamic rotation angle and a compilable Pauli
word, using the default wire argument:

.. code-block:: python

    import pennylane2 as qp

    class DeclaredPauliRotation(qp.core.Operator2):
        dynamic_argnames = ("angle",)
        compilable_argnames = ("pauli_word",)

        def __init__(self, angle, pauli_word, wires):
            super().__init__(angle, pauli_word, wires=wires)

        @staticmethod
        def compute_matrix(angle, pauli_word, wires):
            return qp.PauliRot.compute_matrix(angle, pauli_word, wires)

>>> op = DeclaredPauliRotation(0.5, "XY", wires=[0, 1])
>>> op.dynamic_argnames, op.compilable_argnames, op.wire_argnames
(('angle',), ('pauli_word',), ('wires',))
>>> op.wires
Wires([0, 1])
>>> bool(qp.math.allclose(op.matrix(), qp.PauliRot(0.5, "XY", wires=[0, 1]).matrix()))
True

See :class:`~.Operator2` for further examples of custom operators and decomposition
rules.

.. _legacy_operator_api:

Legacy operator abstraction
###########################

Operators in quantum mechanics are maps that act on vector spaces, and in differentiable quantum computing, these
maps can depend on a set of trainable parameters. The :class:`~.Operator` class
serves as the main abstraction of such objects, and all operators (such as gates, channels, observables)
inherit from it.

>>> from jax import numpy as jnp
>>> op = qp.Rot(jnp.array(0.1), jnp.array(0.2), jnp.array(0.3), wires=["a"])
>>> isinstance(op, qp.operation.Operator)
True

The basic components of operators are the following:

#. **The name of the operator** (:attr:`.Operator.name`), which may have a canonical, universally known interpretation (such as a "Hadamard" gate),
   or could be a name specific to PennyLane.

   >>> op.name
   Rot

#. **The subsystems that the operator addresses** (:attr:`.Operator.wires`), which mathematically speaking defines the subspace that it acts on.

   >>> op.wires
   Wires(['a'])

#. **Trainable parameters** (:attr:`.Operator.parameters`) that the map depends on, such as a rotation angle,
   which can be fed to the operator as tensor-like objects. For example, since we used jax arrays to
   specify the three rotation angles of ``op``, the parameters are jax ``Arrays``.

   >>> op.parameters
   [Array(0.1, dtype=float32, weak_type=True),
    Array(0.2, dtype=float32, weak_type=True),
    Array(0.3, dtype=float32, weak_type=True)]

#. **Non-trainable hyperparameters** (:attr:`.Operator.hyperparameters`) that influence the action of the operator.
   Not every operator has hyperparameters.

   >>> op.hyperparameters
   {}

#. Possible **symbolic or numerical representations** of the operator, which can be used by PennyLane's
   devices to interpret the map. Examples are:

   * Representation as a **product of operators** (:meth:`.Operator.decomposition`):

     >>> op = qp.Rot(0.1, 0.2, 0.3, wires=["a"])
     >>> op.decomposition()
     [RZ(0.1, wires=['a']), RY(0.2, wires=['a']), RZ(0.3, wires=['a'])]

   * Representation as a **linear combination of operators** (:meth:`.Operator.terms`):

     >>> op = qp.Hamiltonian([1., 2.], [qp.PauliX(0), qp.PauliZ(0)])
     >>> op.terms()
     ((1.0, 2.0), [PauliX(wires=[0]), PauliZ(wires=[0])])

   * Representation via the **eigenvalue decomposition** specified by eigenvalues (for the diagonal matrix, :meth:`.Operator.eigvals`)
     and diagonalizing gates (for the unitaries :meth:`.Operator.diagonalizing_gates`):

     >>> op = qp.PauliX(0)
     >>> op.diagonalizing_gates()
     [H(0)]
     >>> op.eigvals()
     [ 1 -1]

   * Representation as a **matrix** (:meth:`.Operator.matrix`), as specified by a global wire order that tells us where the
     wires are found on a register:

     >>> op = qp.PauliRot(0.2, "X", wires=["b"])
     >>> op.matrix(wire_order=["a", "b"])
     [[9.95e-01-2.26e-18j 2.72e-17-9.98e-02j, 0+0j, 0+0j]
      [2.72e-17-9.98e-02j 9.95e-01-2.26e-18j, 0+0j, 0+0j]
      [0+0j, 0+0j, 9.95e-01-2.26e-18j 2.72e-17-9.98e-02j]
      [0+0j, 0+0j, 2.72e-17-9.98e-02j 9.95e-01-2.26e-18j]]

   * Representation as a **sparse matrix** (:meth:`.Operator.sparse_matrix`):

     >>> from scipy.sparse.coo import coo_matrix
     >>> row = np.array([0, 1])
     >>> col = np.array([1, 0])
     >>> data = np.array([1, -1])
     >>> mat = coo_matrix((data, (row, col)), shape=(4, 4))
     >>> op = qp.SparseHamiltonian(mat, wires=["a"])
     >>> op.sparse_matrix(wire_order=["a"])
     (0, 1)   1
     (1, 0) - 1

New operators can be created by applying arithmetic functions to operators, such as addition, scalar multiplication,
multiplication, taking the adjoint, or controlling an operator. At the moment, such arithmetic is only implemented for
specific subclasses.

* Operators inheriting from :class:`~.Operator` support addition and scalar multiplication:

  >>> op = qp.PauliX(0) + 0.1 * qp.PauliZ(0)
  >>> op.name
  Hamiltonian
  >>> op
    (0.1) [Z0]
  + (1.0) [X0]

* Operators may define a hermitian conjugate:

  >>> qp.RX(1., wires=0).adjoint()
  RX(-1.0, wires=[0])

Creating legacy custom operators
################################

A custom operator can be created by inheriting from :class:`~.Operator` or one of its subclasses.

The following is an example for a custom gate that possibly flips a qubit and then rotates another qubit.
The custom operator defines a decomposition, which the devices can use (since it is unlikely that a device
knows a native implementation for ``FlipAndRotate``). It also defines an adjoint operator.

.. code-block:: python

    import pennylane2 as qp


    class FlipAndRotate(qp.operation.Operation):

        # This attribute tells PennyLane what differentiation method to use. Here
        # we request parameter-shift (or "analytic") differentiation.
        grad_method = "A"

        def __init__(self, angle, wire_rot, wire_flip=None, do_flip=False):

            # checking the inputs --------------

            if do_flip and wire_flip is None:
                raise ValueError("Expected a wire to flip; got None.")

            # note: we use the framework-agnostic math library since
            # trainable inputs could be tensors of different types
            shape = qp.math.shape(angle)
            if len(shape) > 1:
                raise ValueError(f"Expected a scalar angle; got angle of shape {shape}.")

            #------------------------------------

            # do_flip is not trainable but influences the action of the operator,
            # which is why we define it to be a hyperparameter
            self._hyperparameters = {
                "do_flip": do_flip
            }

            # we extract all wires that the operator acts on,
            # relying on the Wire class arithmetic
            all_wires = qp.wires.Wires(wire_rot) + qp.wires.Wires(wire_flip)

            # The parent class expects all trainable parameters to be fed as positional
            # arguments, and all wires acted on fed as a keyword argument.
            super().__init__(angle, wires=all_wires)

        @property
        def num_params(self):
            # if it is known before creation, define the number of parameters to expect here,
            # which makes sure an error is raised if the wrong number was passed
            return 1

        @staticmethod
        def compute_decomposition(angle, wires, do_flip):  # pylint: disable=arguments-differ
            # Overwriting this method defines the decomposition of the new gate, as it is
            # called by Operator.decomposition().
            # The general signature of this function is (*parameters, wires, **hyperparameters).
            op_list = []
            if do_flip:
                op_list.append(qp.PauliX(wires=wires[1]))
            op_list.append(qp.RX(angle, wires=wires[0]))
            return op_list

        def adjoint(self):
            # the adjoint operator of this gate simply negates the angle
            return FlipAndRotate(-self.parameters[0], self.wires[0], self.wires[1], do_flip=self.hyperparameters["do_flip"])

        @classmethod
        def _unflatten(cls, data, metadata):
            # as the class differs from the standard `__init__` call signature of
            # (*data, wires=wires, **hyperparameters), the _unflatten method that
            # must be defined as well
            # _unflatten recreates an operation from the serialized data and metadata of ``Operator._flatten``
            # copied_op = type(op)._unflatten(*op._flatten())
            wires = metadata[0]
            hyperparams = dict(metadata[1])
            return cls(data[0], wire_rot=wires[0], wire_flip=wires[1], do_flip=hyperparams['do_flip'])


The new gate can now be created as follows:

>>> op = FlipAndRotate(0.1, wire_rot="q3", wire_flip="q1", do_flip=True)
>>> op
FlipAndRotate(0.1, wires=['q3', 'q1'])
>>> op.decomposition()
[PauliX(wires=['q1']), RX(0.1, wires=['q3'])]
>>> op.adjoint()
FlipAndRotate(-0.1, wires=['q3', 'q1'])

Once the class has been created, you can run a suite of validation checks using :func:`~.testing.assert_valid`.
This function will warn you of some common errors in custom operators.

>>> qp.testing.assert_valid(op)

If the above operator omitted the ``_unflatten`` custom definition, it would raise:

.. code-block::


    TypeError: FlipAndRotate.__init__() got an unexpected keyword argument 'wires'


    The above exception was the direct cause of the following exception:

    AssertionError: FlipAndRotate._unflatten must be able to reproduce the original operation
    from (0.1,) and (Wires(['q3', 'q1']), (('do_flip', True),)). You may need to override
    either the _unflatten or _flatten method. 
    For local testing, try type(op)._unflatten(*op._flatten())


The new gate can be used with PennyLane devices.

``DefaultQubit`` first checks if the operator has a matrix using the :attr:`~.Operator.has_matrix` property.

- If the device registers support for an operation with the same name,
  PennyLane leaves the gate implementation up to the device. The device
  might have a hardcoded implementation, *or* it may refer to one of the
  numerical representations of the operator (such as :meth:`.Operator.matrix`).
  
- If the device does not support an operation, PennyLane will automatically
  decompose the gate using :meth:`.Operator.decomposition`.

.. code-block:: python

    from pennylane2 import numpy as np

    dev = qp.device("default.qubit", wires=["q1", "q2", "q3"])

    @qp.qnode(dev)
    def circuit(angle):
        FlipAndRotate(angle, wire_rot="q1", wire_flip="q1")
        return qp.expval(qp.PauliZ("q1"))

>>> a = np.array(3.14)
>>> circuit(a)
-0.9999987318946099

If all gates used in the decomposition have gradient recipes defined,
we can even compute gradients of circuits that use the new gate without any extra effort.

>>> qp.grad(circuit)(a)
-0.0015926529164868282

.. note::

    The example of ``FlipAndRotate`` is simple enough that one could write a function

    .. code-block:: python

        def FlipAndRotate(angle, wire_rot, wire_flip=None, do_flip=False):
            if do_flip:
                qp.PauliX(wires=wire_flip)
            qp.RX(angle, wires=wire_rot)

    and call it in the quantum function *as if it was a gate*.
    However, classes allow much more functionality, such as defining the adjoint gate above,
    defining the shape expected for the trainable parameter(s), or specifying gradient rules.

Defining special properties of an operator
##########################################

Apart from the main :class:`~.Operator` class, operators with special methods or representations
are implemented as subclasses :class:`~.Operation` and :class:`~.Channel`.

However, unlike many other frameworks, PennyLane does not use class
inheritance to define fine-grained properties of operators,
such as whether it is its own self-inverse, if it is diagonal,
or whether it can be decomposed into Pauli rotations. This avoids changing the inheritance structure
every time an application needs to query a new property.

Instead, PennyLane uses "attributes", which are bookkeeping classes that list operators
which fulfill a specific property.

For example, we can create a new attribute, ``pauli_ops``, like so:

>>> from pennylane2.ops.qubits.attributes import Attribute
>>> pauli_ops = Attribute(["PauliX", "PauliY", "PauliZ"])

We can check either a string or an Operation for inclusion in this set:

>>> qp.PauliX(0) in pauli_ops
True
>>> "Hadamard" in pauli_ops
False

We can also dynamically add operators to the sets at runtime. This is useful
for adding custom operations to the attributes such as ``composable_rotations``
and ``self_inverses`` that are used in compilation transforms. For example,
suppose you have created a new operation ``MyGate``, which you know to be its
own inverse. Adding it to the set, like so

>>> from pennylane2.ops.qubits.attributes import self_inverses
>>> self_inverses.add("MyGate")

Attributes can also be queried by devices to use special tricks that allow more efficient
implementations. The onus is on the contributors of new operators to add them to the right attributes.

.. note::

    The attributes for qubit gates are currently found in ``pennylane2/ops/qubit/attributes.py``.
    
    Included attributes are listed in the ``Operation``
    `documentation <https://pennylane.readthedocs.io/en/latest/code/qp_operation.html#operation-attributes>`__.

Adding your new operator to PennyLane
#####################################

If you want PennyLane to natively support your new operator, you have to make a Pull Request that adds it
to the appropriate folder in ``pennylane2/ops/``. The
tests are added to a file of a similar name and location in ``tests/ops/``. If your operator defines an
ansatz, add it to the appropriate subfolder in ``pennylane2/templates/``.

The new operation may have to be imported in the module's ``__init__.py`` file in order to be imported correctly.

Make sure that all hyperparameters and errors are tested, and that the parameters can be passed as
tensors from all supported autodifferentiation frameworks.

Don't forget to also add the new operator to the documentation in the ``docs/introduction/operations.rst`` file, or to
the template gallery if it is an ansatz. The latter is done by adding a ``gallery-item``
to the correct section in ``doc/introduction/templates.rst``:

.. code-block::

  .. gallery-item::
    :link: ../code/api/pennylane2.templates.<templ_type>.MyNewTemplate.html
    :description: MyNewTemplate
    :figure: ../_static/templates/<templ_type>/my_new_template.png

.. note::

  This loads the image of the template added to ``doc/_static/templates/test_<templ_type>/``. Make sure that
  this image has the same dimensions and style as other template icons in the folder.

Here are a few more tips for adding operators:

* *Choose the name carefully.* Good names tell the user what the operator is used for,
  or what architecture it implements. Ask yourself if a gate of a similar name could
  be added soon in a different context.

* *Write good docstrings.* Explain what your operator does in a clear docstring with ample examples.
  You find more about Pennylane standards in the guidelines on :doc:`/development/guide/documentation`.

* *Efficient representations.* Try to implement representations as efficiently as possible, since they may
  be constructed several times.

* *Input checks.* Checking the inputs of the operation introduces an overhead and clashes with tools like
  just-in-time compilation. Find a balance of adding meaningful sanity checks (such as for the shape of tensors),
  but keeping them to a minimum.
