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

r"""
.. currentmodule:: pennylane2

This module implements the infrastructure for PennyLane's graph-based decomposition system.

.. _decomps_rules:

Defining Decomposition Rules
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. currentmodule:: pennylane2.decomposition

.. autosummary::
    :toctree: api

    ~register_resources
    ~register_condition
    ~DecompositionRule
    ~Resources

A decomposition rule for an :class:`~pennylane2.core.operator.Operator2` is a quantum function
that implements a sub-circuit that is equivalent to the operator, with the same signature as the
operator's constructor. Use the :func:`~pennylane2.decomposition.register_resources` decorator
to declare the resource cost of the decomposition in terms of a gate count, and to turn such a
quantum function into a :class:`~pennylane2.decomposition.DecompositionRule` object.

The resource cost of a decomposition rule is specified as a dictionary mapping operator types
to their numbers of occurrences in the decomposition.

.. code-block:: python

    import pennylane2 as qp

    @qp.register_resources({qp.H: 2, qp.CZ: 1}, name="my_cnot")
    def my_cnot(wires):
        qp.H(wires=wires[1])
        qp.CZ(wires=wires)
        qp.H(wires=wires[1])

Use an abstract operator instance as the dictionary key when the operator has static or
compilable arguments, or when its data shapes or wire sizes are not fixed by its type. Supply
concrete values for static and compilable arguments, and abstract descriptors with fixed
data shapes and wire sizes for dynamic data and wires.

.. code-block:: python

    from pennylane2.typing import Complex, Float, Wire

    resources = {
        qp.QubitUnitary(Complex[4, 4], wires=Wire[2]): 1,
        qp.PauliRot(Float, "XYZ", wires=Wire[3]): 1,
    }

The unitary's matrix shape and wire size are fixed by ``Complex[4, 4]`` and ``Wire[2]``.
The Pauli rotation supplies the concrete value ``"XYZ"`` for its compilable ``pauli_word``
argument, while ``Float`` and ``Wire[3]`` describe its angle and wires without choosing an
angle value or wire labels. See the :doc:`typing module </code/qp_typing>` for these descriptors.

For resources that depend on the operator's arguments, pass a function returning a dictionary
of operator types or abstract instances and their counts. It takes the same arguments as the rule and
uses shapes, register sizes and compile-time values to determine the resources. See
:func:`~pennylane2.register_resources` for examples of resource functions and work-wire requirements.

.. _decomps_management:

Inspecting and Managing Decomposition Rules
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autosummary::
    :toctree: api

    ~add_decomps
    ~list_decomps
    ~exclude_decomps
    ~has_decomp
    ~inspect_decomps
    ~local_decomps
    ~register_signature
    ~signature_registry
    ~DecompCollection
    ~DecompRuleSet
    ~all_decomps

PennyLane maintains a global dictionary of decomposition rules. New decomposition rules can be
registered under an operator using ``add_decomps``, and ``list_decomps`` can be called to inspect
a list of known decomposition rules for a given operator. An operator can be
associated with multiple decomposition rules, and the one that leads to the most resource-efficient
decomposition towards a target gate set is chosen.

Integration with the Decompose Transform
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :func:`~pennylane2.transforms.decompose` transform uses the graph-based decomposition
algorithm to find resource-efficient decompositions towards a target gate set. Apply it to a
QNode within a workflow compiled with :func:`~pennylane2.qjit`.

.. code-block:: python

    @qp.qjit
    @qp.decompose(gate_set={qp.RX, qp.RY, qp.RZ, qp.CZ, qp.GlobalPhase})
    @qp.qnode(qp.device("lightning.qubit", wires=2))
    def circuit(theta):
        qp.CRX(theta, wires=[0, 1])
        return qp.state()

    state = circuit(0.5)

Inspect the gate counts after the transform with :func:`~pennylane2.estimate`.

>>> qp.estimate(circuit, target="user")(0.5).resources.quantum_operations
{'CZ': 2, 'RX': 2}

**Customizing Decompositions**

Define custom decomposition rules as explained in the :ref:`Defining Decomposition Rules <decomps_rules>`
section, and register them with :func:`~pennylane2.decomposition.add_decomps` before compiling
a circuit. The transform considers all registered rules and chooses a resource-efficient decomposition.
Use ``fixed_decomps`` to force a particular rule for an operator.

In the following example, ``isingxx_decomp`` will always be used to decompose ``qp.IsingXX``
gates; when it comes to ``qp.CNOT``, the system will choose the most efficient decomposition rule
among ``my_cnot1``, ``my_cnot2``, and all existing decomposition rules defined for ``qp.CNOT``.

.. code-block:: python

    @qp.register_resources({qp.CNOT: 2, qp.RX: 1}, name="isingxx_decomp")
    def isingxx_decomp(phi, wires):
        qp.CNOT(wires=wires)
        qp.RX(phi, wires=wires[0])
        qp.CNOT(wires=wires)

    @qp.register_resources({qp.H: 2, qp.CZ: 1}, name="my_cnot1")
    def my_cnot1(wires):
        qp.H(wires=wires[1])
        qp.CZ(wires=wires)
        qp.H(wires=wires[1])

    @qp.register_resources({qp.RY: 2, qp.CZ: 1, qp.Z: 2}, name="my_cnot2")
    def my_cnot2(wires):
        qp.RY(np.pi / 2, wires=wires[1])
        qp.Z(wires=wires[1])
        qp.CZ(wires=wires)
        qp.RY(np.pi / 2, wires=wires[1])
        qp.Z(wires=wires[1])

    qp.add_decomps(qp.IsingXX, isingxx_decomp)
    qp.add_decomps(qp.CNOT, my_cnot1, my_cnot2)

    @qp.qjit
    @qp.decompose(
        gate_set={qp.RX, qp.RZ, qp.CZ, qp.GlobalPhase},
        fixed_decomps={qp.IsingXX: isingxx_decomp},
    )
    @qp.qnode(qp.device("lightning.qubit", wires=2))
    def custom_circuit(theta):
        qp.CNOT(wires=[0, 1])
        qp.IsingXX(theta, wires=[0, 1])
        return qp.state()

    state = custom_circuit(0.5)

The registered rules are available globally. See
:ref:`Inspecting and Managing Decomposition Rules <decomps_management>` for details.

Graph-based Decomposition Solver
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autosummary::
    :toctree: api

    ~DecompositionGraph
    ~DecompGraphSolution

The decomposition graph is a directed graph of operators and decomposition rules. Dijkstra's
algorithm is used to explore the graph and find the most efficient decomposition of a given
operator towards a target gate set.
The :func:`~pennylane2.transforms.decompose` transform performs this optimization during compilation.

Utility Classes
~~~~~~~~~~~~~~~

.. autosummary::
    :toctree: api

    ~DecompositionError
    ~gate_set.GateSet

Legacy API
~~~~~~~~~~

These helpers and :class:`~.CompressedResourceOp` provide legacy resource representations.
Declare resources with operator types and, where needed, abstract operator instances, as
described in :ref:`Defining Decomposition Rules <decomps_rules>`.

.. note::

    These legacy helpers and ``CompressedResourceOp`` will be removed in a future release.

.. autosummary::
    :toctree: api

    ~resource_rep
    ~controlled_resource_rep
    ~adjoint_resource_rep
    ~pow_resource_rep
    ~change_op_basis_resource_rep
    ~subroutine_resource_rep
    ~adjoint_subroutine_resource_rep
    ~change_op_basis_subroutine_resource_rep
    ~CompressedResourceOp

"""

from pennylane2.exceptions import DecompositionError
from .gate_set import GateSet
from .utils import (
    register_signature,
    signature_registry,
)
from .decomposition_graph import DecompositionGraph, DecompGraphSolution
from .resources import (
    Resources,
    resource_rep,
    controlled_resource_rep,
    adjoint_resource_rep,
    pow_resource_rep,
    CompressedResourceOp,
    change_op_basis_resource_rep,
    subroutine_resource_rep,
    adjoint_subroutine_resource_rep,
    change_op_basis_subroutine_resource_rep,
)
from .decomposition_rule import (
    register_resources,
    register_condition,
    DecompositionRule,
    DecompCollection,
)
from .global_registry import add_decomps, list_decomps, exclude_decomps, has_decomp, local_decomps
from .inspection import inspect_decomps
from .ruleset import DecompRuleSet
from .all_decomps import all_decomps
