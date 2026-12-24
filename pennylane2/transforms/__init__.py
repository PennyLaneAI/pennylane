# Copyright 2018-2024 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
This subpackage contains PennyLane transforms and their building blocks.

.. currentmodule:: pennylane2

.. _transform_library:

Transforms for circuit optimization
-----------------------------------

A collection of ready-to-use compilation passes are available in PennyLane that optimize the
circuit, be it by reducing gate counts, interchanging operations for other operations, or more.

Basic circuit compilation tasks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A set of transforms to perform basic circuit compilation tasks.

.. autosummary::
    :toctree: api

    ~transforms.cancel_inverses
    ~transforms.combine_global_phases
    ~transforms.decompose
    ~transforms.disentangle_cnot
    ~transforms.disentangle_swap
    ~transforms.merge_rotations

Compilation passes for Clifford+T decomposition and Pauli-based computation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

These compilation passes decompose or manipulate quantum circuits in the
`Clifford+T basis <https://pennylane.ai/compilation/clifford-t-gate-set>`_ or in the
`Pauli-based computation model <https://pennylane.ai/compilation/pauli-based-computation>`__.

.. autosummary::
    :toctree: api

    ~gridsynth
    ~transforms.ppm_compilation
    ~transforms.to_ppr
    ~transforms.commute_ppr
    ~transforms.push_single_qubit_cliffords
    ~transforms.ppr_to_ppm
    ~transforms.merge_ppr_ppm
    ~transforms.reduce_t_depth
    ~transforms.decompose_arbitrary_ppr

Instead of a full transform, rotations can also be decomposed into Clifford+T-friendly
arithmetic via a `phase gradient state <https://pennylane.ai/compilation/phase-gradient>`__,
using the phase-gradient decomposition rules in :mod:`pennylane2.decomposition_rules` with the
graph-based decomposition system.

Compilation passes for other intermediate representations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Intermediate representations (IRs) are alternative representations of quantum circuits, typically
offering a more efficient classical description for special classes of circuits. The following
functions produce intermediate representations of quantum circuits, or use them internally to
produce a new quantum circuit:

.. autosummary::
    :toctree: api

    ~transforms.parity_synth

In addition, there are the following utility functions to traverse a graph:

.. currentmodule:: pennylane2.transforms
.. autosummary::
    :toctree: api

    intermediate_reps.postorder_traverse
    intermediate_reps.preorder_traverse

Transforms for circuit pre/post-processing and other utilities
--------------------------------------------------------------

The following transforms are useful for multiple purposes such as circuit preprocessing, getting
information from a circuit, and more.

.. currentmodule:: pennylane2
.. autosummary::
    :toctree: api

    ~batch_partial
    ~transforms.split_to_single_terms

The following transforms only accept QNodes, and return new transformed functions that compute the
desired quantity.

.. currentmodule:: pennylane2
.. autosummary::
    :toctree: api

    ~draw
    ~draw_mpl
    ~draw_graph

There are additional utility functions and decompositions available that assist with both transforms
and decompositions within the larger PennyLane codebase.

.. autosummary::
    :toctree: api

    ~transforms.pattern_matching

Chaining circuit transforms together
------------------------------------

Multiple transforms can be chained together into a compile pipeline. See :ref:`composing_transforms`
for more details.

.. autosummary::
    :toctree: api

    ~CompilePipeline

Custom transforms
-----------------

``qp.transform`` can be used to define custom transformations that work with PennyLane QNodes and
quantum functions; such transformations can map a circuit to one or many new circuits alongside
associated classical post-processing.

.. autosummary::
    :toctree: api

    ~transform

Transforms developer classes
----------------------------

.. currentmodule:: pennylane2
.. autosummary::
    :toctree: api

    ~transforms.core.BoundTransform
    ~transforms.core.Transform

.. _transforms:

Transforming circuits in PennyLane2
-----------------------------------

A quantum transform is a crucial concept in PennyLane2, and refers to mapping a quantum
circuit to one or more circuits, alongside a classical post-processing function.
Once a transform is registered with PennyLane, the transformed circuits will be executed,
and the classical post-processing function automatically applied to the outputs.
For example, transforms can cancel adjacent inverse gates, merge rotations, or decompose
operations into a target gate set.

.. note::

    For examples of built-in transforms that come with PennyLane, see the
    :doc:`/introduction/compiling_circuits` documentation.

Transforms can be applied on QNodes using the decorator syntax:

.. code-block:: python

    dev = qp.device("lightning.qubit", wires=2)

    @qp.qjit
    @qp.transforms.cancel_inverses
    @qp.qnode(dev)
    def circuit(x):
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=0)
        qp.RX(x, wires=1)
        return qp.expval(qp.Z(1))

Passing arguments to transforms
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

We can pass additional arguments to a transform that accepts them, which binds them with
the transform, creating a :class:`~pennylane2.transforms.core.BoundTransform`, which can
then be applied on a ``QNode``. In the following example, we pass the keyword argument
``gate_set={"RX", "RZ", "CNOT", "GlobalPhase"}`` to the :func:`~.transforms.decompose`
transform, which decomposes the operations in a circuit into the given gate set.

.. code-block:: python

    dev = qp.device("lightning.qubit", wires=2)

    @qp.qjit
    @qp.transforms.decompose(gate_set={"RX", "RZ", "CNOT", "GlobalPhase"})
    @qp.qnode(dev)
    def circuit(x):
        qp.Hadamard(wires=0)
        qp.CRX(x, wires=[0, 1])
        return qp.expval(qp.Z(1))

.. _composing_transforms:

Composability of transforms
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Transforms are inherently composable on a :class:`~.QNode`, meaning that transforms
with compatible post-processing functions can be successively applied to QNodes. For
example, this allows for the application of multiple compilation passes on a QNode
to maximize gate reduction before execution.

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

In this example, ``cancel_inverses`` is applied first, which will remove the two Hadamard
gates and the two Pauli X gates. Subsequently, ``merge_rotations`` will be applied, which
will merge the two RX rotations into a single RX gate.

Alternatively, multiple transforms can be chained together to create a :class:`~.CompilePipeline`:

>>> pipeline = qp.transforms.cancel_inverses + qp.transforms.merge_rotations
>>> print(pipeline)
CompilePipeline(
  [0] cancel_inverses(),
  [1] merge_rotations()
)

The :class:`~.CompilePipeline` can also be applied on a ``QNode``, which will transform the
circuit with each pass within the pipeline sequentially.

.. code-block:: python

    @qp.qjit
    @pipeline
    @qp.qnode(device=dev)
    def circuit(x, y):
        qp.X(wires=0)
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=0)
        qp.X(wires=0)
        qp.RX(x, wires=0)
        qp.RX(y, wires=0)
        return qp.expval(qp.Z(0))

Additional information
----------------------

Explore practical examples of transforms focused on compiling circuits in the
:doc:`compiling circuits documentation </introduction/compiling_circuits>`. For gradient transforms,
refer to the examples in the :doc:`gradients documentation <../code/qp_gradients>`. Finally,
for a comprehensive overview of transforms and core functionalities, consult the
:doc:`summary above <../code/qp_transforms>`.

"""

# Leave as alias for backwards-compatibility
from pennylane2.core.qscript import make_qscript as make_tape
from pennylane2.core.transforms import CompilePipeline, transform, Transform
from pennylane2.exceptions import TransformError
from pennylane2._entry_points_utils import _setup_entry_points

# Import the decorators first to prevent circular imports when used in other transforms
from .batch_params import batch_params
from .batch_input import batch_input
from .batch_partial import batch_partial
from .convert_to_numpy_parameters import convert_to_numpy_parameters
from .compile import compile

from .decompositions import (
    clifford_t_decomposition,
    gridsynth,
)
from .defer_measurements import defer_measurements
from .diagonalize_measurements import diagonalize_measurements
from .dynamic_one_shot import dynamic_one_shot, is_mcm
from .sign_expand import sign_expand
from .split_non_commuting import split_non_commuting
from .split_to_single_terms import split_to_single_terms
from .combine_global_phases import combine_global_phases
from .push_single_qubit_cliffords import push_single_qubit_cliffords
from .resolve_dynamic_wires import resolve_dynamic_wires

from .optimization import (
    cancel_inverses,
    commute_controlled,
    merge_rotations,
    single_qubit_fusion,
    merge_amplitude_embedding,
    remove_barrier,
    undo_swaps,
    pattern_matching,
    pattern_matching_optimization,
    match_controlled_iX_gate,
    match_relative_phase_toffoli,
)
from .qmc import apply_controlled_Q, quantum_monte_carlo
from .unitary_to_rot import unitary_to_rot
from .commutation_dag import (
    commutation_dag,
    CommutationDAG,
    CommutationDAGNode,
)
from .transpile import transpile
from .zx import (
    to_zx,
    from_zx,
)
from .broadcast_expand import broadcast_expand
from .decompose import _tape_decompose, decompose
from .intermediate_reps import (
    parity_matrix,
    phase_polynomial,
    rowcol,
)
from .decomp_inspector import decomp_inspector, DecompGraphInspector

__all__, __getattr__, __dir__ = _setup_entry_points(__name__, "pennylane2.transforms")
