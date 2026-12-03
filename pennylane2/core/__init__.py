# Copyright 2018-2026 Xanadu Quantum Technologies Inc.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The core abstractions of PennyLane.

Queuing
~~~~~~~

.. currentmodule:: pennylane2.core.queuing
.. autosummary::
    :toctree: api

    ~QueuingManager
    ~AnnotatedQueue

LegacyOperator Types
~~~~~~~~~~~~~~~~~~~~

.. currentmodule:: pennylane2.core.operator
.. autosummary::
    :toctree: api

    ~LegacyOperator
    ~Operator1
    ~Operator
    ~Operation
    ~Channel
    ~StatePrepBase

.. currentmodule:: pennylane2.core.operator

.. inheritance-diagram:: LegacyOperator Operation Channel StatePrepBase
    :parts: 1

Pauli Arithmetic
~~~~~~~~~~~~~~~~

.. currentmodule:: pennylane2.core.pauli
.. autosummary::
    :toctree: api

    ~PauliWord
    ~PauliSentence

Utility Functions
~~~~~~~~~~~~~~~~~

.. currentmodule:: pennylane2.core.apply

.. autosummary::
    :toctree: api

    ~apply

.. currentmodule:: pennylane2.core.operator

.. autosummary::
    :toctree: api

    ~abstractify

Measurements
~~~~~~~~~~~~

.. currentmodule:: pennylane2.core.measurements
.. autosummary::
    :toctree: api

    ~MeasurementProcess
    ~StateMeasurement
    ~SampleMeasurement
    ~MeasurementTransform

Shots
~~~~~

.. currentmodule:: pennylane2.core.shots
.. autosummary::
    :toctree: api

    ~Shots
    ~ShotCopies
    ~ShotsLike

Quantum Script
~~~~~~~~~~~~~~

.. currentmodule:: pennylane2.core.qscript
.. autosummary::
    :toctree: api

    ~QuantumScript
    ~QuantumScriptBatch
    ~QuantumScriptOrBatch
    ~make_qscript
    ~process_queue


Transforms
~~~~~~~~~~

.. currentmodule:: pennylane2.core.transforms
.. autosummary::
    :toctree: api

    ~Transform
    ~transform
    ~BoundTransform
    ~CompilePipeline


"""

from .apply import apply
from .queuing import QueuingManager, AnnotatedQueue
from .pauli import PauliWord, PauliSentence

from .operator import (
    Channel,
    Operation,
    LegacyOperator,
    Operator1,
    Operator,
    StatePrepBase,
    StatePrepBase2,
    abstractify,
    get_op_class_by_name,
)
from .measurements import (
    MeasurementProcess,
    StateMeasurement,
    SampleMeasurement,
    MeasurementTransform,
)
from .shots import Shots, ShotCopies, ShotsLike
from .qscript import (
    QuantumScript,
    QuantumScriptBatch,
    QuantumScriptOrBatch,
    make_qscript,
    process_queue,
)
from .transforms import transform, Transform, BoundTransform, CompilePipeline

__all__ = [
    "QueuingManager",
    "AnnotatedQueue",
    "apply",
    "LegacyOperator",
    "Operator1",
    "Operator",
    "Operation",
    "abstractify",
    "get_op_class_by_name",
    "Channel",
    "StatePrepBase",
    "StatePrepBase2",
    "PauliWord",
    "PauliSentence",
    "MeasurementProcess",
    "StateMeasurement",
    "SampleMeasurement",
    "MeasurementTransform",
    "Shots",
    "ShotCopies",
    "ShotsLike",
    "QuantumScript",
    "QuantumScriptBatch",
    "QuantumScriptOrBatch",
    "make_qscript",
    "process_queue",
    "transform",
    "Transform",
    "BoundTransform",
    "CompilePipeline",
]
