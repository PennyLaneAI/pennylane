# Copyright 2026 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

r"""Built-in decomposition rules, organized like their operator and template modules.

The modules directly beneath this package mirror :mod:`pennylane2.ops`, and the
``templates`` branch mirrors :mod:`pennylane2.templates`.
The drawing-specific ``LabelledOp`` rule remains in :mod:`pennylane2.drawer.label`.
Rules are loaded automatically when PennyLane is imported.
Use :func:`pennylane2.list_decomps` to retrieve the registered rules for an operator.
Import operator-specific rules and helpers from their corresponding rule modules.

.. currentmodule:: pennylane2.decomposition_rules

.. rubric:: Built-in rules

.. autosummary::

    qubit
    op_math
    common
    null_decomp
    identity
    meta
    templates
    phase_gradient

.. rubric:: Decomposition algorithms

.. autosummary::

    one_qubit_decomposition
    two_qubit_decomposition
    multi_qubit_decomposition
    ctrl_decomp_bisect
    ctrl_decomp_zyz

.. rubric:: Phase-gradient rules

Decompose rotations into Clifford+T-friendly arithmetic via a
`phase gradient state <https://pennylane.ai/compilation/phase-gradient>`__:

.. autosummary::
    :toctree: api

    make_rz_to_phase_gradient_decomp
    make_crz_to_phase_gradient_decomp
    make_rzlayer_to_phase_gradient_decomp
    make_selectpaulirot_to_phase_gradient_decomp
    make_aqft_to_phase_gradient_decomp
    make_phase_gradient_distillation_decomp
    phase_gradient_precision_stats
"""

from .common import null_decomp
from .qubit.matrix_ops import (
    one_qubit_decomposition,
    two_qubit_decomposition,
    multi_qubit_decomposition,
)
from .op_math.controlled_qubit_unitary import ctrl_decomp_bisect, ctrl_decomp_zyz
from . import identity, meta, op_math, qubit, templates
from . import phase_gradient
from .phase_gradient import (
    make_aqft_to_phase_gradient_decomp,
    make_crz_to_phase_gradient_decomp,
    make_phase_gradient_distillation_decomp,
    make_rz_to_phase_gradient_decomp,
    make_rzlayer_to_phase_gradient_decomp,
    make_selectpaulirot_to_phase_gradient_decomp,
    phase_gradient_precision_stats,
    phase_gradient_state_prep_to_clifford_t,
    phase_gradient_state_prep_to_ppr,
    validate_phase_gradient_wires,
)

__all__ = [
    "common",
    "identity",
    "meta",
    "null_decomp",
    "qubit",
    "templates",
    "phase_gradient",
    "make_aqft_to_phase_gradient_decomp",
    "make_crz_to_phase_gradient_decomp",
    "make_phase_gradient_distillation_decomp",
    "make_rz_to_phase_gradient_decomp",
    "make_rzlayer_to_phase_gradient_decomp",
    "make_selectpaulirot_to_phase_gradient_decomp",
    "phase_gradient_precision_stats",
    "phase_gradient_state_prep_to_clifford_t",
    "phase_gradient_state_prep_to_ppr",
    "validate_phase_gradient_wires",
    "one_qubit_decomposition",
    "two_qubit_decomposition",
    "multi_qubit_decomposition",
    "ctrl_decomp_bisect",
    "ctrl_decomp_zyz",
    "op_math",
]
