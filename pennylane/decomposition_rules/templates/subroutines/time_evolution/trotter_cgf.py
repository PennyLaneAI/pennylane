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

"""Symbolic decomposition rules for templates.subroutines.time_evolution.trotter_cgf."""

import numpy as np

from pennylane.decomposition import add_decomps, register_condition, register_resources
from pennylane.decomposition_rules.op_math.controlled2 import flip_zero_control
from pennylane.ops import RZ, PhaseShift
from pennylane.templates.subroutines.time_evolution._trotter_utils import _run_trotter_steps
from pennylane.templates.subroutines.time_evolution.trotter_cgf import (
    _CGF_HELPERS,
    _cgf_resource_counts,
    _energy_shift,
)


def _controlled_trotter_cgf_standard_resources(  # pylint: disable=unused-argument
    base,
    control_wires,
    control_values,
    work_wires,
    work_wire_type,
):
    return _cgf_resource_counts(
        base.arguments["num_trotter_steps"],
        base.arguments["hamiltonian"],
        has_control=True,
        double_phase=base.arguments["double_phase"],
    )


@register_condition(lambda base, control_wires, *_, **__: len(control_wires) == 1)
@register_resources(
    _controlled_trotter_cgf_standard_resources,
    exact=False,
    name="controlled_compressed_factorized_steps",
)
def controlled_trotter_cgf_standard(
    base,
    control_wires,
    control_values,  # pylint: disable=unused-argument
    work_wires,  # pylint: disable=unused-argument
    work_wire_type,  # pylint: disable=unused-argument
):
    """Decompose ``C(TrotterCGF)`` using the ``controlled_compressed_factorized_steps`` strategy."""
    evolution_time = base.arguments["evolution_time"]
    num_trotter_steps = base.arguments["num_trotter_steps"]
    hamiltonian = base.arguments["hamiltonian"]
    wires = base.arguments["wires"]
    double_phase = base.arguments["double_phase"]

    if num_trotter_steps == 0:
        return

    phi = (_energy_shift(hamiltonian) * evolution_time) % (4 * np.pi)
    hamiltonian = hamiltonian.normalize_leaf_determinant().align_one_body_leaf()

    if double_phase:
        # Double-phase (Fig. 6 https://arxiv.org/abs/2506.15784) circuit: each full-time diagonal block is CNOT-sandwiched by
        # the control wire, so the bare rotations give control-0 / control-1 branches
        # e^{-i(H - s)t} / e^{+i(H - s)t}, where s = _energy_shift is the identity part of H.
        # We apply the energy shift explicitly and symmetrically as RZ(2*phi) on the control
        # wire (= diag(e^{-i s t}, e^{+i s t})), making the branches exactly the full-time
        # e^{-iHt} / e^{+iHt}.
        _run_trotter_steps(
            evolution_time,
            num_trotter_steps,
            hamiltonian,
            wires,
            control_wires,
            True,
            **_CGF_HELPERS,
        )
        RZ(2 * phi, control_wires)
        return

    # Genuine controlled unitary: control each diagonal rotation at the full angle (basis
    # rotations stay uncontrolled and telescope to the identity in the control-0 branch),
    # and apply the global phase as controlled-GlobalPhase(phi) = PhaseShift(-phi).
    _run_trotter_steps(
        evolution_time,
        num_trotter_steps,
        hamiltonian,
        wires,
        control_wires,
        False,
        **_CGF_HELPERS,
    )
    PhaseShift(-phi, control_wires)


add_decomps(
    "C(TrotterCGF)",
    flip_zero_control(
        controlled_trotter_cgf_standard, name="controlled_compressed_factorized_steps"
    ),
)
