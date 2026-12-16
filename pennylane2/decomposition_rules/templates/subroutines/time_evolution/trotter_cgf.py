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


"""Built-in decomposition rules for templates.subroutines.time_evolution.trotter_cgf."""

from collections import defaultdict

import numpy as np

from pennylane2 import math
from pennylane2.control_flow import for_loop
from pennylane2.decomposition import add_decomps, register_condition, register_resources
from pennylane2.decomposition_rules.op_math.controlled2 import flip_zero_control
from pennylane2.ops import CNOT, CRZ, RZ, GlobalPhase, IsingZZ, PhaseShift
from pennylane2.ops.op_math import ctrl
from pennylane2.templates.subroutines.qchem.basis_rotation import BasisRotation
from pennylane2.templates.subroutines.time_evolution.trotter_cgf import TrotterCGF
from pennylane2.typing import Float, Wire

from ._trotter_utils import (
    _apply_fused_one_body,
    _emit_one_body_rz,
    _fused_one_body_resource_counts,
    _fused_one_body_unitary,
    _run_trotter_steps,
)


def _mode_registers(wires, num_modes, n_states):
    """Split the mode-major system wires into one register per mode."""
    return [wires[l * n_states : (l + 1) * n_states] for l in range(num_modes)]


def _apply_system_basis_rotation(U, wires):
    """Apply a fragment's per-mode basis rotations on the mode registers."""
    num_modes, n_states, _ = U.shape
    for U_l, mode_wires in zip(U, _mode_registers(wires, num_modes, n_states)):
        if math.is_tracer(U_l) or not np.allclose(U_l, np.eye(n_states)):
            BasisRotation(unitary_matrix=U_l, wires=mode_wires)


def _apply_two_body_diagonal(Z, wires, first_order_time_step, control_wires, double_phase):
    """Apply the two-body ``IsingZZ`` layer (base / double-phase / genuine controlled).

    Genuine control and double-phase are mutually exclusive constructions for a controlled
    ``IsingZZ``, chosen once here via ``double_phase``: genuine control uses
    ``ctrl(IsingZZ(...))`` on each term; double-phase instead shares *one* ``CNOT`` sandwich
    across every term touching a given ``wire_lp``, which is cheaper since ``IsingZZ`` itself
    stays uncontrolled either way.
    """
    num_modes = Z.shape[0]
    n_states = Z.shape[2]

    for l in range(1, num_modes):
        for m in range(l):  # strict lower triangle: l > m
            Z_lm = Z[l, m]

            @for_loop(n_states)
            def _p_loop(p, Z_lm=Z_lm, l=l, m=m):
                wire_lp = wires[l * n_states + p]

                # Symmetrization is already taken into account here.
                def _angle(q):
                    return 0.5 * Z_lm[p, q] * first_order_time_step

                if double_phase:

                    @for_loop(n_states)
                    def _q_loop(q, wire_lp=wire_lp, m=m):
                        wire_mq = wires[m * n_states + q]
                        IsingZZ(_angle(q), [wire_lp, wire_mq])

                    CNOT([control_wires[0], wire_lp])
                    _q_loop()  # pylint: disable=no-value-for-parameter
                    CNOT([control_wires[0], wire_lp])
                else:

                    @for_loop(n_states)
                    def _q_loop(q, wire_lp=wire_lp, m=m):
                        wire_mq = wires[m * n_states + q]
                        angle = _angle(q)
                        zz_wires = [wire_lp, wire_mq]
                        if len(control_wires) == 0:
                            IsingZZ(angle, zz_wires)
                        else:
                            ctrl(IsingZZ(angle, zz_wires), control=control_wires)

                    _q_loop()  # pylint: disable=no-value-for-parameter

            _p_loop()  # pylint: disable=no-value-for-parameter


def _apply_one_body_diagonal(Z_one_body, wires, first_order_time_step, control_wires, double_phase):
    """Apply the one-body ``RZ`` layer (base / double-phase / genuine controlled)."""
    num_modes = Z_one_body.shape[0]
    n_states = Z_one_body.shape[2]

    @for_loop(num_modes)
    def mode_loop(l):

        @for_loop(n_states)
        def modal_loop(p):
            wire_lp = wires[l * n_states + p]
            # One-body prefactor derivation:
            #   n^l_p = (I - Z_{l,p}) / 2  ->  Z-piece has coefficient -eps/2
            #   target operator: exp(-i eps n t) has Z-piece exp(+i eps t / 2 Z)
            #     which equals RZ(-eps t).
            #   This fragment is visited ONCE per Trotter step, at duration
            #     first_order_time_step = dt_trotter / 2, so to accumulate a total
            #     RZ angle of -eps * dt_trotter we need angle-per-step
            #     = -eps * dt_trotter = -2 * eps * first_order_time_step. So alpha_oneB = -2.
            angle = -2.0 * Z_one_body[l, l, p, p] * first_order_time_step
            _emit_one_body_rz(angle, wire_lp, control_wires, double_phase)

        modal_loop()  # pylint: disable=no-value-for-parameter

    mode_loop()  # pylint: disable=no-value-for-parameter


def _fused_one_body(hamiltonian, time_step):
    """Qfunc ``(wires, control_wires, double_phase)`` applying the fused one-body block, one
    single-particle rotation per mode."""
    unitaries = _fused_one_body_unitary(
        hamiltonian.leaf_tensors, math.einsum("llpp->lp", hamiltonian.core_tensors[0]), time_step
    )
    num_modes, n_states, _ = unitaries.shape

    def apply_fused_one_body(wires, control_wires, double_phase):  # pylint: disable=unused-argument
        _apply_fused_one_body(unitaries, _mode_registers(wires, num_modes, n_states), control_wires)

    return apply_fused_one_body


def _one_body_trace(hamiltonian):
    """Sum of the one-body energies, :math:`\\sum_{l,p} \\epsilon_{lp}`."""
    # Nested traces over axes (-2, -1) twice pick out the (l == m, p == q) entries.
    return math.trace(
        math.trace(hamiltonian.core_tensors[0], axis1=-2, axis2=-1),
        axis1=-2,
        axis2=-1,
    )


def _energy_shift(hamiltonian):
    """Zero-of-energy shift applied as a ``GlobalPhase`` (or control ``RZ``)."""
    return hamiltonian.nuc_constant + _one_body_trace(hamiltonian) / 2


_CGF_HELPERS = {
    "apply_system_basis_rotation": _apply_system_basis_rotation,
    "apply_two_body_diagonal": _apply_two_body_diagonal,
    "apply_one_body_diagonal": _apply_one_body_diagonal,
}


def _cgf_resource_counts(num_trotter_steps, hamiltonian, has_control, double_phase=False):
    """Shared (upper-bound) gate counts for the base and controlled CGF circuits.

    The exact gate count can be lower at runtime because fragments whose basis rotation
    happens to be the identity are skipped when the Hamiltonian data is concrete (not
    traced); this estimate assumes no such fragment is skipped.
    """
    if num_trotter_steps <= 0:
        return {}

    leaf_tensors = hamiltonian.leaf_tensors
    num_two_body_fragments = leaf_tensors.shape[0] - 1
    num_modes = leaf_tensors.shape[1]
    n_states = leaf_tensors.shape[2]
    fused = not has_control or double_phase

    resources = defaultdict(
        int,
        (
            _fused_one_body_resource_counts(num_trotter_steps, num_modes, n_states, has_control)
            if fused
            else {}
        ),
    )
    # The fused block saves two basis rotations per step and mode.
    num_sysrot_calls = 2 * (num_two_body_fragments - int(fused)) * num_trotter_steps + 2
    num_twobody_blocks = (2 * num_two_body_fragments - 1) * num_trotter_steps + 1
    num_onebody_blocks = num_trotter_steps
    num_pairs = num_modes * (num_modes - 1) // 2
    num_twobody_rotations = num_twobody_blocks * num_pairs * n_states**2
    num_onebody_rotations = num_onebody_blocks * num_modes * n_states

    # NOTE: 'BasisRotation' decomposes differently depending on the dtype of the unitary matrix.
    dtype_leaf, _ = math.get_abstract_and_cast_dtype(leaf_tensors)
    sysrot_key = BasisRotation(dtype_leaf[n_states, n_states], wires=Wire[n_states])
    resources[sysrot_key] += num_modes * num_sysrot_calls

    if not has_control:
        resources[IsingZZ] += num_twobody_rotations
        resources[GlobalPhase] += 1
    elif double_phase:
        # Double-phase (Fig. 6 https://arxiv.org/abs/2506.15784): ``IsingZZ`` on every two-body
        # term, plus one CNOT pair around each *two-body* block, plus an RZ on the control wire and
        # a GlobalPhase for the energy shift.
        resources[IsingZZ] += num_twobody_rotations
        resources[CNOT] += num_twobody_blocks * num_pairs * 2 * n_states
        resources[RZ] += 1
        resources[GlobalPhase] += 1
    else:
        # Genuine controlled: one-body ``CRZ(...)``, two-body ``ctrl(IsingZZ(...))``; the
        # global phase becomes a PhaseShift on the control wire. There are no bare IsingZZ/RZ gates.
        resources[CRZ] += num_onebody_rotations
        resources[ctrl(IsingZZ(Float, wires=Wire[2]), control=Wire[1])] += num_twobody_rotations
        resources[PhaseShift] += 1

    return dict(resources)


def _trotter_cgf_standard_resources(  # pylint: disable=unused-argument
    evolution_time,
    num_trotter_steps,
    hamiltonian,
    wires,
    double_phase,
):
    return _cgf_resource_counts(num_trotter_steps, hamiltonian, has_control=False)


@register_resources(
    _trotter_cgf_standard_resources, exact=False, name="compressed_factorized_steps"
)
# pylint: disable-next=unused-argument
def trotter_cgf_standard(evolution_time, num_trotter_steps, hamiltonian, wires, double_phase):
    # ``double_phase`` only affects the controlled decomposition; the base operator is
    # always the plain (uncontrolled) e^{-iHt} circuit.
    """Decompose ``TrotterCGF`` using the ``compressed_factorized_steps`` strategy."""
    if num_trotter_steps > 0:
        hamiltonian = hamiltonian.normalize_leaf_determinant().transpose_two_body_leaves()
        _run_trotter_steps(
            evolution_time,
            num_trotter_steps,
            hamiltonian,
            wires,
            (),
            **_CGF_HELPERS,
            apply_fused_one_body=_fused_one_body(hamiltonian, evolution_time / num_trotter_steps),
        )
        # The fused block implements the one-body identity part, so only the constant remains.
        phi = (hamiltonian.nuc_constant * evolution_time) % (4 * np.pi)
        GlobalPhase(phi)


add_decomps(TrotterCGF, trotter_cgf_standard)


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
def controlled_trotter_cgf_standard(  # pylint: disable=unused-argument
    base,
    control_wires,
    control_values,
    work_wires,
    work_wire_type,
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
    hamiltonian = hamiltonian.normalize_leaf_determinant().transpose_two_body_leaves()

    if double_phase:
        # Double-phase (Fig. 6 https://arxiv.org/abs/2506.15784) circuit: each full-time diagonal block is CNOT-sandwiched by
        # the control wire, so the bare rotations give control-0 / control-1 branches
        # e^{-i(H - s)t} / e^{+i(H - s)t}, where s = _energy_shift is the identity part of H.
        # We apply the energy shift explicitly and symmetrically as RZ(2*phi) on the control
        # wire (= diag(e^{-i s t}, e^{+i s t})), making the branches exactly the full-time
        # e^{-iHt} / e^{+iHt}. The fused one-body block implements the one-body identity part
        # E/2 = sum(eps)/2 itself, and its controlled particle-hole sandwich adds e^{-iEt} to the
        # control-1 branch, so the control phase we need, diag(e^{-i(s - E/2)t}, e^{i(s + E/2)t}),
        # is RZ(2*phi) up to e^{iEt/2}.
        _run_trotter_steps(
            evolution_time,
            num_trotter_steps,
            hamiltonian,
            wires,
            control_wires,
            True,
            **_CGF_HELPERS,
            apply_fused_one_body=_fused_one_body(hamiltonian, evolution_time / num_trotter_steps),
        )
        RZ(2 * phi, control_wires)
        GlobalPhase(-_one_body_trace(hamiltonian) * evolution_time / 2)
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
