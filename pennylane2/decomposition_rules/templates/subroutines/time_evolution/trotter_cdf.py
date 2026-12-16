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


"""Built-in decomposition rules for templates.subroutines.time_evolution.trotter_cdf."""

from collections import defaultdict
from functools import partial

import numpy as np

from pennylane2 import math
from pennylane2.capture import hint
from pennylane2.control_flow import for_loop
from pennylane2.decomposition import add_decomps, register_condition, register_resources
from pennylane2.decomposition_rules.op_math.controlled2 import (
    flip_zero_control,
    many_zeroed_work_wires,
)
from pennylane2.ops import CNOT, CRZ, RZ, GlobalPhase, IsingZZ, PhaseShift
from pennylane2.ops.op_math import adjoint, ctrl
from pennylane2.templates.subroutines.arithmetic.temporary_and import TemporaryAND
from pennylane2.templates.subroutines.multix import MultiX
from pennylane2.templates.subroutines.qchem.basis_rotation_pair import BasisRotationPair
from pennylane2.templates.subroutines.rz_layer import RZLayer
from pennylane2.templates.subroutines.time_evolution.trotter_cdf import TrotterCDF
from pennylane2.typing import Bool, Complex, Float, Wire
from pennylane2.wires import validate_no_wire_overlaps

from ._trotter_utils import (
    _controlled_particle_hole,
    _controlled_particle_hole_resource_counts,
    _emit_one_body_rz,
    _fused_one_body_unitary,
    _run_trotter_steps,
)


def _apply_basis_rotation_pair(U, wires, work_wires=()):
    """Apply a fragment's basis rotation on both spin channels as one ``BasisRotationPair``,
    which may use the clean ``work_wires``. It is skipped only if ``U`` is concrete (not traced)
    and equal to the identity."""
    if math.is_tracer(U) or not np.allclose(U, np.eye(len(U))):
        BasisRotationPair(U, wires[::2], wires[1::2], work_wires=work_wires)


def _apply_two_body_diagonal(Z, wires, first_order_time_step, control_wires, double_phase):
    r"""Apply the two-body ``IsingZZ`` layer (base / double-phase / genuine controlled).

    Genuine control and double-phase are mutually exclusive constructions for a controlled
    ``IsingZZ``, chosen once here via ``double_phase``: genuine control uses
    ``ctrl(IsingZZ(...))`` on each term; double-phase instead shares *one* ``CNOT`` sandwich
    across every term touching a given ``wire_idx0``, which is cheaper since ``IsingZZ`` itself
    stays uncontrolled either way.
    """
    num_cas = Z.shape[0]

    def _angle(wire_idx0, wire_idx1):
        # Two-body prefactor. In the fragment basis the generator is a sum over distinct wire
        # pairs (w, w') with coupling lambda = core_tensors[l][p, q] for their orbitals p, q.
        # With n = (I - Z)/2, the Z_w Z_w' piece of lambda n_w n_w' is (lambda/4) Z_w Z_w', and
        # exp(-i (lambda/4) Z_w Z_w' tau) = IsingZZ(lambda tau / 2) since
        # IsingZZ(theta) = exp(-i theta Z Z / 2). Each fragment is visited at
        # tau = first_order_time_step = dt_trotter / 2, so the angle per visit is
        #   IsingZZ(lambda tau / 2) = IsingZZ(0.5 * lambda * first_order_time_step),
        # i.e. beta_twoB = 0.5. The two visits per Trotter step accumulate
        # IsingZZ(lambda * dt_trotter / 2), i.e. IsingZZ(lambda t / 2) over the full evolution.
        return 0.5 * Z[wire_idx0 // 2, wire_idx1 // 2] * first_order_time_step

    def zz_rotations(wire_idx0):
        if double_phase:

            @for_loop(wire_idx0 + 1, 2 * num_cas)
            def _zz_rotations(wire_idx1):
                IsingZZ(_angle(wire_idx0, wire_idx1), [wires[wire_idx0], wires[wire_idx1]])

            CNOT([control_wires[0], wires[wire_idx0]])
            _zz_rotations()  # pylint: disable=no-value-for-parameter
            CNOT([control_wires[0], wires[wire_idx0]])
        else:

            @for_loop(wire_idx0 + 1, 2 * num_cas)
            def _zz_rotations(wire_idx1):
                angle = _angle(wire_idx0, wire_idx1)
                zz_wires = [wires[wire_idx0], wires[wire_idx1]]
                if len(control_wires) == 0:
                    IsingZZ(angle, zz_wires)
                else:
                    ctrl(IsingZZ(angle, zz_wires), control=control_wires)

            _zz_rotations()  # pylint: disable=no-value-for-parameter

    for wire_idx0 in range(2 * num_cas - 1):
        zz_rotations(wire_idx0)


def _apply_one_body_diagonal(  # pylint: disable=too-many-arguments
    Z_one_body, wires, first_order_time_step, control_wires, double_phase, work_wires=()
):
    """Apply the one-body layer as one ``RZLayer`` on the two wires of each orbital
    (base / double-phase / genuine controlled).

    With a control, a ``C(MultiX)`` from the control onto all wires flips the sign of the
    rotations in the control-1 branch, so that the ``RZLayer`` operators stay uncontrolled.
    Under double phase, it encloses the layer, which turns each rotation into the ``IsingZZ`` of
    ``_emit_one_body_rz``. Under genuine control, it encloses a layer by minus half the angle
    after a layer by half the angle, which turns each rotation into the ``CRZ`` of
    ``_emit_one_body_rz``.
    """

    def _layer(scale):
        def _orbital(p):
            # One-body prefactor derivation (identical to CGF).
            #   n_p = (I - Z_p) / 2  ->  the Z-piece of eps n_p has coefficient -eps/2.
            #   target operator exp(-i eps n_p t) has Z-piece exp(+i eps t / 2 Z) = RZ(-eps t).
            #   The one-body fragment is visited ONCE per Trotter step, at duration
            #   first_order_time_step = dt_trotter / 2, so to accumulate a total RZ angle of
            #   -eps * dt_trotter we need angle-per-step = -2 * eps * first_order_time_step,
            #   i.e. alpha_oneB = -2.
            angle = -2.0 * scale * Z_one_body[p, p] * first_order_time_step
            RZLayer(angle, [wires[2 * p], wires[2 * p + 1]], work_wires)

        for_loop(Z_one_body.shape[0])(_orbital)()

    if len(control_wires) == 0:
        _layer(1.0)
        return

    def _flip():
        ctrl(MultiX([1] * len(wires), wires), control=control_wires[0])

    if double_phase:
        _flip()
        _layer(1.0)
        _flip()
        return
    _layer(0.5)
    _flip()
    _layer(-0.5)
    _flip()


def _fused_one_body(hamiltonian, time_step, work_wires=()):
    """Qfunc ``(wires, control_wires, double_phase)`` applying the fused one-body block, the same
    single-particle rotation on the alpha and beta spin channels, as one ``BasisRotationPair``
    that may use the clean ``work_wires``. For the double-phase circuit, it is sandwiched by the
    controlled particle-hole transformation on both spin channels."""
    unitary = _fused_one_body_unitary(
        hamiltonian.leaf_tensors, math.diag(hamiltonian.core_tensors[0]), time_step
    )

    def apply_fused_one_body(wires, control_wires, double_phase):  # pylint: disable=unused-argument
        registers = (wires[::2], wires[1::2])
        for register in registers:
            _controlled_particle_hole(register, control_wires)
        BasisRotationPair(unitary, *registers, work_wires=work_wires)
        for register in registers:
            _controlled_particle_hole(register, control_wires)

    return apply_fused_one_body


def _apply_two_body_diagonal_with_work_wires(  # pylint: disable=too-many-arguments
    Z, wires, first_order_time_step, control_wires, double_phase, work_wires
):
    """Combine each orbital pair's four ZZ rotations using clean work wires.

    CNOTs store each orbital's alpha/beta parity on its beta wire. For p<q, an AND
    selects the two zero parities and a CRZ supplies the phase. Standard control
    shares the AND of the external control and the first orbital's zero parity
    across the inner loop. The work wires and original system basis are restored
    at the end of the layer.
    """
    # pylint: disable=no-value-for-parameter
    assert len(control_wires) <= 1, "The work-wire decomposition supports at most one control wire."
    num_orbitals = Z.shape[0]
    standard_control = len(control_wires) > 0 and not double_phase

    @for_loop(num_orbitals)
    def orbital_parity_cnots(orbital):
        CNOT([wires[2 * orbital], wires[2 * orbital + 1]])

    @for_loop(num_orbitals)
    def same_orbital_rotations(orbital):
        _emit_one_body_rz(
            0.5 * Z[orbital, orbital] * first_order_time_step,
            wires[2 * orbital + 1],
            control_wires,
            double_phase,
        )

    @for_loop(num_orbitals - 1)
    def orbital_pairs(p):
        # The inner loop visits N-1, ..., 1 pairs, averaging N/2 iterations.
        @hint({"num-iters": num_orbitals / 2})
        @for_loop(p + 1, num_orbitals)
        def pair(q):
            if standard_control:
                pair_and_wires = [work_wires[0], wires[2 * q + 1], work_wires[1]]
                control_values = (1, 0)
                rotation_control = work_wires[1]
            else:
                pair_and_wires = [wires[2 * p + 1], wires[2 * q + 1], work_wires[0]]
                control_values = (0, 0)
                rotation_control = work_wires[0]
            TemporaryAND(pair_and_wires, control_values=control_values)
            rotation_target = wires[2 * q]
            CNOT([wires[2 * p], rotation_target])
            CRZ(2 * Z[p, q] * first_order_time_step, [rotation_control, rotation_target])
            CNOT([wires[2 * p], rotation_target])
            adjoint(TemporaryAND)(pair_and_wires, control_values=control_values)

        if standard_control:
            control_and_wires = [wires[2 * p + 1], control_wires[0], work_wires[0]]
            TemporaryAND(control_and_wires, control_values=(0, 1))
        # Flipping p-alpha reverses all (p, q) rotations, so one CNOT pair serves this loop.
        if double_phase:
            CNOT([control_wires[0], wires[2 * p]])
        pair()
        if double_phase:
            CNOT([control_wires[0], wires[2 * p]])
        if standard_control:
            adjoint(TemporaryAND)(control_and_wires, control_values=(0, 1))

    orbital_parity_cnots()
    same_orbital_rotations()
    orbital_pairs()
    orbital_parity_cnots()


def _energy_shift(hamiltonian):
    r"""Zero-of-energy shift applied as a ``GlobalPhase`` (or control ``RZ``).

    Collects ``nuc_constant`` (:math:`C`) and every identity contribution produced by the
    :math:`n = (I - Z)/2` substitutions into a single scalar :math:`s` (see "Implementation
    Details", step 5, in :class:`~.TrotterCDF`'s docstring for the full derivation):

    .. math::

        s = C + \sum_p \epsilon_p - \frac{1}{2}\sum_{l\ge 1}\sum_{p,q} \lambda^{(l)}_{pq}
              + \frac{1}{4}\sum_{l\ge 1}\sum_{p} \lambda^{(l)}_{pp} ,

    where :math:`\epsilon_p =` ``core_tensors[0][p, p]`` and :math:`\lambda^{(l)}_{pq} =`
    ``core_tensors[l][p, q]``. Below, ``phase_from_mod_one_body`` is :math:`\sum_p \epsilon_p`
    and ``phase_from_two_body`` is the two-body sum/trace pair.
    """
    nuc_constant = hamiltonian.nuc_constant
    Z_tensor = hamiltonian.core_tensors
    phase_from_mod_one_body = math.trace(Z_tensor[0])
    phase_from_two_body = (
        -math.sum(Z_tensor[1:]) / 2 + math.sum(math.trace(Z_tensor[1:], axis1=1, axis2=2)) / 4
    )
    return nuc_constant + phase_from_mod_one_body + phase_from_two_body


def _fused_energy_shift(hamiltonian):
    """Energy shift with a fused one-body block, which already implements the identity part
    :math:`\\sum_p \\epsilon_p` of the one-body fragment."""
    return _energy_shift(hamiltonian) - math.trace(hamiltonian.core_tensors[0])


_CDF_HELPERS = {
    "apply_system_basis_rotation": _apply_basis_rotation_pair,
    "apply_two_body_diagonal": _apply_two_body_diagonal,
    "apply_one_body_diagonal": _apply_one_body_diagonal,
}


def _use_work_wire_decomposition(num_work_wires, has_control, double_phase):
    """Whether enough clean work wires are supplied to combine the four ZZ rotations."""
    return num_work_wires >= 1 + int(has_control and not double_phase)


def _cdf_decomposition_helpers(work_wires, has_control=False, double_phase=False):
    """Select the helpers, which pass the clean work wires on to the basis rotations, the
    one-body rotations and, if there are enough, the two-body decomposition."""
    helpers = {
        **_CDF_HELPERS,
        "apply_system_basis_rotation": partial(_apply_basis_rotation_pair, work_wires=work_wires),
        "apply_one_body_diagonal": partial(_apply_one_body_diagonal, work_wires=work_wires),
    }
    if _use_work_wire_decomposition(len(work_wires), has_control, double_phase):
        helpers["apply_two_body_diagonal"] = partial(
            _apply_two_body_diagonal_with_work_wires, work_wires=work_wires
        )
    return helpers


def _basis_rotation_pair_resource(dtype, num_cas, num_work_wires):
    """Resource key of a ``BasisRotationPair``, which decomposes differently depending on the
    dtype of the unitary matrix."""
    return BasisRotationPair(
        dtype[num_cas, num_cas],
        wires_up=Wire[num_cas],
        wires_down=Wire[num_cas],
        work_wires=Wire[num_work_wires],
    )


def _is_fused(leaf_tensors, has_control, double_phase):
    """Whether the one-body block is fused, i.e., without control or for double phase with real
    leaves."""
    return not has_control or (double_phase and not math.is_complex_dtype(leaf_tensors))


def _one_body_resource_counts(
    num_trotter_steps, leaf_tensors, has_control, double_phase, num_work_wires
):
    """Gate counts of the one-body blocks: one complex-valued ``BasisRotationPair`` per Trotter
    step if fused, sandwiched by controlled particle-hole transformations in the double-phase
    circuit, and ``RZLayer`` gates (enclosed by controlled ``MultiX`` gates) otherwise."""
    num_cas = leaf_tensors.shape[-1]
    if _is_fused(leaf_tensors, has_control, double_phase):
        resources = {
            _basis_rotation_pair_resource(Complex, num_cas, num_work_wires): num_trotter_steps
        }
        if has_control:
            resources.update(
                _controlled_particle_hole_resource_counts(4 * num_trotter_steps, num_cas)
            )
        return resources

    standard_control = has_control and not double_phase
    num_rz_layers = (1 + int(standard_control)) * num_cas * num_trotter_steps
    resources = {RZLayer(Float, Wire[2], Wire[num_work_wires]): num_rz_layers}
    if has_control:
        flip = ctrl(MultiX(Bool[2 * num_cas], Wire[2 * num_cas]), control=Wire[1])
        resources[flip] = 2 * num_trotter_steps
    return resources


def _cdf_resource_counts(
    num_trotter_steps, hamiltonian, has_control, double_phase=False, num_work_wires=0
):
    """Shared (upper-bound) gate counts for the base and controlled CDF circuits.

    The exact gate count can be lower at runtime because fragments whose basis rotation
    happens to be the identity are skipped when the Hamiltonian data is concrete (not
    traced); this estimate assumes no such fragment is skipped.
    """
    if num_trotter_steps <= 0:
        return {}

    leaf_tensors = hamiltonian.leaf_tensors
    num_two_body_fragments = leaf_tensors.shape[0] - 1
    num_cas = leaf_tensors.shape[-1]
    fused = _is_fused(leaf_tensors, has_control, double_phase)

    resources = defaultdict(
        int,
        _one_body_resource_counts(
            num_trotter_steps, leaf_tensors, has_control, double_phase, num_work_wires
        ),
    )
    # The fused block saves two basis rotations per step.
    num_sysrot_calls = 2 * (num_two_body_fragments - int(fused)) * num_trotter_steps + 2
    num_twobody_blocks = (2 * num_two_body_fragments - 1) * num_trotter_steps + 1
    num_twobody_rotations = num_twobody_blocks * num_cas * (2 * num_cas - 1)

    dtype_leaf, _ = math.get_abstract_and_cast_dtype(leaf_tensors)
    resources[
        _basis_rotation_pair_resource(dtype_leaf, num_cas, num_work_wires)
    ] += num_sysrot_calls
    standard_control = has_control and not double_phase

    if not has_control:
        one_body_rotation = RZ
        two_body_rotation = IsingZZ
        resources[GlobalPhase] += 1
    elif double_phase:
        one_body_rotation = two_body_rotation = IsingZZ
        resources[RZ] += 1
        resources[GlobalPhase] += int(fused)
    else:
        one_body_rotation = CRZ
        two_body_rotation = ctrl(IsingZZ(Float, wires=Wire[2]), control=Wire[1])
        resources[PhaseShift] += 1

    if _use_work_wire_decomposition(num_work_wires, has_control, double_phase):
        num_pairs = num_twobody_blocks * num_cas * (num_cas - 1) // 2
        num_same_orbital_rotations = num_twobody_blocks * num_cas
        if has_control and double_phase:
            resources[CNOT] += 2 * num_twobody_blocks * (num_cas - 1)
        resources[one_body_rotation] += num_same_orbital_rotations
        resources[CRZ] += num_pairs
        resources[CNOT] += 2 * num_twobody_blocks * num_cas + 2 * num_pairs
        num_ands = num_pairs
        if standard_control:
            num_ands += num_twobody_blocks * (num_cas - 1)
        resources[TemporaryAND] += num_ands
        resources[adjoint(TemporaryAND(Wire[3]))] += num_ands
    else:
        resources[two_body_rotation] += num_twobody_rotations
        if has_control and double_phase:
            resources[CNOT] += num_twobody_blocks * 2 * (2 * num_cas - 1)

    return {op: count for op, count in resources.items() if count}


def _trotter_cdf_standard_resources(  # pylint: disable=too-many-arguments,unused-argument
    evolution_time,
    num_trotter_steps,
    hamiltonian,
    wires,
    double_phase,
    work_wires=(),
):
    return _cdf_resource_counts(
        num_trotter_steps, hamiltonian, has_control=False, num_work_wires=len(work_wires)
    )


@register_resources(_trotter_cdf_standard_resources, exact=False, name="double_factorized_steps")
def trotter_cdf_standard(  # pylint: disable=too-many-arguments,unused-argument
    evolution_time,
    num_trotter_steps,
    hamiltonian,
    wires,
    double_phase,
    work_wires=(),
):
    # ``double_phase`` only affects the controlled decomposition; the base operator is
    # always the plain (uncontrolled) e^{-iHt} circuit.
    """Decompose ``TrotterCDF`` using the ``double_factorized_steps`` strategy."""
    if num_trotter_steps > 0:
        hamiltonian = hamiltonian.normalize_leaf_determinant()
        _run_trotter_steps(
            evolution_time,
            num_trotter_steps,
            hamiltonian,
            wires,
            (),
            **_cdf_decomposition_helpers(work_wires),
            apply_fused_one_body=_fused_one_body(
                hamiltonian, evolution_time / num_trotter_steps, work_wires
            ),
        )
        phi = (_fused_energy_shift(hamiltonian) * evolution_time) % (4 * np.pi)
        GlobalPhase(phi)


add_decomps(TrotterCDF, trotter_cdf_standard)


def _controlled_trotter_cdf_standard_resources(  # pylint: disable=unused-argument
    base,
    control_wires,
    control_values,
    work_wires,
    work_wire_type,
):
    return _cdf_resource_counts(
        base.arguments["num_trotter_steps"],
        base.arguments["hamiltonian"],
        has_control=True,
        double_phase=base.arguments["double_phase"],
        num_work_wires=len(base.arguments["work_wires"]),
    )


@register_condition(lambda base, control_wires, *_, **__: len(control_wires) == 1)
@register_resources(
    _controlled_trotter_cdf_standard_resources,
    exact=False,
    name="controlled_double_factorized_steps",
)
def controlled_trotter_cdf_standard(  # pylint: disable=unused-argument
    base,
    control_wires,
    control_values,
    work_wires,
    work_wire_type,
):
    """Decompose ``C(TrotterCDF)`` using the ``controlled_double_factorized_steps`` strategy."""
    evolution_time = base.arguments["evolution_time"]
    num_trotter_steps = base.arguments["num_trotter_steps"]
    hamiltonian = base.arguments["hamiltonian"]
    wires = base.arguments["wires"]
    double_phase = base.arguments["double_phase"]
    cdf_work_wires = base.arguments["work_wires"]
    validate_no_wire_overlaps({"control_wires": control_wires, "work_wires": cdf_work_wires})

    if num_trotter_steps == 0:
        return

    helpers = _cdf_decomposition_helpers(
        cdf_work_wires, has_control=True, double_phase=double_phase
    )
    phi = (_energy_shift(hamiltonian) * evolution_time) % (4 * np.pi)
    hamiltonian = hamiltonian.normalize_leaf_determinant()

    if double_phase:
        # Double-phase (Fig. 6 in https://arxiv.org/abs/2506.15784) circuit: each full-time diagonal block is CNOT-sandwiched by
        # the control wire, so the bare rotations give control-0 / control-1 branches
        # e^{-i(H - s)t} / e^{+i(H - s)t}, where s = _energy_shift is the identity part of H.
        # We apply the energy shift explicitly and symmetrically as RZ(2*phi) on the control
        # wire (= diag(e^{-i s t}, e^{+i s t})), making the branches exactly the full-time
        # e^{-iHt} / e^{+iHt}. For real leaves, we fuse the one-body block into one
        # BasisRotationPair, which implements the one-body identity part tr(eps) itself. Its
        # controlled particle-hole sandwich adds e^{-2i tr(eps) t} to the control-1 branch, so the
        # control phase we need, diag(e^{-i (s - tr(eps)) t}, e^{i (s + tr(eps)) t}), is RZ(2*phi)
        # up to e^{i tr(eps) t}.
        fused = not math.is_complex_dtype(hamiltonian.leaf_tensors)
        _run_trotter_steps(
            evolution_time,
            num_trotter_steps,
            hamiltonian,
            wires,
            control_wires,
            True,
            **helpers,
            apply_fused_one_body=(
                _fused_one_body(hamiltonian, evolution_time / num_trotter_steps, cdf_work_wires)
                if fused
                else None
            ),
        )
        RZ(2 * phi, control_wires)
        if fused:
            GlobalPhase(-math.trace(hamiltonian.core_tensors[0]) * evolution_time)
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
        **helpers,
    )
    PhaseShift(-phi, control_wires)


@register_condition(many_zeroed_work_wires.is_applicable)
@register_condition(lambda base, **_: not base.arguments["double_phase"])
@register_resources(
    lambda *args, **kwargs: many_zeroed_work_wires.compute_resources(*args, **kwargs).gate_counts,
    exact=False,
    name="multi_control",
)
def trotter_cdf_multi_control(base, control_wires, control_values, work_wires, work_wire_type):
    """Reuse the single-control CDF decomposition after combining multiple controls."""
    validate_no_wire_overlaps(
        {
            "control_wires": control_wires,
            "control_work_wires": work_wires,
            "work_wires": base.arguments["work_wires"],
        }
    )
    many_zeroed_work_wires(base, control_wires, control_values, work_wires, work_wire_type)


add_decomps(
    "C(TrotterCDF)",
    flip_zero_control(controlled_trotter_cdf_standard, name="controlled_double_factorized_steps"),
    trotter_cdf_multi_control,
)
