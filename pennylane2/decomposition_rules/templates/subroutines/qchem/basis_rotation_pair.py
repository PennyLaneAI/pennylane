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

"""Built-in decomposition rules for templates.subroutines.qchem.basis_rotation_pair."""

import numpy as np

from pennylane2 import math
from pennylane2.control_flow import for_loop
from pennylane2.decomposition import add_decomps, register_condition, register_resources
from pennylane2.ops import GlobalPhase, PauliZ, PhaseShift, cond
from pennylane2.templates.subroutines.qchem.basis_rotation import BasisRotation
from pennylane2.templates.subroutines.qchem.basis_rotation_pair import BasisRotationPair
from pennylane2.templates.subroutines.qchem.givens_pair import GivensPair
from pennylane2.templates.subroutines.rz_layer import RZLayer
from pennylane2.typing import Float, Wire

from .basis_rotation import _adjust_determinant, _is_jax_jit, _prepare_args, _qjit_or_capture


def _basis_rotation_pair_two_basis_rotations_resources(unitary_matrix, wires_up, **_):
    return {BasisRotation(unitary_matrix, wires=Wire[len(wires_up)]): 2}


@register_resources(_basis_rotation_pair_two_basis_rotations_resources, name="to_basis_rotations")
def _basis_rotation_pair_two_basis_rotations(unitary_matrix, wires_up, wires_down, **_):
    BasisRotation(unitary_matrix, wires=wires_up)
    BasisRotation(unitary_matrix, wires=wires_down)


def _real_basis_rotation_pair_givens_pairs_resources(unitary_matrix, wires_up, work_wires, **_):
    """Upper bound on the gates emitted by '_real_basis_rotation_pair_givens_pairs'.

    - GivensPair: Exact count of N(N-1)/2 for the Givens rotations.
    - PauliZ: *At most* two for the determinant correction, one per spin; skipped if det = +1.
      Under ``jax.jit`` without qjit or program capture, these are PhaseShift gates instead.

    """
    num_wires = len(wires_up)
    correction = PhaseShift if _is_jax_jit(unitary_matrix) else PauliZ
    givens_pair = GivensPair(Float, Wire[4], Wire[len(work_wires)])

    return {correction: 2, givens_pair: num_wires * (num_wires - 1) // 2}


@register_condition(lambda unitary_matrix, **_: not math.is_complex_dtype(unitary_matrix))
@register_resources(_real_basis_rotation_pair_givens_pairs_resources, exact=False, name="real")
def _real_basis_rotation_pair_givens_pairs(unitary_matrix, wires_up, wires_down, work_wires, **_):
    unitary, wires_up = _prepare_args(unitary_matrix, wires_up)
    _, wires_down = _prepare_args(unitary_matrix, wires_down)

    was_negative, unitary = _adjust_determinant(unitary)

    if _is_jax_jit(was_negative):
        # Plain jax.jit cannot branch on the traced determinant, so apply PauliZ as PhaseShift(pi).
        phase = math.where(was_negative, np.pi, 0.0)
        PhaseShift(phase, wires_up[0])
        PhaseShift(phase, wires_down[0])
    else:

        def _flip_signs():
            PauliZ(wires_up[0])
            PauliZ(wires_down[0])

        cond(was_negative, _flip_signs)()

    _, givens_list = math.decomposition.givens_decomposition(unitary)
    givens_matrices, givens_ids = zip(*givens_list, strict=True)

    if _qjit_or_capture():
        givens_ids = math.array(givens_ids, like="jax")
        givens_matrices = math.array(givens_matrices, like="jax")

    def _givens_pair(idx):
        grot_mat = givens_matrices[idx]
        i, j = givens_ids[idx]
        theta = math.arctan2(math.real(grot_mat[1, 0]), math.real(grot_mat[0, 0]))
        GivensPair(2 * theta, [wires_up[i], wires_up[j], wires_down[i], wires_down[j]], work_wires)

    for_loop(len(givens_list))(_givens_pair)()


def _complex_basis_rotation_pair_givens_pairs_resources(wires_up, work_wires, **_):
    """Upper bound on the gates emitted by '_complex_basis_rotation_pair_givens_pairs'.

    - GivensPair: Exact count of N(N-1)/2 for the Givens rotations.
    - RZLayer on a pair of wires: Exact count of N for the diagonal phases, and *at most*
      N(N-1)/2 for the phases of the Givens rotations; skipped if the phase is zero.
    - GlobalPhase: Exact count of one for all phases.

    """
    num_wires = len(wires_up)
    num_givens = num_wires * (num_wires - 1) // 2
    num_work_wires = len(work_wires)

    return {
        RZLayer(Float, Wire[2], Wire[num_work_wires]): num_wires + num_givens,
        GlobalPhase: 1,
        GivensPair(Float, Wire[4], Wire[num_work_wires]): num_givens,
    }


@register_condition(lambda unitary_matrix, **_: math.is_complex_dtype(unitary_matrix))
@register_resources(
    _complex_basis_rotation_pair_givens_pairs_resources, exact=False, name="complex"
)
def _complex_basis_rotation_pair_givens_pairs(
    unitary_matrix, wires_up, wires_down, work_wires, **_
):
    unitary, wires_up = _prepare_args(unitary_matrix, wires_up)
    _, wires_down = _prepare_args(unitary_matrix, wires_down)

    phase_list, givens_list = math.decomposition.givens_decomposition(unitary)
    givens_matrices, givens_ids = zip(*givens_list, strict=True)

    if _qjit_or_capture():
        givens_ids = math.array(givens_ids, like="jax")
        givens_matrices = math.array(givens_matrices, like="jax")

    # PhaseShift(a) on both spins equals GlobalPhase(-a) times RZ(a) on both spins. The phases of
    # the diagonal and of the Givens rotations add up to the phase of det(u), so all these global
    # phases combine into one.
    phases = math.angle(phase_list)

    def _diagonal_phase(i):
        RZLayer(phases[i], [wires_up[i], wires_down[i]], work_wires)

    for_loop(len(wires_up))(_diagonal_phase)()
    GlobalPhase(-math.angle(math.linalg.det(unitary)))

    def _phase_pair(phi, i):
        RZLayer(phi, [wires_up[i], wires_down[i]], work_wires)

    def _givens_pair(idx):
        grot_mat = givens_matrices[idx]
        i, j = givens_ids[idx]
        theta = math.arctan2(-math.real(grot_mat[0, 1]), math.real(grot_mat[1, 1]))
        # The first column of grot_mat is e^{i phi} (cos(theta), sin(theta)) with both entries
        # non-negative before the phase, so their sum always carries the phase.
        phi = math.angle(grot_mat[0, 0] + grot_mat[1, 0])
        GivensPair(2 * theta, [wires_up[i], wires_up[j], wires_down[i], wires_down[j]], work_wires)
        if _is_jax_jit(phi):
            _phase_pair(phi, i)
        else:
            cond(math.logical_not(math.allclose(phi, 0.0)), _phase_pair)(phi, i)

    for_loop(len(givens_list))(_givens_pair)()


add_decomps(
    BasisRotationPair,
    _basis_rotation_pair_two_basis_rotations,
    _real_basis_rotation_pair_givens_pairs,
    _complex_basis_rotation_pair_givens_pairs,
)
