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

"""A fixed set of decomposition rules for testing purposes."""

from collections import defaultdict
from contextvars import ContextVar

import pennylane2 as qp
from pennylane2.core.operator import abstractify
from pennylane2.decomposition import Resources
from pennylane2.decomposition.decomposition_rule import DecompCollection
from pennylane2.decomposition_rules.identity import controlled_g_phase_standard
from pennylane2.decomposition_rules.op_math.adjoint import (
    adjoint_negate_angle as adjoint_negate_angle_legacy,
)
from pennylane2.decomposition_rules.op_math.adjoint2 import adjoint_cancel, adjoint_negate_angle
from pennylane2.decomposition_rules.op_math.controlled2 import (
    controlled_to_unitary,
    flip_zero_control,
    many_zeroed_work_wires,
    single_work_wire,
)
from pennylane2.decomposition_rules.op_math.pow import pow_scale_angle
from pennylane2.decomposition_rules.op_math.pow2 import (
    pow_flip_adjoint,
    pow_involutory,
    pow_merge_powers,
    pow_repeat_base,
)
from pennylane2.decomposition_rules.op_math.symbolicop2 import self_adjoint
from pennylane2.decomposition_rules.qubit.non_parametric_ops import (
    controlled_hadamard_standard,
    controlled_z_standard,
    controlled_z_to_ccz,
    ctrl_x_to_mcx,
)
from pennylane2.decomposition_rules.qubit.parametric_ops_single_qubit import (
    controlled_phase_shift_standard,
    controlled_rot_standard,
    controlled_rx_standard,
)

_decompositions = defaultdict(DecompCollection)
decompositions = ContextVar("_test_decompositions", default=_decompositions)


def to_resources(gate_count: dict, weighted_cost: float | None = None) -> Resources:
    """Wrap a dictionary of gate counts in a Resources object."""
    if weighted_cost is None:
        weighted_cost = sum(count for count in gate_count.values())
    gate_count = {abstractify(op): count for op, count in gate_count.items() if count >= 0}
    return Resources(gate_count, weighted_cost=weighted_cost)


@qp.register_resources({qp.Hadamard: 2, qp.CNOT: 1}, name="cz_to_cnot")
def _cz_to_cnot(*_, **__):
    raise NotImplementedError


decompositions.get()["CZ"].append(_cz_to_cnot)


@qp.register_resources({qp.Hadamard: 2, qp.CZ: 1}, name="cnot_to_cz")
def _cnot_to_cz(*_, **__):
    raise NotImplementedError


decompositions.get()["CNOT"].append(_cnot_to_cz)


def _multi_rz_standard_resources(num_wires):
    return {qp.RZ: 1, qp.CNOT: 2 * (num_wires - 1)}


@qp.register_resources(_multi_rz_standard_resources, name="multi_rz_standard")
def _multi_rz_standard(*_, **__):
    raise NotImplementedError


decompositions.get()["MultiRZ"].append(_multi_rz_standard)


@qp.register_resources({qp.RZ: 2, qp.RX: 1, qp.GlobalPhase: 1}, name="hadamard_to_rz_rx")
def _hadamard_to_rz_rx(*_, **__):
    raise NotImplementedError


@qp.register_resources({qp.RZ: 1, qp.RY: 1, qp.GlobalPhase: 1}, name="hadamard_to_rz_ry")
def _hadamard_to_rz_ry(*_, **__):
    raise NotImplementedError


decompositions.get()["Hadamard"].append(_hadamard_to_rz_rx)
decompositions.get()["Hadamard"].append(_hadamard_to_rz_ry)


@qp.register_resources({qp.RX: 1, qp.RZ: 2}, name="ry_to_rx_rz")
def _ry_to_rx_rz(*_, **__):
    raise NotImplementedError


decompositions.get()["RY"].append(_ry_to_rx_rz)


@qp.register_resources({qp.RX: 2, qp.CZ: 2}, name="crx_to_rx_cz")
def _crx_to_rx_cz(*_, **__):
    raise NotImplementedError


@qp.register_resources(
    {qp.RX: 2, qp.CNOT: 2, qp.RY: 4, qp.GlobalPhase: 4, qp.RZ: 4},
    name="crx_to_rx_ry_cnot_ry_cnot_ry_cnot_rz",
)
def _crx_to_rx_ry_cnot_ry_cnot_ry_cnot_rz(*_, **__):
    raise NotImplementedError


decompositions.get()["CRX"].append(_crx_to_rx_cz)
decompositions.get()["CRX"].append(_crx_to_rx_ry_cnot_ry_cnot_ry_cnot_rz)


@qp.register_resources({qp.RZ: 3, qp.CNOT: 2, qp.GlobalPhase: 1}, name="cphase_to_rz_cnot")
def _cphase_to_rz_cnot(*_, **__):
    raise NotImplementedError


decompositions.get()["ControlledPhaseShift"].append(_cphase_to_rz_cnot)


@qp.register_resources({qp.RZ: 1, qp.GlobalPhase: 1}, name="phase_shift_to_rz_gp")
def _phase_shift_to_rz_gp(*_, **__):
    raise NotImplementedError


decompositions.get()["PhaseShift"].append(_phase_shift_to_rz_gp)


@qp.register_resources({qp.RX: 1, qp.GlobalPhase: 1}, name="x_to_rx")
def _x_to_rx(*_, **__):
    raise NotImplementedError


decompositions.get()["PauliX"].append(_x_to_rx)


@qp.register_resources({qp.PhaseShift: 1}, name="u1_ps")
def _u1_ps(phi, wires, **__):
    qp.PhaseShift(phi, wires=wires)


decompositions.get()["U1"].append(_u1_ps)


@qp.register_resources({qp.PhaseShift: 1}, name="t_ps")
def _t_ps(wires, **__):
    raise NotImplementedError


decompositions.get()["T"].append(_t_ps)


@qp.register_resources({qp.RZ: 3, qp.RY: 2, qp.CNOT: 2}, name="crot_to_rot_cnot")
def _crot_to_rot_cnot(*_, **__):
    raise NotImplementedError


decompositions.get()["CRot"].append(_crot_to_rot_cnot)

################################################
# Custom Decompositions For Symbolic Operators #
################################################

decompositions.get()["C(GlobalPhase)"].append(controlled_g_phase_standard)
decompositions.get()["C(Hadamard)"].append(controlled_hadamard_standard)
decompositions.get()["C(PauliX)"].append(ctrl_x_to_mcx)
decompositions.get()["C(PauliZ)"].append(flip_zero_control(controlled_z_to_ccz))
decompositions.get()["C(PauliZ)"].append(flip_zero_control(controlled_z_standard))
decompositions.get()["C(PhaseShift)"].append(flip_zero_control(controlled_phase_shift_standard))
decompositions.get()["C(RX)"].append(flip_zero_control(controlled_rx_standard))
decompositions.get()["C(Rot)"].append(flip_zero_control(controlled_rot_standard))
decompositions.get()["Adjoint(Hadamard)"].append(self_adjoint)
decompositions.get()["Pow(Hadamard)"].append(pow_involutory)
decompositions.get()["Adjoint(RX)"].append(adjoint_negate_angle_legacy)
decompositions.get()["Pow(RX)"].append(pow_scale_angle)
decompositions.get()["Adjoint(CNOT)"].append(self_adjoint)
decompositions.get()["Adjoint(PhaseShift)"].append(adjoint_negate_angle)
decompositions.get()["Adjoint(ControlledPhaseShift)"].append(adjoint_negate_angle)
decompositions.get()["Adjoint"].append(adjoint_cancel)
decompositions.get()["Pow"].extend([pow_merge_powers, pow_flip_adjoint, pow_repeat_base])
decompositions.get()["ControlledOp"].extend(
    [controlled_to_unitary, many_zeroed_work_wires, single_work_wire]
)
