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

"""Built-in decomposition rules for templates.subroutines.rz_layer."""

from pennylane2 import capture, compiler, math
from pennylane2.allocation import allocate
from pennylane2.control_flow import for_loop
from pennylane2.decomposition import add_decomps, register_condition, register_resources
from pennylane2.decomposition_rules.op_math.adjoint2 import adjoint_negate_angle
from pennylane2.decomposition_rules.templates.subroutines.arithmetic.hamming_weight import (
    _HammingWeight,
)
from pennylane2.ops import RZ, GlobalPhase, PhaseShift, subcircuit
from pennylane2.ops.op_math import ChangeOpBasis2, change_op_basis
from pennylane2.templates.subroutines.rz_layer import RZLayer
from pennylane2.typing import Float, Wire


@register_resources(lambda wires, **_: {RZ: len(wires)}, name="to_rz")
def rzlayer_individual(angle, wires, **_):
    """Decompose ``RZLayer`` into one ``RZ`` per wire."""
    if capture.enabled() or compiler.active():
        wires = math.array(wires, like="jax")

    def _rz(i):
        RZ(angle, wires=wires[i])

    for_loop(len(wires))(_rz)()


def _hwp_num_hw_wires(num_wires):
    """Helper method for Hamming-weight-phasing (HWP).

    Number of wires for which the synthesis rule computes the Hamming weight: either all of them or
    one less, which is then rotated separately. Prefers fewer rotations, then fewer ANDs."""

    def _cost(num_hw_wires):
        num_rotations = num_hw_wires.bit_length() + num_wires - num_hw_wires
        return num_rotations, num_hw_wires - num_hw_wires.bit_count()

    return min(num_wires, num_wires - 1, key=_cost)


@subcircuit(dynamic_argnames=("angle",), wire_argnames=("wires", "extra_wires"))
@register_resources(lambda wires, extra_wires, **_: {PhaseShift: len(wires) + len(extra_wires)})
def _HWPPhaseShifts(angle, wires, extra_wires):
    """Rotate the wire of bit ``j`` of a Hamming weight, ``wires[j]``, by ``2**j * angle`` and each
    of the ``extra_wires`` by ``angle``."""
    for j, wire in enumerate(wires):
        PhaseShift(2**j * angle, wires=wire)
    for wire in extra_wires:
        PhaseShift(angle, wires=wire)


def _rzlayer_hwp_synthesis_resources(wires, **_):
    """Resources of the Hamming-weight-phasing (HWP) decomposition."""
    num_hw_wires = _hwp_num_hw_wires(len(wires))
    num_work = num_hw_wires - num_hw_wires.bit_count()
    compute_op = _HammingWeight(Wire[num_hw_wires], Wire[num_work])
    target_op = _HWPPhaseShifts(
        Float, Wire[num_hw_wires.bit_length()], Wire[len(wires) - num_hw_wires]
    )
    return {ChangeOpBasis2(compute_op, target_op): 1, GlobalPhase: 1}


def _rzlayer_hwp_synthesis_work_wires(wires, work_wires, **_):
    num_hw_wires = _hwp_num_hw_wires(len(wires))
    num_work = num_hw_wires - num_hw_wires.bit_count()
    return {"zeroed": max(num_work - len(work_wires), 0)}


@register_condition(lambda wires, **_: len(wires) >= 3)
@register_resources(
    _rzlayer_hwp_synthesis_resources,
    work_wires=_rzlayer_hwp_synthesis_work_wires,
    name="hamming_weight_phasing",
)
def rzlayer_hwp_synthesis(angle, wires, work_wires):
    """Hamming-weight phasing (HWP) decomposition: :math:`m` rotations ``RZ(theta)`` equal
    ``PhaseShift(2**j * theta)`` on bit :math:`j` of the Hamming weight of their wires and
    a ``GlobalPhase(m * theta / 2)``."""
    num_hw_wires = _hwp_num_hw_wires(len(wires))
    num_work = num_hw_wires - num_hw_wires.bit_count()
    work_wires = work_wires[:num_work]
    # extra_wires is empty or the single wire that _hwp_num_hw_wires leaves out
    hw_wires, extra_wires = wires[:num_hw_wires], wires[num_hw_wires:]

    with allocate(num_work - len(work_wires), restored=True) as extra_work_wires:
        work_wires = [*work_wires, *extra_work_wires]
        out_wires = [hw_wires[-1], *work_wires[: num_hw_wires.bit_length() - 1]]
        phase_shifts = _HWPPhaseShifts(angle, out_wires, extra_wires)
        change_op_basis(_HammingWeight(hw_wires, work_wires), phase_shifts)

    GlobalPhase(len(wires) * angle / 2)


add_decomps(RZLayer, rzlayer_individual, rzlayer_hwp_synthesis)
add_decomps("Adjoint(RZLayer)", adjoint_negate_angle)
