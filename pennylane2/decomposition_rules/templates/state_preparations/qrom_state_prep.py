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

"""Decomposition rule for QROMStatePreparation."""

import numpy as np

from pennylane2 import capture, math, ops
from pennylane2.control_flow import for_loop
from pennylane2.decomposition import add_decomps, register_resources
from pennylane2.templates.state_preparations.qrom_state_prep import (
    _DIVISION_EPS,
    QROMStatePreparation,
)
from pennylane2.templates.subroutines.select_swap import SelectSwap
from pennylane2.typing import Bool, Float, Wire


def _qrom_state_prep_resources(num_input_wires, num_precision_wires, num_work_wires):
    resources = {
        ops.CRY: num_input_wires * num_precision_wires,
        ops.ctrl(ops.GlobalPhase(Float), Wire[1]): num_precision_wires,
    }
    # The last lookup loads phases and is omitted for states with zero phases.
    for controls in range(num_input_wires + 1):
        lookup = SelectSwap(
            Bool[2**controls, num_precision_wires],
            Wire[controls],
            Wire[num_precision_wires],
            Wire[num_work_wires],
        )
        resources[lookup] = 1
        resources[ops.adjoint(lookup)] = 1
    return resources


def _angle_bits(values, precision):
    """Truncate normalized angles to binary fractions, saturating at one."""
    if math.get_interface(values) == "torch":
        values = math.toarray(values)
    # Match the leading bit used by _float_to_binary before truncating at finite precision.
    offset = 2 ** (precision + 1)
    integers = math.cast(offset + values * 2**precision, int) - offset
    return math.int_to_binary(math.clip(integers, 0, 2**precision - 1), precision)


@register_resources(_qrom_state_prep_resources, exact=False, name="select_swap")
def qrom_state_prep_standard(state_vector, input_wires, precision_wires, work_wires, **_):
    """Load, apply and uncompute the rotation angles for each amplitude and phase."""
    probabilities = math.abs(state_vector) ** 2
    precision = len(precision_wires)
    if capture.enabled():
        precision_wires = math.array(precision_wires, like="jax")

    for depth, target in enumerate(input_wires):
        # Each depth needs a fixed table shape and a fixed number of controls.
        totals = math.sum(math.reshape(probabilities, (2**depth, -1)), axis=1)
        zeros = math.sum(math.reshape(probabilities, (2 ** (depth + 1), -1)), axis=1)[::2]
        angles = 2 * math.arccos(math.sqrt(zeros / (totals + _DIVISION_EPS))) / np.pi
        bits = _angle_bits(angles, precision)
        controls = input_wires[:depth]

        @for_loop(precision)
        def rotate(bit):
            # pylint: disable-next=cell-var-from-loop
            ops.CRY(np.pi / 2 ** (bit + 1), wires=[precision_wires[bit], target])

        SelectSwap(bits, controls, precision_wires, work_wires)
        rotate()  # pylint: disable=no-value-for-parameter
        ops.adjoint(SelectSwap)(bits, controls, precision_wires, work_wires)

    phases = math.angle(state_vector) % (2 * np.pi)

    @ops.cond(math.any(~math.isclose(phases, math.zeros_like(phases))))
    def prepare_phases():
        bits = _angle_bits(phases / (2 * np.pi), precision)

        @for_loop(precision)
        def rotate(bit):
            ops.ctrl(ops.GlobalPhase(-2 * np.pi / 2 ** (bit + 1)), control=precision_wires[bit])

        SelectSwap(bits, input_wires, precision_wires, work_wires)
        rotate()  # pylint: disable=no-value-for-parameter
        ops.adjoint(SelectSwap)(bits, input_wires, precision_wires, work_wires)

    prepare_phases()


add_decomps(QROMStatePreparation, qrom_state_prep_standard)
