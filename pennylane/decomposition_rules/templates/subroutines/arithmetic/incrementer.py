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

"""Symbolic decomposition rules for templates.subroutines.arithmetic.incrementer."""

from pennylane import capture, compiler, math
from pennylane.decomposition import add_decomps, register_condition, register_resources
from pennylane.decomposition_rules.op_math.controlled2 import flip_zero_control
from pennylane.ops import CNOT, X, change_op_basis
from pennylane.ops.op_math.change_op_basis2 import _change_op_basis_abstract
from pennylane.templates.subroutines.arithmetic.incrementer import (
    Incrementer,
    _core_incrementer_resources,
    _decompose_mcxs,
    _has_dynamic_qubits,
)
from pennylane.templates.subroutines.multix import MultiX
from pennylane.typing import Bool, Wire
from pennylane.wires import Wires


def _ctrl_work_wire_condition(base, control_wires, work_wires, **_):
    num_wires = len(base.increment_wires) + len(control_wires)
    num_work_wires = len(base.work_wires) + len(work_wires)
    return (num_work_wires + 1) >= num_wires and not _has_dynamic_qubits(base.increment_wires)


def _controlled_incrementer_resources(base, control_wires, **_):
    num_control_wires = len(control_wires)
    resources = _core_incrementer_resources(len(base.increment_wires) + num_control_wires)
    resources[X] = 0
    if num_control_wires > 2:
        resources[CNOT] -= num_control_wires - 2
    resources[CNOT] -= num_control_wires > 1
    return resources


@register_condition(_ctrl_work_wire_condition)
@register_resources(_controlled_incrementer_resources, name="ctrl_incrementer_elbow_ladder")
def ctrl_incrementer_elbow_ladder(base, control_wires, work_wires, **_):
    """Decompose ``C(Incrementer)`` using the ``ctrl_incrementer_elbow_ladder`` strategy."""
    wires = base.increment_wires
    base_work_wires = base.work_wires

    if compiler.active() or capture.enabled():
        wires, work_wires, control_wires = (
            math.array(wires, like="jax"),
            math.array(work_wires, like="jax"),
            math.array(control_wires, like="jax"),
        )
        base_work_wires = math.array(base_work_wires, like="jax")
        if base_work_wires.shape[0] > 0 and work_wires.shape[0] > 0:
            # Both arrays are already 1D at this point, guaranteed by the ``shape[0]`` check
            work_wires = math.concatenate([base_work_wires, work_wires])
        elif base_work_wires.shape[0] > 0 and work_wires.shape[0] == 0:
            work_wires = base_work_wires
    else:
        work_wires = base_work_wires + Wires(work_wires)

    _decompose_mcxs(wires, work_wires, control_wires)


def _adjoint_incrementer_resources(base):
    num_wires = len(base.increment_wires)
    multix = MultiX(Bool[num_wires], Wire[num_wires])
    incrementer = Incrementer(Wire[num_wires], work_wires=Wire[len(base.work_wires)])
    return {_change_op_basis_abstract(multix, incrementer, multix): 1}


@register_resources(_adjoint_incrementer_resources, name="adjoint_incrementer_bit_flips")
def adjoint_incrementer_bit_flips(base):
    """Decompose a decrement into an increment conjugated by bit flips, ``x - 1 = ~(~x + 1)``."""
    wires = base.increment_wires
    ones = [1] * len(wires)
    change_op_basis(
        MultiX(ones, wires),
        Incrementer(wires, work_wires=base.work_wires),
        MultiX(ones, wires),
    )


add_decomps(
    "C(Incrementer)",
    flip_zero_control(ctrl_incrementer_elbow_ladder, name="ctrl_incrementer_elbow_ladder"),
)


add_decomps("Adjoint(Incrementer)", adjoint_incrementer_bit_flips)
