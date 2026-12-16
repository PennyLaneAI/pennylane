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

"""Decomposition rules for legacy products."""

from collections import Counter

from pennylane2 import ops, templates
from pennylane2.core.apply import apply
from pennylane2.decomposition import add_decomps, register_condition, register_resources
from pennylane2.ops.op_math.adjoint2 import _adjoint_abstract
from pennylane2.ops.op_math.controlled2 import _ctrl_abstract
from pennylane2.ops.op_math.prod import Prod
from pennylane2.ops.op_math.prod2 import _multi_temporary_and_all_ones
from pennylane2.typing import Wire

from .controlled import flip_zero_control


def _prod_standard_resources(resources):
    return resources


@register_resources(_prod_standard_resources, name="expand_factors")
def prod_standard(*_, wires=None, operands, **__):  # pylint: disable=unused-argument
    """Decompose ``Prod`` using the ``expand_factors`` strategy."""
    for op in reversed(operands):
        apply(op)


add_decomps(Prod, prod_standard)


def _controlled_product_with_work_wires_resources(
    num_control_wires,
    base_params,
    **_,
):
    factor_reps = base_params["resources"]

    resources = Counter()
    resources[templates.TemporaryAND] += num_control_wires - 1
    resources[_adjoint_abstract(templates.TemporaryAND)] += num_control_wires - 1

    # Per-factor single-control fan-out from the single aux qubit
    for rep, count in factor_reps.items():
        resources[_ctrl_abstract(rep, Wire[1])] += count

    return dict(resources)


@register_condition(
    lambda num_control_wires, num_work_wires, work_wire_type, **_: num_control_wires >= 2
    and num_work_wires >= num_control_wires - 1
    and work_wire_type == "zeroed"
)
@register_resources(_controlled_product_with_work_wires_resources, name="with_work_wires")
def controlled_product_with_work_wires(*_, control_wires, work_wires, base, **__):
    """Decomposition of ``C(Prod)`` with at least ``num_control_wires - 1`` work wires.

    Assumes that all ``control_values`` are 1. Zero-control flipping is handled
    by wrapping this rule with ``flip_zero_control``.
    """
    target_wire = _multi_temporary_and_all_ones(control_wires, work_wires)
    for op in base.operands[::-1]:
        ops.ctrl(op, control=[target_wire])
    ops.adjoint(_multi_temporary_and_all_ones)(control_wires, work_wires)


def _controlled_product_with_one_work_wire_resources(
    num_control_wires,
    base_params,
    **_,
):
    factor_reps = base_params["resources"]  # {rep: count} from Prod
    multicx_rep = ops.MultiControlledX(Wire[num_control_wires + 1])

    resources = Counter()
    resources[multicx_rep] += 2

    # Per-factor single-control fan-out from the single aux qubit
    for rep, count in factor_reps.items():
        resources[_ctrl_abstract(rep, Wire[1])] += count

    return dict(resources)


@register_condition(
    lambda num_control_wires, num_work_wires, work_wire_type, **_: num_control_wires >= 2
    and num_work_wires >= 1
    and work_wire_type == "zeroed"
)
@register_resources(_controlled_product_with_one_work_wire_resources, name="with_one_work_wire")
def controlled_product_with_one_work_wire(*_, control_wires, work_wires, base, **__):
    """Decomposition of ``C(Prod)`` with a single zeroed work wire.

    Assumes that all ``control_values`` are 1. Zero-control flipping is handled
    by wrapping this rule with ``flip_zero_control``.
    """
    ops.MultiControlledX([*control_wires, work_wires[0]])
    for op in base.operands[::-1]:
        ops.ctrl(op, control=work_wires[:1])
    ops.MultiControlledX([*control_wires, work_wires[0]])


add_decomps(
    "C(Prod)",
    flip_zero_control(controlled_product_with_work_wires, name="with_work_wires"),
    flip_zero_control(controlled_product_with_one_work_wire, name="with_one_work_wire"),
)
