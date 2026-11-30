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

"""Symbolic decomposition rules for templates.subroutines.time_evolution.trotter_cdf."""

from pennylane.decomposition import add_decomps, register_condition, register_resources
from pennylane.decomposition_rules.op_math.controlled2 import (
    flip_zero_control,
    many_zeroed_work_wires,
)
from pennylane.templates.subroutines.time_evolution.trotter_cdf import (
    _controlled_trotter_cdf_standard,
)
from pennylane.wires import validate_no_wire_overlaps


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
    flip_zero_control(_controlled_trotter_cdf_standard, name="controlled_double_factorized_steps"),
    trotter_cdf_multi_control,
)
