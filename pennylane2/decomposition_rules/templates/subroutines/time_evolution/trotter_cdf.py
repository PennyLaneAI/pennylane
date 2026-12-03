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

from pennylane2.decomposition import add_decomps
from pennylane2.decomposition_rules.op_math.controlled2 import flip_zero_control
from pennylane2.templates.subroutines.time_evolution.trotter_cdf import (
    _controlled_trotter_cdf_parallel_decomp,
    _controlled_trotter_cdf_standard,
    _trotter_cdf_multi_control,
)

add_decomps(
    "C(TrotterCDF)",
    flip_zero_control(_controlled_trotter_cdf_standard, name="controlled_double_factorized_steps"),
    _trotter_cdf_multi_control,
    flip_zero_control(
        _controlled_trotter_cdf_parallel_decomp,
        name="controlled_parallel_double_factorized_steps",
    ),
)
