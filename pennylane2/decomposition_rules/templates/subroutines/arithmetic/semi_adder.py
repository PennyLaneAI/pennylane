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

"""Symbolic decomposition rules for templates.subroutines.arithmetic.semi_adder."""

from pennylane2.decomposition import add_decomps
from pennylane2.decomposition_rules.op_math.controlled2 import flip_zero_control
from pennylane2.templates.subroutines.arithmetic.semi_adder import (
    _controlled_semi_adder_ppm,
    _controlled_semi_adder_standard,
)

add_decomps(
    "C(SemiAdder)",
    flip_zero_control(_controlled_semi_adder_standard, name="controlled_carry_ladder"),
    flip_zero_control(_controlled_semi_adder_ppm),
)
