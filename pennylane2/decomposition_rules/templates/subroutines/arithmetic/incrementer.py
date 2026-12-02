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

from pennylane2.decomposition import add_decomps
from pennylane2.decomposition_rules.op_math.controlled2 import flip_zero_control
from pennylane2.templates.subroutines.arithmetic.incrementer import _ctrl_incrementer_elbow_ladder

add_decomps(
    "C(Incrementer)",
    flip_zero_control(_ctrl_incrementer_elbow_ladder, name="ctrl_incrementer_elbow_ladder"),
)
