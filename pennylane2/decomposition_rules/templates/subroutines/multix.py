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

"""Symbolic decomposition rules for templates.subroutines.multix."""

from pennylane2.decomposition import add_decomps
from pennylane2.decomposition_rules.op_math.controlled2 import (
    flip_zero_control,
    make_controlled_decomp,
)
from pennylane2.decomposition_rules.op_math.pow2 import pow_involutory
from pennylane2.decomposition_rules.op_math.symbolicop2 import self_adjoint
from pennylane2.templates.subroutines.multix import (
    _controlled_multix_ladder_standard,
    _controlled_multix_lattice_surgery_ppm,
    _multix_standard,
)

add_decomps("Adjoint(MultiX)", self_adjoint)
add_decomps("Pow(MultiX)", pow_involutory)

# Keep the existing unitary fallback ahead of the PPM alternative.
controlled_multix = make_controlled_decomp(_multix_standard)
controlled_multix.name = "controlled_x"
add_decomps(
    "C(MultiX)",
    flip_zero_control(_controlled_multix_ladder_standard, name="ancilla_fanout"),
    controlled_multix,
)
add_decomps(
    "C(MultiX)",
    flip_zero_control(_controlled_multix_lattice_surgery_ppm, name="lattice_surgery_ppm"),
)
