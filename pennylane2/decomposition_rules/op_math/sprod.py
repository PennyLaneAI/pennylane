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

"""Decomposition rule for scalar products."""

from collections import Counter

from pennylane2 import math, ops
from pennylane2.core.apply import apply
from pennylane2.decomposition import add_decomps, register_condition, register_resources
from pennylane2.typing import AbstractArray, Float


def _has_unit_magnitude(coeff, **_) -> bool:
    """Check whether the coefficient is known to represent a phase."""
    return not isinstance(coeff, AbstractArray) and math.allclose(math.abs(coeff), 1)


def _sprod_resources(base, coeff):
    return Counter([ops.GlobalPhase(Float[math.shape(coeff)]), base])


@register_condition(_has_unit_magnitude)
@register_resources(_sprod_resources, name="extract_global_phase")
def sprod_standard(scalar, *_, base, **__):
    """Apply a unit-magnitude scalar as a global phase followed by the base operator."""
    ops.GlobalPhase(-math.angle(scalar))
    apply(base)


add_decomps(ops.SProd, sprod_standard)
