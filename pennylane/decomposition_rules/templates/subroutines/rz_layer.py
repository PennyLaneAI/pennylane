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

from pennylane import capture, compiler, math
from pennylane.control_flow import for_loop
from pennylane.decomposition import add_decomps, register_resources
from pennylane.decomposition_rules.op_math.adjoint2 import adjoint_negate_angle
from pennylane.ops import RZ
from pennylane.templates.subroutines.rz_layer import RZLayer


@register_resources(lambda wires, **_: {RZ: len(wires)}, name="to_rz")
def rzlayer_individual(angle, wires, **_):
    """Decompose ``RZLayer`` into one ``RZ`` per wire."""
    if capture.enabled() or compiler.active():
        wires = math.array(wires, like="jax")

    def _rz(i):
        RZ(angle, wires=wires[i])

    for_loop(len(wires))(_rz)()


add_decomps(RZLayer, rzlayer_individual)
add_decomps("Adjoint(RZLayer)", adjoint_negate_angle)
