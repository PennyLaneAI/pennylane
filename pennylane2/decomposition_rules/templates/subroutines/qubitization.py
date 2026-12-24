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


"""Built-in decomposition rules for templates.subroutines.qubitization."""

from pennylane2.core.operator import abstractify
from pennylane2.decomposition import add_decomps, register_resources, resource_rep
from pennylane2.ops import I
from pennylane2.templates.subroutines.prepselprep import PrepSelPrep
from pennylane2.templates.subroutines.qubitization import Qubitization
from pennylane2.templates.subroutines.reflection import Reflection
from pennylane2.typing import Wire


def _qubitization_standard_resources(num_control_wires, hamiltonian):
    return {
        resource_rep(
            Reflection,
            base_rep=I(Wire[num_control_wires]),
            num_wires=num_control_wires,
            num_reflection_wires=num_control_wires,
        ): 1,
        resource_rep(
            PrepSelPrep,
            op_reps=tuple(abstractify(op) for op in hamiltonian.terms()[1]),
            num_control=num_control_wires,
        ): 1,
    }


@register_resources(_qubitization_standard_resources, name="prep_select_reflection")
def qubitization_standard(*_, **kwargs):
    """Decompose ``Qubitization`` using the ``prep_select_reflection`` strategy."""
    hamiltonian = kwargs["hamiltonian"]
    control = kwargs["control"]

    Reflection(I(control))
    PrepSelPrep(hamiltonian, control=control)


add_decomps(Qubitization, qubitization_standard)
