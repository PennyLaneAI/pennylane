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


"""Built-in decomposition rules for templates.subroutines.time_evolution.approx_time_evolution."""

from collections import defaultdict

from pennylane2.control_flow import for_loop
from pennylane2.decomposition import add_decomps, register_resources
from pennylane2.decomposition_rules.rulesets import PBC_RULESET, PPR_RULESET
from pennylane2.ops import PauliRot
from pennylane2.ops.op_math.linear_combination import Hamiltonian
from pennylane2.pauli import PauliWord
from pennylane2.templates.subroutines.time_evolution.approx_time_evolution import (
    ApproxTimeEvolution,
)
from pennylane2.typing import Float, Wire
from pennylane2.wires import Wires, WiresLike


def _approx_time_evolution_standard_resources(words: tuple[PauliWord], n: int):
    resources = defaultdict(int)

    for _ in range(n):
        for pw in words:
            if len(pw) != 0:
                term_str = "".join(pw.values())
                resources[PauliRot(Float, pauli_word=term_str, wires=Wire[len(term_str)])] += 1

    return resources


@PBC_RULESET.add_decomps(ApproxTimeEvolution)
@PPR_RULESET.add_decomps(ApproxTimeEvolution)
@register_resources(_approx_time_evolution_standard_resources, name="pauli_rotations")
def approx_time_evolution_standard(  # pylint: disable=unused-argument
    *coeffs_and_time: list,
    wires: WiresLike,
    hamiltonian: Hamiltonian,
    n: int,
):
    """Decompose ``ApproxTimeEvolution`` using the ``pauli_rotations`` strategy."""
    time = coeffs_and_time[-1]

    @for_loop(n)
    def rounds_loop(_):

        for pauli_key in list(hamiltonian.pauli_rep.keys()):
            for pk, coeff in hamiltonian.pauli_rep.items():
                if pauli_key == pk:
                    break

            if len(pauli_key) != 0:
                theta = 2 * time * coeff / n  # pylint: disable=undefined-loop-variable
                term_str = "".join(pauli_key.values())
                wires = Wires(pauli_key.keys())
                PauliRot(theta, term_str, wires=wires)

    rounds_loop()  # pylint: disable=no-value-for-parameter


add_decomps(ApproxTimeEvolution, approx_time_evolution_standard)
