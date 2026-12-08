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


"""Built-in decomposition rules for templates.state_preparations.arbitrary_state_preparation."""

from collections import Counter

from pennylane2 import ops
from pennylane2.control_flow import for_loop
from pennylane2.decomposition import add_decomps, register_resources
from pennylane2.decomposition_rules.rulesets import PBC_RULESET, PPR_RULESET
from pennylane2.templates.state_preparations.arbitrary_state_preparation import (
    ArbitraryStatePreparation,
    _state_preparation_pauli_words,
)
from pennylane2.typing import Float, Wire


def _arbitrary_state_preparation_standard_resources(num_wires):
    return dict(
        Counter(
            ops.PauliRot(Float, pauli_word=pauli_word, wires=Wire[len(pauli_word)])
            for pauli_word in _state_preparation_pauli_words(num_wires)
        )
    )


@PBC_RULESET.add_decomps(ArbitraryStatePreparation)
@PPR_RULESET.add_decomps(ArbitraryStatePreparation)
@register_resources(_arbitrary_state_preparation_standard_resources, name="pauli_rotations")
def arbitrary_state_preparation_standard(weights, wires, **_):
    """Decompose ``ArbitraryStatePreparation`` using the ``pauli_rotations`` strategy."""
    pauli_words = _state_preparation_pauli_words(len(wires))

    @for_loop(len(pauli_words))
    def pauli_loop(i):
        pauli_word = pauli_words[i]
        ops.PauliRot(weights[i], pauli_word, wires=wires)

    pauli_loop()  # pylint: disable=no-value-for-parameter


add_decomps(ArbitraryStatePreparation, arbitrary_state_preparation_standard)
