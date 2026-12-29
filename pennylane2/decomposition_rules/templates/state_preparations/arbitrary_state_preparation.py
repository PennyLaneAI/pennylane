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
from pennylane2.decomposition import add_decomps, register_resources
from pennylane2.templates.state_preparations.arbitrary_state_preparation import (
    ArbitraryStatePreparation,
    _state_preparation_pauli_words,
)
from pennylane2.typing import Float, Wire


def _arbitrary_state_preparation_standard_resources(wires, **_):
    return dict(
        Counter(
            ops.PauliRot(Float, pauli_word=pauli_word, wires=Wire[len(pauli_word)])
            for pauli_word in _state_preparation_pauli_words(len(wires))
        )
    )


@register_resources(_arbitrary_state_preparation_standard_resources, name="pauli_rotations")
def arbitrary_state_preparation_standard(weights, wires):
    """Decompose ``ArbitraryStatePreparation`` using the ``pauli_rotations`` strategy."""
    for i, pauli_word in enumerate(_state_preparation_pauli_words(len(wires))):
        ops.PauliRot(weights[i], pauli_word, wires=wires)


add_decomps(ArbitraryStatePreparation, arbitrary_state_preparation_standard)
