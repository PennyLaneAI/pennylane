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


"""Built-in decomposition rules for templates.subroutines.arbitrary_unitary."""

from pennylane2.decomposition import add_decomps, register_resources
from pennylane2.ops import PauliRot
from pennylane2.templates.subroutines.arbitrary_unitary import (
    ArbitraryUnitary,
    _all_pauli_words_but_identity,
)
from pennylane2.typing import AbstractArray, AbstractWires, Float, TensorLike, Wire
from pennylane2.wires import WiresLike


def _arbitrary_unitary_standard_resources(weights: AbstractArray, wires: AbstractWires) -> dict:
    angle = Float[weights.shape[:-1]]
    resources = {}
    for pauli_word in _all_pauli_words_but_identity(len(wires)):
        resources[PauliRot(angle, pauli_word=pauli_word, wires=Wire[len(pauli_word)])] = 1
    return resources


@register_resources(_arbitrary_unitary_standard_resources, name="pauli_rotations")
def arbitrary_unitary_standard(weights: TensorLike, wires: WiresLike):
    """Decompose ``ArbitraryUnitary`` using the ``pauli_rotations`` strategy."""
    words = list(_all_pauli_words_but_identity(len(wires)))

    for i, word in enumerate(words):
        PauliRot(weights[..., i], word, wires=wires)


add_decomps(ArbitraryUnitary, arbitrary_unitary_standard)
