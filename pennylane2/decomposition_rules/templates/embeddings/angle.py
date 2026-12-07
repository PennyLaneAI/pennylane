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


"""Built-in decomposition rules for templates.embeddings.angle."""

from jax import numpy as jnp

from pennylane2 import capture, math
from pennylane2.control_flow import for_loop
from pennylane2.core.operator import Operation, abstractify
from pennylane2.decomposition import add_decomps, register_resources
from pennylane2.templates.embeddings.angle import AngleEmbedding
from pennylane2.wires import WiresLike


def _angle_embedding_standard_resources(rotation: Operation, num_wires: int) -> dict:
    return {abstractify(rotation): num_wires}


@register_resources(_angle_embedding_standard_resources, name="single_qubit_rotations")
def angle_embedding_standard(features: list, wires: WiresLike, rotation: Operation):
    """Decompose ``AngleEmbedding`` using the ``single_qubit_rotations`` strategy."""
    batched = math.ndim(features) > 1
    # We will iterate over the first axis of `features` together with iterating over the wires.
    # If the leading dimension is a batch dimension, exchange the wire and batching axes.
    features = math.T(features) if batched else features

    if capture.enabled():
        features, wires = jnp.array(features), jnp.array(wires)

    @for_loop(len(wires))
    def rotation_loop(i):
        rotation(features[i], wires=wires[i])

    rotation_loop()  # pylint: disable=no-value-for-parameter


add_decomps(AngleEmbedding, angle_embedding_standard)
