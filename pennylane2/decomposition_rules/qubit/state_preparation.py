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


"""Built-in decomposition rules for qubit.state_preparation."""

from pennylane2 import capture, compiler, control_flow, decomposition, math, ops, templates
from pennylane2.decomposition import add_decomps, register_resources
from pennylane2.ops.qubit.state_preparation import BasisState, StatePrep


def _basis_state_standard_resources(state, wires):  # pylint: disable=unused-argument
    num_wires = len(wires)
    return {ops.X: num_wires - num_wires // 2}  # Estimate 50% of wires (rounded up) to get flipped


@register_resources(_basis_state_standard_resources, exact=False, name="to_x")
def basis_state_standard(state, wires):
    """Decompose ``BasisState`` using the ``to_x`` strategy."""
    if capture.enabled() or compiler.active():
        # This branch makes sure that state and wires are cast to objects into which
        # a traced loop index is allowed to index (if they aren't already traced)
        state = math.array(state, like="jax")
        wires = math.array(wires, like="jax")

    @control_flow.for_loop(len(state))
    def _loop(i):
        ops.cond(math.allclose(state[i], 1), ops.X)(wires[i])

    _loop()  # pylint: disable=no-value-for-parameter


add_decomps(BasisState, basis_state_standard)


def _state_prep_standard_resources(num_wires):
    return {decomposition.resource_rep(templates.MottonenStatePreparation, num_wires=num_wires): 1}


@register_resources(_state_prep_standard_resources, name="mottonen")
def state_prep_standard(state, wires, **_):
    """Decompose ``StatePrep`` using the ``mottonen`` strategy."""
    templates.MottonenStatePreparation(state, wires)


add_decomps(StatePrep, state_prep_standard)
