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

"""Built-in decomposition rules for templates.subroutines.qchem.givens_pair."""

from pennylane2 import capture, compiler, math
from pennylane2.control_flow import for_loop
from pennylane2.decomposition import add_decomps, register_resources
from pennylane2.decomposition_rules.op_math.adjoint2 import adjoint_negate_angle
from pennylane2.decomposition_rules.rulesets import PBC_RULESET
from pennylane2.ops import PPR_4, PauliX, SingleExcitation, adjoint, change_op_basis
from pennylane2.ops.op_math.change_op_basis2 import _change_op_basis_abstract
from pennylane2.ops.subcircuit import subcircuit
from pennylane2.templates.subroutines.qchem.givens_pair import GivensPair
from pennylane2.templates.subroutines.rz_layer import RZLayer
from pennylane2.typing import Float, Wire
from pennylane2.wires import WiresLike


@register_resources({SingleExcitation: 2}, name="to_single_excitations")
def givens_pair_two_single_excitations(phi, wires, **_):
    """Decompose ``GivensPair`` into two ``SingleExcitation`` gates."""
    if capture.enabled() or compiler.active():
        wires = math.array(wires, like="jax")

    def _pair(i):
        SingleExcitation(phi, wires=[wires[2 * i], wires[2 * i + 1]])

    for_loop(2)(_pair)()


@subcircuit(arg_specs={"wires": Wire[4]})
@register_resources({PPR_4(1, "XX", wires=Wire[2]): 2, PauliX: 2})
def _GivensPairFrame(wires: WiresLike):
    if capture.enabled() or compiler.active():
        wires = math.array(wires, like="jax")

    def _pair(i):
        PPR_4(1, "XX", wires=[wires[2 * i], wires[2 * i + 1]])
        PauliX(wires[2 * i + 1])

    for_loop(2)(_pair)()


def _givens_pair_rzlayer_resources(work_wires, **_):
    frame = _GivensPairFrame(Wire[4])
    rotations = RZLayer(Float, Wire[4], Wire[len(work_wires)])
    return {_change_op_basis_abstract(frame, rotations, adjoint(frame)): 1}


@PBC_RULESET.add_decomps(GivensPair)
@register_resources(_givens_pair_rzlayer_resources, name="to_rz_layer")
def givens_pair_rzlayer(phi, wires, work_wires):
    r"""In the frame of the ``to_ppr_rz`` rule of SingleExcitation, a SingleExcitation on
    ``(p, q)`` is :math:`RZ(\phi/2)_p RZ(-\phi/2)_q`. Conjugating ``q`` with ``PauliX`` flips the
    second angle, so that both pairs together become four rotations by the same angle
    :math:`\phi/2`."""
    change_op_basis(_GivensPairFrame(wires), RZLayer(phi / 2, wires, work_wires))


add_decomps(GivensPair, givens_pair_two_single_excitations, givens_pair_rzlayer)
add_decomps("Adjoint(GivensPair)", adjoint_negate_angle)
