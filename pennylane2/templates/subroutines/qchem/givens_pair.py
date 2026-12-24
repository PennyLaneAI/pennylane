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
"""Contains the GivensPair template."""

from pennylane2.core.operator import Operator2
from pennylane2.typing import Float, TensorLike, Wire
from pennylane2.wires import Wires, WiresLike, validate_no_wire_overlaps


class GivensPair(Operator2):
    r"""Applies the same :class:`~.SingleExcitation` to two pairs of wires, for example to two spin
    channels.

    For the wires :math:`\{p_\uparrow , q_\uparrow , p_\downarrow, q_\downarrow\}`, this is

    .. math::

        \operatorname{GivensPair}(\phi) = G(\phi)_{p_\uparrow q_\uparrow}
        G(\phi)_{p_\downarrow q_\downarrow},

    where :math:`G(\phi)` is a :class:`~.SingleExcitation`. Basis rotations that act identically
    on both spin channels consist of such pairs.

    Args:
        phi (TensorLike): rotation angle :math:`\phi`
        wires (WiresLike): the four wires
            :math:`\{p_\uparrow , q_\uparrow , p_\downarrow, q_\downarrow\}`
        work_wires (WiresLike): zeroed auxiliary wires that decompositions may use.

    Raises:
        ValueError: if the number of wires is not four, or if ``wires`` and ``work_wires`` overlap

    It decomposes into two :class:`~.SingleExcitation` gates or, in a Clifford frame, into a single
    :class:`~.RZLayer` that applies :math:`\phi/2` to all four wires, see the table below.

    .. details::
        :title: Available decompositions

        .. decomposition-table:: qp.GivensPair

            .. decomposition-rule:: to_single_excitations
                :image: /_static/decomposition_thumbnails/givens_pair_single_excitations.svg

                :class:`~.SingleExcitation` | :math:`2`

            .. decomposition-rule:: to_rz_layer
                :image: /_static/decomposition_thumbnails/givens_pair_rz_layer.svg
                :where: the :class:`~.RZLayer` applies :math:`\phi/2` to all four wires and
                    receives the ``work_wires``

                :class:`PPR_4(1, "XX") <.PPR_4>` | :math:`2`
                :class:`PPR_4(-1, "XX") <.PPR_4>` | :math:`2`
                :class:`~.X` | :math:`4`
                :class:`~.RZLayer` on four wires | :math:`1`

            .. decomposition-rule:: negate_angle
                :image: /_static/decomposition_thumbnails/givens_pair_adjoint.svg
                :region: adjoint
                :where: ``phi`` changes sign

                :class:`~.GivensPair` | :math:`1`
    """

    dynamic_argnames = ("phi",)
    wire_argnames = ("wires", "work_wires")
    arg_specs = {"phi": Float, "wires": Wire[4], "work_wires": Wire[-1]}

    grad_method = None

    def __init__(self, phi: TensorLike, wires: WiresLike, work_wires: WiresLike = ()):
        wires = Wires(wires)
        work_wires = Wires(work_wires)
        validate_no_wire_overlaps({"wires": wires, "work_wires": work_wires})

        super().__init__(phi, wires=wires, work_wires=work_wires)

    @property
    def wires(self) -> Wires:
        """All wires involved in the operation, with the work wires last."""
        return self.arguments["wires"] + self.work_wires

    def adjoint(self) -> "GivensPair":
        return GivensPair(-self.phi, **self.wire_args)
