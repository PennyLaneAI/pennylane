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
"""Internal building blocks of the ripple-carry adder from
`arXiv:1709.06648 <https://arxiv.org/abs/1709.06648>`_ (figures 2 and 4).

Each block acts on the wires ``[c, x, y, aux]`` of a bit position with an input bit :math:`x`
(full adder), or on the wires ``[c, y, aux]`` of a bit position without input bit (half adder).

These operators are not meant to be used directly, but to compose adder decompositions such as
those of :class:`~.SemiAdder`. Each block assumes the state produced by the matching blocks of
an adder ladder, as stated in its docstring.
"""

from pennylane2.decomposition import register_resources
from pennylane2.ops import CNOT, adjoint, ctrl
from pennylane2.ops.subcircuit import subcircuit
from pennylane2.templates.subroutines.multix import MultiX
from pennylane2.typing import Bool, Wire
from pennylane2.wires import WiresLike

from .temporary_and import TemporaryAND


def _fanout_rep():
    return ctrl(MultiX(Bool[2], Wire[2]), Wire[1])


def _left_add_resources(wires):
    if len(wires) == 3:
        return {TemporaryAND: 1}
    return {_fanout_rep(): 1, CNOT: 1, TemporaryAND: 1}


@subcircuit(arg_specs={"wires": Wire[-1]})
@register_resources(_left_add_resources)
def LeftAdd(wires: WiresLike):
    r"""Left adder block, computing the output carry of a single bit position.

    The wires are ``[c, x, y, aux]`` for the input carry :math:`c`, the bits :math:`x` and
    :math:`y` to be added, and the zeroed output carry wire. Without input bit :math:`x`, the
    wires are ``[c, y, aux]``. The block acts as

    .. math::

        |c, x, y, 0\rangle &\mapsto |c, x\oplus c, y\oplus c, \operatorname{maj}(c, x, y)\rangle,\\
        |c, y, 0\rangle &\mapsto |c, y, c\cdot y\rangle.

    On three wires, the block is a :class:`~.TemporaryAND`.

    .. details::
        :title: Available decompositions

        .. decomposition-table:: "LeftAdd"
            :example: 4 wires

            .. decomposition-rule:: LeftAdd_decomp
                :image: /_static/decomposition_thumbnails/left_add_decomp.svg

                :class:`~.TemporaryAND` | :math:`1`
                :class:`~.MultiX` with 1 control | :math:`0` on 3 wires, :math:`1` on 4 wires
                :class:`~.CNOT` | :math:`0` on 3 wires, :math:`1` on 4 wires
    """
    if len(wires) == 3:
        TemporaryAND(wires)
        return
    ck, ik, tk, aux = wires
    ctrl(MultiX([1, 1], [ik, tk]), ck)
    TemporaryAND([ik, tk, aux])
    CNOT([ck, aux])


def _right_add_resources(wires):
    if len(wires) == 3:
        return {CNOT: 1, adjoint(TemporaryAND(Wire[3])): 1}
    return {CNOT: 3, adjoint(TemporaryAND(Wire[3])): 1}


@subcircuit(arg_specs={"wires": Wire[-1]})
@register_resources(_right_add_resources)
def RightAdd(wires: WiresLike):
    r"""Right adder block, uncomputing the carry of a single bit position and writing the sum bit.

    The wires are ``[c, x, y, aux]`` or ``[c, y, aux]`` as for :class:`~.LeftAdd`, whose output
    state this block expects:

    .. math::

        |c, x\oplus c, y\oplus c, \operatorname{maj}(c, x, y)\rangle
        &\mapsto |c, x, x\oplus y\oplus c, 0\rangle,\\
        |c, y, c\cdot y\rangle &\mapsto |c, y\oplus c, 0\rangle.

    .. details::
        :title: Available decompositions

        .. decomposition-table:: "RightAdd"
            :example: 4 wires

            .. decomposition-rule:: RightAdd_decomp
                :image: /_static/decomposition_thumbnails/right_add_decomp.svg

                :class:`Adjoint(TemporaryAND) <.TemporaryAND>` | :math:`1`
                :class:`~.CNOT` | :math:`1` on 3 wires, :math:`3` on 4 wires
    """
    if len(wires) == 3:
        adjoint(TemporaryAND(wires))
        CNOT(wires[:2])
        return
    ck, ik, tk, aux = wires
    CNOT([ck, aux])
    adjoint(TemporaryAND([ik, tk, aux]))
    CNOT([ck, ik])
    CNOT([ik, tk])


def _ctrl_right_add_resources(control_wires, wires, work_wires, work_wire_type):
    ctrl_cnot = ctrl(
        CNOT(Wire[2]),
        Wire[len(control_wires)],
        work_wires=Wire[len(work_wires)],
        work_wire_type=work_wire_type,
    )
    if len(wires) == 3:
        return {adjoint(TemporaryAND(Wire[3])): 1, ctrl_cnot: 1}
    return {CNOT: 1, _fanout_rep(): 1, adjoint(TemporaryAND(Wire[3])): 1, ctrl_cnot: 1}


@subcircuit(
    wire_argnames=("control_wires", "wires", "work_wires"),
    static_argnames=("work_wire_type",),
    arg_specs={"control_wires": Wire[-1], "wires": Wire[-1], "work_wires": Wire[-1]},
)
@register_resources(_ctrl_right_add_resources)
def CtrlRightAdd(
    control_wires: WiresLike,
    wires: WiresLike,
    work_wires: WiresLike = (),
    work_wire_type: str = "borrowed",
):
    r"""Right adder block in which only the sum bit is written controlled on ``control_wires``
    (figure 4 in `arXiv:1709.06648 <https://arxiv.org/abs/1709.06648>`_).

    The ``wires`` are ``[c, x, y, aux]`` or ``[c, y, aux]`` and the input state is as for
    :class:`~.RightAdd`. If all control wires are in the state :math:`|1\rangle`, this block
    acts like :class:`~.RightAdd`, otherwise it acts like the inverse of :class:`~.LeftAdd`.
    In particular, this is *not* a controlled :class:`~.RightAdd`.

    The ``work_wires`` and ``work_wire_type`` are passed on to the controlled ``CNOT``.

    .. details::
        :title: Available decompositions

        .. decomposition-table:: "CtrlRightAdd"
            :symbols: :math:`c` ``control_wires``
            :example: 4 ``wires``, :math:`c=1`

            .. decomposition-rule:: CtrlRightAdd_decomp
                :image: /_static/decomposition_thumbnails/ctrl_right_add_decomp.svg

                :class:`Adjoint(TemporaryAND) <.TemporaryAND>` | :math:`1` | 1
                :class:`~.CNOT` | :math:`0` on 3 ``wires``, :math:`1` on 4 ``wires`` | 1
                :class:`~.CNOT` with :math:`c` controls | :math:`1` | 1
                :class:`~.MultiX` with 1 control | :math:`0` on 3 ``wires``, :math:`1` on 4 ``wires`` | 1
    """
    kwargs = {"work_wires": work_wires, "work_wire_type": work_wire_type}
    if len(wires) == 3:
        adjoint(TemporaryAND(wires))
        ctrl(CNOT(wires[:2]), control_wires, **kwargs)
        return
    ck, ik, tk, aux = wires
    CNOT([ck, aux])
    adjoint(TemporaryAND([ik, tk, aux]))
    ctrl(CNOT([ik, tk]), control_wires, **kwargs)
    ctrl(MultiX([1, 1], [ik, tk]), ck)
