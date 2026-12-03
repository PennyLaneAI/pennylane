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

The left half adder block is :class:`~.TemporaryAND` itself, available under the alias
``LeftHalfAdder``.

These operators are not meant to be used directly, but to compose adder decompositions such as
those of :class:`~.SemiAdder`. Each block assumes the state produced by the matching blocks of
an adder ladder, as stated in its docstring.
"""

from pennylane2.decomposition import register_resources
from pennylane2.ops import CNOT, adjoint, ctrl
from pennylane2.ops.subcircuit import subcircuit
from pennylane2.typing import Wire
from pennylane2.wires import WiresLike

from .temporary_and import TemporaryAND

LeftHalfAdder = TemporaryAND
r"""LeftHalfAdder(wires, control_values)
The left half adder block, i.e., the :class:`~.TemporaryAND` operator.

.. seealso:: The alias :class:`~.TemporaryAND` for more details.
"""


@subcircuit(arg_specs={"wires": Wire[4]})
@register_resources({CNOT: 3, TemporaryAND: 1})
def LeftFullAdder(wires: WiresLike):
    r"""Left full adder block, computing the carry of a single bit position.

    The wires are ``[c, x, y, aux]`` for the input carry :math:`c`, the bits :math:`x` and
    :math:`y` to be added, and the zeroed output carry wire. The block acts as

    .. math::

        |c, x, y, 0\rangle \mapsto |c, x\oplus c, y\oplus c, \operatorname{maj}(c, x, y)\rangle.

    .. details::
        :title: Available decompositions

        .. decomposition-table:: "LeftFullAdder"

            .. decomposition-rule:: LeftFullAdder_decomp
                :image: /_static/decomposition_thumbnails/left_full_adder_decomp.svg

                :class:`~.TemporaryAND` | :math:`1`
                :class:`~.CNOT` | :math:`3`
    """
    ck, ik, tk, aux = wires
    CNOT([ck, ik])
    CNOT([ck, tk])
    TemporaryAND([ik, tk, aux])
    CNOT([ck, aux])


@subcircuit(arg_specs={"wires": Wire[4]})
@register_resources({CNOT: 3, adjoint(TemporaryAND(Wire[3])): 1})
def RightFullAdder(wires: WiresLike):
    r"""Right full adder block, uncomputing the carry of a single bit position and writing the
    sum bit.

    The wires are ``[c, x, y, aux]`` as for :class:`~.LeftFullAdder`, whose output state
    this block expects:

    .. math::

        |c, x\oplus c, y\oplus c, \operatorname{maj}(c, x, y)\rangle
        \mapsto |c, x, x\oplus y\oplus c, 0\rangle.

    .. details::
        :title: Available decompositions

        .. decomposition-table:: "RightFullAdder"

            .. decomposition-rule:: RightFullAdder_decomp
                :image: /_static/decomposition_thumbnails/right_full_adder_decomp.svg

                :class:`Adjoint(TemporaryAND) <.TemporaryAND>` | :math:`1`
                :class:`~.CNOT` | :math:`3`
    """
    ck, ik, tk, aux = wires
    CNOT([ck, aux])
    adjoint(TemporaryAND([ik, tk, aux]))
    CNOT([ck, ik])
    CNOT([ik, tk])


@subcircuit(arg_specs={"wires": Wire[3]})
@register_resources({CNOT: 1, adjoint(TemporaryAND(Wire[3])): 1})
def RightHalfAdder(wires: WiresLike):
    r"""Right half adder block, uncomputing the carry of a bit position without input bit and
    writing the sum bit.

    The wires are ``[c, y, aux]`` for the input carry :math:`c`, the bit :math:`y` and the
    output carry computed by ``LeftHalfAdder``, i.e., :class:`~.TemporaryAND`:

    .. math::

        |c, y, c\cdot y\rangle \mapsto |c, y\oplus c, 0\rangle.

    .. details::
        :title: Available decompositions

        .. decomposition-table:: "RightHalfAdder"

            .. decomposition-rule:: RightHalfAdder_decomp
                :image: /_static/decomposition_thumbnails/right_half_adder_decomp.svg

                :class:`Adjoint(TemporaryAND) <.TemporaryAND>` | :math:`1`
                :class:`~.CNOT` | :math:`1`
    """
    adjoint(TemporaryAND(wires))
    CNOT(wires[:2])


def _ctrl_cnot_rep(control_wires, work_wires, work_wire_type):
    return ctrl(
        CNOT(Wire[2]),
        Wire[len(control_wires)],
        work_wires=Wire[len(work_wires)],
        work_wire_type=work_wire_type,
    )


def _ctrl_right_full_adder_resources(control_wires, wires, work_wires, work_wire_type):
    # pylint: disable=unused-argument
    return {
        CNOT: 3,
        adjoint(TemporaryAND(Wire[3])): 1,
        _ctrl_cnot_rep(control_wires, work_wires, work_wire_type): 1,
    }


@subcircuit(
    wire_argnames=("control_wires", "wires", "work_wires"),
    static_argnames=("work_wire_type",),
    arg_specs={"control_wires": Wire[-1], "wires": Wire[4], "work_wires": Wire[-1]},
)
@register_resources(_ctrl_right_full_adder_resources)
def CtrlRightFullAdder(
    control_wires: WiresLike,
    wires: WiresLike,
    work_wires: WiresLike = (),
    work_wire_type: str = "borrowed",
):
    r"""Right full adder block in which only the sum bit is written controlled on
    ``control_wires`` (figure 4 in `arXiv:1709.06648 <https://arxiv.org/abs/1709.06648>`_).

    The ``wires`` are ``[c, x, y, aux]`` and the input state is as for
    :class:`~.RightFullAdder`. If all control wires are in the state :math:`|1\rangle`,
    this block acts like :class:`~.RightFullAdder`, otherwise it acts like the inverse of
    :class:`~.LeftFullAdder`. In particular, this is *not* a controlled
    :class:`~.RightFullAdder`.

    The ``work_wires`` and ``work_wire_type`` are passed on to the controlled ``CNOT``.

    .. details::
        :title: Available decompositions

        .. decomposition-table:: "CtrlRightFullAdder"
            :symbols: :math:`c` ``control_wires``
            :example: :math:`c=1`

            .. decomposition-rule:: CtrlRightFullAdder_decomp
                :image: /_static/decomposition_thumbnails/ctrl_right_full_adder_decomp.svg

                :class:`Adjoint(TemporaryAND) <.TemporaryAND>` | :math:`1` | 1
                :class:`~.CNOT` | :math:`3` | 3
                :class:`~.CNOT` with :math:`c` controls | :math:`1` | 1
    """
    ck, ik, tk, aux = wires
    CNOT([ck, aux])
    adjoint(TemporaryAND([ik, tk, aux]))
    ctrl(CNOT([ik, tk]), control_wires, work_wires=work_wires, work_wire_type=work_wire_type)
    CNOT([ck, tk])
    CNOT([ck, ik])


def _ctrl_right_half_adder_resources(control_wires, wires, work_wires, work_wire_type):
    # pylint: disable=unused-argument
    return {
        adjoint(TemporaryAND(Wire[3])): 1,
        _ctrl_cnot_rep(control_wires, work_wires, work_wire_type): 1,
    }


@subcircuit(
    wire_argnames=("control_wires", "wires", "work_wires"),
    static_argnames=("work_wire_type",),
    arg_specs={"control_wires": Wire[-1], "wires": Wire[3], "work_wires": Wire[-1]},
)
@register_resources(_ctrl_right_half_adder_resources)
def CtrlRightHalfAdder(
    control_wires: WiresLike,
    wires: WiresLike,
    work_wires: WiresLike = (),
    work_wire_type: str = "borrowed",
):
    r"""Right half adder block in which only the sum bit is written controlled on
    ``control_wires`` (figure 4 in `arXiv:1709.06648 <https://arxiv.org/abs/1709.06648>`_).

    The ``wires`` are ``[c, y, aux]`` and the input state is as for
    :class:`~.RightHalfAdder`. If all control wires are in the state :math:`|1\rangle`,
    this block acts like :class:`~.RightHalfAdder`, otherwise it acts like the inverse of
    ``LeftHalfAdder``, i.e., of :class:`~.TemporaryAND`.

    The ``work_wires`` and ``work_wire_type`` are passed on to the controlled ``CNOT``.

    .. details::
        :title: Available decompositions

        .. decomposition-table:: "CtrlRightHalfAdder"
            :symbols: :math:`c` ``control_wires``
            :example: :math:`c=1`

            .. decomposition-rule:: CtrlRightHalfAdder_decomp
                :image: /_static/decomposition_thumbnails/ctrl_right_half_adder_decomp.svg

                :class:`Adjoint(TemporaryAND) <.TemporaryAND>` | :math:`1` | 1
                :class:`~.CNOT` with :math:`c` controls | :math:`1` | 1
    """
    adjoint(TemporaryAND(wires))
    ctrl(CNOT(wires[:2]), control_wires, work_wires=work_wires, work_wire_type=work_wire_type)
