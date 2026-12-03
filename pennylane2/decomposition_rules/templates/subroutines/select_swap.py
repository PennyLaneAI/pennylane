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


"""Built-in decomposition rules for templates.subroutines.select_swap."""

from pennylane2 import capture, math
from pennylane2.decomposition import add_decomps, register_condition, register_resources
from pennylane2.decomposition_rules.templates.subroutines.qrom_load import (
    _calculate_select_swap_sizes,
    _measure_and_reset,
    _measure_and_reset_resources,
    _phase_fixup,
    _phase_fixup_resources,
    _select_ops,
    _select_swap_table,
    _swap_ops,
)
from pennylane2.ops import SWAP, ctrl
from pennylane2.templates.subroutines.qrom_load import QROMLoad
from pennylane2.templates.subroutines.select_swap import SelectSwap
from pennylane2.typing import Bool, Wire
from pennylane2.wires import Wires


def _select_swap_sizes(bitstrings, control_wires, target_wires, work_wires):
    return _calculate_select_swap_sizes(
        len(bitstrings), len(control_wires), len(target_wires), len(work_wires), clean=False
    )


def _select_swap_resources(bitstrings, control_wires, target_wires, work_wires):
    num_control_wires_select, num_work_wires_select, _, num_work_wires_cswap, depth = (
        _select_swap_sizes(bitstrings, control_wires, target_wires, work_wires)
    )
    num_targets = len(target_wires)
    num_columns = -(-len(bitstrings) // depth)
    select_rep = QROMLoad(
        Bool[num_columns, depth * num_targets],
        Wire[num_control_wires_select],
        Wire[depth * num_targets],
        Wire[min(num_work_wires_select, max(0, num_control_wires_select - 1))],
    )
    resources = {select_rep: 1}
    if depth > 1:
        cswap_rep = ctrl(
            SWAP(Wire[2]),
            control=Wire[1],
            work_wires=Wire[num_work_wires_cswap],
            work_wire_type="zeroed",
        )
        resources[cswap_rep] = num_targets * (depth - 1)
    return resources


@register_resources(_select_swap_resources, name="select_swap")
def select_swap(bitstrings, control_wires, target_wires, work_wires):
    """Decompose ``SelectSwap`` using the ``select_swap`` strategy."""
    num_control_wires_select, _, num_work_wires_swap, num_work_wires_cswap, depth = (
        _select_swap_sizes(bitstrings, control_wires, target_wires, work_wires)
    )

    swap_work_wires = work_wires[:num_work_wires_swap]
    num_work_wires_select = max(0, num_control_wires_select - 1)
    select_work_wires = work_wires[
        num_work_wires_swap : num_work_wires_swap + num_work_wires_select
    ]
    # The Select block returns its work wires to |0>, so the CSWAPs can borrow one of them.
    cswap_work_wires = work_wires[num_work_wires_swap : num_work_wires_swap + num_work_wires_cswap]
    swap_wires = Wires(target_wires) + Wires(swap_work_wires)

    _select_ops(
        bitstrings,
        depth,
        target_wires,
        swap_wires,
        control_wires[:num_control_wires_select],
        select_work_wires,
        zeroed_targets=True,
    )
    _swap_ops(control_wires[num_control_wires_select:], swap_wires, target_wires, cswap_work_wires)


def _adjoint_select_swap_measurement_resources(base):
    *_, depth = _select_swap_sizes(
        base.bitstrings, base.control_wires, base.target_wires, base.work_wires
    )
    num_targets = len(base.target_wires)
    num_entries = depth * -(-len(base.bitstrings) // depth)
    resources = _phase_fixup_resources(
        num_entries, len(base.control_wires), num_targets + len(base.work_wires)
    )
    for op, count in _measure_and_reset_resources(depth * num_targets).items():
        resources[op] += count
    return resources


@register_condition(lambda base: capture.enabled() and len(base.control_wires) > 0)
@register_resources(_adjoint_select_swap_measurement_resources, exact=False, name="measurement")
def adjoint_select_swap_measurement(base):
    r"""Uncomputation of SelectSwap with measurements and a phase fixup, following Appendix C of
    `arXiv:1902.02134 <https://arxiv.org/abs/1902.02134>`__.

    After ``SelectSwap``, the :math:`k` columns of :math:`n` wires made up of the target wires and
    the first :math:`n(k-1)` work wires hold the :math:`k` bitstrings that were loaded in
    parallel, permuted by the SWAP network depending on the least-significant address bits. All
    other work wires are in the :math:`|0\rangle` state.

    These :math:`nk` wires are measured in the :math:`X` basis and reset to :math:`|0\rangle`.
    With outcomes :math:`m_p` on column :math:`p`, this leaves the phase
    :math:`(-1)^{\sum_p m_p\cdot b_{\pi_i(p)}}` on each address :math:`i`, where
    :math:`b_{\pi_i(p)}` is the bitstring that ``SelectSwap`` moved into column :math:`p`.
    Unlike when inverting the SWAP network first, this phase depends on all address bits, and it
    is undone with the same phase fixup as in the measurement-based uncomputation of
    :class:`~.QROMLoad`, with all target and work wires as auxiliary wires.
    """
    bitstrings = math.cast(base.bitstrings, int)
    target_wires, work_wires = base.target_wires, base.work_wires
    _, _, num_work_wires_swap, _, depth = _select_swap_sizes(
        bitstrings, base.control_wires, target_wires, work_wires
    )

    outcomes = _measure_and_reset(Wires(target_wires) + Wires(work_wires[:num_work_wires_swap]))
    table = _select_swap_table(bitstrings, depth)
    fixups = math.dot(table, math.cast(math.stack(outcomes), int)) % 2
    _phase_fixup(fixups, base.control_wires, Wires(target_wires) + Wires(work_wires))


add_decomps(SelectSwap, select_swap)


add_decomps("Adjoint(SelectSwap)", adjoint_select_swap_measurement)
