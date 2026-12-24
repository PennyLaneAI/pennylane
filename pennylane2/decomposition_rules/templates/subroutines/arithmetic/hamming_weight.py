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
"""
Private helper for computing the Hamming weight of a register in place, with
:class:`~.TemporaryAND` and :class:`~.CNOT` gates.
"""

from pennylane2.decomposition import register_resources
from pennylane2.ops import CNOT, subcircuit
from pennylane2.templates import TemporaryAND


def _left_block(wires: list):
    """Left full adder unit. Wires are input carry, input bit, target bit and output carry."""
    ck, ik, tk, aux = wires
    CNOT([ck, ik])
    CNOT([ck, tk])
    TemporaryAND([ik, tk, aux])
    CNOT([ck, aux])


_left_block_zeroed = TemporaryAND
"""Left half adder unit. Wires are input carry, target bit and output carry."""


def _hamming_weight_resources(wires, **_):
    # Level j adds floor(n / 2^j) bits, with a half adder if this number is even, i.e., if bit j
    # of n is zero. Summing over all levels gives n - ||n||_H adders, ell(n) - ||n||_H of
    # which are half adders, with ell(n) the number of bits of n and ||n||_H its Hamming weight.
    n = len(wires)
    num_full_adders = n - n.bit_length()
    num_half_adders = n.bit_length() - n.bit_count()
    return {
        TemporaryAND: num_full_adders + num_half_adders,
        CNOT: 5 * num_full_adders + num_half_adders,
    }


@subcircuit(wire_argnames=("wires", "carry_wires"))
@register_resources(_hamming_weight_resources)
def _HammingWeight(wires, carry_wires):
    r"""Compute the Hamming weight of ``wires`` in place.

    The bits are summed by their weight :math:`2^j`, starting with all inputs at weight
    :math:`1`. Each full adder adds two bits of weight :math:`2^j` onto the last one and writes
    their carry, of weight :math:`2^{j+1}`, onto a zeroed carry wire. For an even number of bits
    of weight :math:`2^j`, a half adder adds the remaining one. Each adder uses one
    :class:`~.TemporaryAND`, for a total of :math:`n - \|n\|_H` carry wires and ANDs, where
    :math:`n` is the number of ``wires`` and :math:`\|n\|_H` its Hamming weight. For example, for
    6 wires we get:

    .. code-block:: text

                  ┌─── full adder ──┐ ┌─── full adder ──┐ ┌ half adder ┐ ┌─── full adder ──┐
        wires[0]: ─╭X────╭●───────╭●─────────────────────────────────────────────────────────┤
        wires[1]: ─╰●─╭●─│──╭●─╭●─│──────────────────────────────────────────────────────────┤
        wires[2]: ────│──│──│──│──│────╭X────╭●───────╭●─────────────────────────────────────┤
        wires[3]: ────│──│──│──│──│────╰●─╭●─│──╭●─╭●─│──────────────────────────────────────┤
        wires[4]: ────│──│──│──│──│───────│──│──│──│──│────╭●─╭●─────────────────────────────┤
        wires[5]: ────╰X─├●─│──╰X─╰X──────╰X─├●─│──╰X─╰X───├●─╰X─────────────────────────────┤ bit 0
        carry[0]: ───────│──│────────────────│──│──────────╰⊕────────────────╭X─╭●────╭X─╭X──┤ bit 1
        carry[1]: ───────│──│────────────────│──│────────────────────────────│──├⊕─╭X─│──│───┤ bit 2
        carry[2]: ───────╰⊕─╰X───────────────│──│─────────────────────────╭X─│──╰●─│──│──╰●──┤
        carry[3]: ───────────────────────────╰⊕─╰X────────────────────────╰●─╰●────╰●─╰●─────┤

    The gates with a ``⊕`` target are :class:`~.TemporaryAND` gates, all others are
    :class:`~.CNOT` gates.

    The adders in this diagram add up the following bits:

    .. code-block:: text

        weight  adder  adds                            sum onto          carry onto
        1       full   wires[0] + wires[1] + wires[5]  wires[5]          carry[2]
        1       full   wires[2] + wires[3] + wires[5]  wires[5]          carry[3]
        1       half   wires[4] + wires[5]             wires[5] = bit 0  carry[0]
        2       full   carry[2] + carry[3] + carry[0]  carry[0] = bit 1  carry[1] = bit 2

    At weight :math:`1`, we add the six input bits onto ``wires[5]``, one or two at a time,
    so that it holds bit :math:`0` in the end. The three carries ``carry[2]``, ``carry[3]`` and
    ``carry[0]`` have weight :math:`2` and are raised to the next level, where we add them onto
    ``carry[0]``, which then holds bit :math:`1`. The carry of this last adder has weight
    :math:`4`, so it is bit :math:`2`, and there is nothing left to add.

    Bit :math:`0` of the Hamming weight ends up on ``wires[-1]``, and bit :math:`j>0` on
    ``carry_wires[j - 1]``. All other wires are left in garbage states, so that this helper
    method must be used in conjunction with its adjoint to return the system wires to their previous
    state, and only specific operations (e.g. phases) are allowed between ``_HammingWeight``
    and its uncomputation.

    Args:
        wires (Sequence): the ``n`` input wires
        carry_wires (Sequence): at least :math:`n - \|n\|_H` wires in the zero state
    """
    # Each bit of the Hamming weight above bit 0 needs one level of adders. The last carry of
    # level j goes onto out_wires[j], which ends up holding bit j + 1, and all other carries go
    # onto spare wires
    log_n = len(wires).bit_length() - 1
    out_wires, spare_wires = carry_wires[:log_n], carry_wires[log_n:]
    for j in range(log_n):
        # Add all bits of weight 2^j onto the last one, and collect their carries, which are
        # the bits of weight 2^(j+1) for the next level
        *addends, total = wires
        num_adders = len(wires) // 2
        carries = [*spare_wires[: num_adders - 1], out_wires[j]]
        spare_wires = spare_wires[num_adders - 1 :]
        for i, carry in enumerate(carries):
            a = addends[2 * i]
            if 2 * i + 1 < len(addends):
                # Full adder: compute the carry of a + c + total, and leave the sum bit on total
                c = addends[2 * i + 1]
                _left_block([c, a, total, carry])
                CNOT([c, total])
            else:
                # For an even number of bits, a is left over and only needs a half adder
                _left_block_zeroed([a, total, carry])
            CNOT([a, total])
        wires = carries
