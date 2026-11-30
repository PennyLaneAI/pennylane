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

"""Symbolic decomposition rules for templates.subroutines.arithmetic.semi_adder."""

from pennylane.allocation import allocate
from pennylane.decomposition import add_decomps, register_condition, register_resources
from pennylane.decomposition.resources import resolve_work_wire_type
from pennylane.decomposition_rules.op_math.controlled2 import flip_zero_control
from pennylane.ops import CNOT, PPR_8, GlobalPhase, X, Z, adjoint, cond, ctrl, pauli_measure
from pennylane.ops.mid_measure.pauli_measure import PauliMeasure
from pennylane.templates.subroutines.arithmetic.semi_adder import (
    _controlled_right_ladder,
    _ctrl_middle_cnots,
    _effective_skip_input_pos,
    _left_ladder,
    _ppm_z_controlled_pauli,
    _semi_adder_ppm_condition,
    _semi_adder_standard_work_wires,
)
from pennylane.templates.subroutines.arithmetic.temporary_and import (
    TemporaryAND,
    _temporary_and_to_ppr,
)
from pennylane.typing import Float, Wire
from pennylane.wires import Wires


def _controlled_semi_adder_standard_resources(
    base,
    control_wires,
    control_values,  # pylint: disable=unused-argument
    work_wires,
    work_wire_type,
):
    r"""
    Resources calculated from `arXiv:1709.06648 <https://arxiv.org/abs/1709.06648>`_.

    ``control_values`` is unused: this resource function is only ever registered wrapped in
    ``flip_zero_control``, which normalizes control values to all-ones (accounting for any
    zero-valued controls itself via extra ``X`` gates) before this function ever runs.
    """
    x_wires = base.x_wires
    y_wires = base.y_wires
    base_work_wires = base.work_wires
    num_x_wires = len(x_wires)
    num_y_wires = len(y_wires)

    num_control_wires = len(control_wires)
    num_extra_work_wires = 0 if work_wires is None else len(work_wires)
    # The ctrl-CNOTs can use base work wires left over from the carry ladder.
    num_extra_work_wires_from_base = max(len(base_work_wires) - (num_y_wires - 1), 0)
    num_work_wires = num_extra_work_wires + num_extra_work_wires_from_base
    work_wire_type = resolve_work_wire_type(
        Wire[num_extra_work_wires_from_base], "zeroed", work_wires, work_wire_type
    )

    if num_y_wires == 1:
        return {
            ctrl(
                CNOT(Wire[2]),
                Wire[num_control_wires],
                work_wires=Wire[num_work_wires],
                work_wire_type=work_wire_type,
            ): 1
        }

    crossover = min(num_y_wires - 1, num_x_wires)

    # _left_ladder uses (num_y_wires - 1) TemporaryANDs
    # and 3 * (crossover - 1) CNOTs
    # _controlled_right_ladder uses (num_y_wires - 1) TemporaryANDs, (num_y_wires - 1) controlled
    # CNOTs, and 3 * (crossover - 1) CNOTs.
    # There is 1 additional ctrl-CNOT in the main function, and 2 * int(num_x_wires>=num_y_wires)
    # additional CNOTs computing the parity of the last carry and the MSB of x.
    num_cnots = 6 * (crossover - 1) + 2 * int(num_x_wires >= num_y_wires)
    num_ctrl_cnots = num_y_wires
    return {
        TemporaryAND: num_y_wires - 1,
        adjoint(TemporaryAND(Wire[3])): num_y_wires - 1,
        CNOT: num_cnots,
        ctrl(
            CNOT(Wire[2]),
            Wire[num_control_wires],
            work_wires=Wire[num_work_wires],
            work_wire_type=work_wire_type,
        ): num_ctrl_cnots,
    }


@register_resources(
    _controlled_semi_adder_standard_resources,
    work_wires=lambda base, *_, **__: _semi_adder_standard_work_wires(**base.arguments),
    name="controlled_carry_ladder",
)
def controlled_semi_adder_standard(  # pylint: disable=too-many-arguments
    base,
    control_wires,
    control_values=None,
    work_wires=None,
    work_wire_type="borrowed",
    carry_flip=None,
):
    r"""
    Decomposition extracted from `arXiv:1709.06648 <https://arxiv.org/abs/1709.06648>`_
    using building block described in Figure 4.
    """
    y_wires = base.y_wires
    x_wires = base.x_wires
    base_work_wires = base.work_wires
    # Slice out the needed work wires for the left and right ladders, the extra work wires
    # will be used as work wires for `ctrl`
    extra_work_wires_from_base = base_work_wires[len(y_wires) - 1 :]
    base_work_wires = list(base_work_wires[: len(y_wires) - 1])
    # The right ladder restores the work wires to zero, so they can be borrowed and returned.
    # ``allocate(0)`` records nothing when every work wire was already provided.
    num_to_allocate = max(len(y_wires) - 1 - len(base_work_wires), 0)
    with allocate(num_to_allocate, restored=True) as alloc_work_wires:
        base_work_wires += list(alloc_work_wires)
        work_wires = [] if work_wires is None else work_wires
        ctrl_work_wires = Wires.all_wires([work_wires, extra_work_wires_from_base])
        ctrl_work_wire_type = resolve_work_wire_type(
            extra_work_wires_from_base, "zeroed", work_wires, work_wire_type
        )
        ctrl_kwargs = {
            "control": control_wires,
            "control_values": control_values,
            "work_wires": ctrl_work_wires,
            "work_wire_type": ctrl_work_wire_type,
        }

        num_y_wires = len(y_wires)
        num_x_wires = len(x_wires)
        if num_y_wires == 1:
            ctrl(CNOT([x_wires[-1], y_wires[0]]), **ctrl_kwargs)
            return

        # Turn wires from big endian to little endian
        # Truncate x_wires, as values larger than 2**num_y_wires-1 can anyways not be stored
        x_wires = x_wires[::-1][:num_y_wires]
        y_wires = y_wires[::-1]
        work_wires = base_work_wires[::-1]

        skip_input_pos = _effective_skip_input_pos(len(x_wires), len(y_wires), [])
        _left_ladder(
            x_wires, y_wires, work_wires, carry_flip=carry_flip, skip_input_pos=skip_input_pos
        )

        x_msb = x_wires[-1] if num_x_wires >= num_y_wires else None
        _ctrl_middle_cnots(work_wires[-1], x_msb, y_wires[-1], **ctrl_kwargs)

        _controlled_right_ladder(x_wires, y_wires, work_wires, carry_flip=carry_flip, **ctrl_kwargs)


def _ppm_controlled_left_block(wires, zeroed=True):
    """Compute the carry while leaving the input and target bits unchanged."""
    ck, ik, tk, out, aux = wires
    PPR_8(1, "Y", [out])
    PPR_8(-1, "ZZY", [ck, tk, out])
    PPR_8(-1, "ZZY", [ck, ik, out])
    PPR_8(1, "ZZY", [ik, tk, out])
    _ppm_z_controlled_pauli([ck], [out], aux, target_basis="X", zeroed=zeroed)


def _ppm_controlled_erase_carry(wires):
    """Erase the output carry, preserving the input carry, input bit and target bit."""
    ck, ik, tk, out = wires

    def correct():
        Z(out)
        Z(ck)
        _ppm_z_controlled_pauli([ck, ik], [ck, tk], out, zeroed=False)

    def clean():
        outcome = pauli_measure("Z", [out])
        cond(outcome == 1, X)(out)

    readout = pauli_measure("X", [out])
    cond(readout == 1, correct, clean)()


def _ppm_erase_and(control, target_wires, out):
    """Erase a temporary AND of a control and a Z parity, restoring its target to zero."""

    def correct():
        Z(out)
        _ppm_z_controlled_pauli([control], target_wires, out, zeroed=False)

    def clean():
        outcome = pauli_measure("Z", [out])
        cond(outcome == 1, X)(out)

    readout = pauli_measure("X", [out])
    cond(readout == 1, correct, clean)()


def _ppm_controlled_sum(control, wires, zeroed=True):
    """Add ``control & (carry ^ input)`` using a temporary AND of the two parities."""
    ck, ik, tk, out, aux = wires
    PPR_8(1, "Y", [out])
    PPR_8(-1, "ZY", [control, out])
    PPR_8(-1, "ZZY", [ck, ik, out])
    PPR_8(1, "ZZZY", [control, ck, ik, out])
    _ppm_z_controlled_pauli([out], [tk], aux, target_basis="X", zeroed=zeroed)
    _ppm_erase_and(control, [ck, ik], out)


def _ppm_controlled_ladder(base, control, work_wires):
    """Compute carries, update the top bit and erase carries before each lower update."""
    num_bits = len(base.y_wires)
    aux, zero, top = work_wires[num_bits - 1 : num_bits + 2]
    x_wires = list(base.x_wires[::-1][:num_bits])
    x_wires += [zero] * (num_bits - len(x_wires))
    y_wires = list(base.y_wires[::-1])
    carries = [zero] + list(work_wires[: num_bits - 1])

    for i in range(num_bits - 1):
        _ppm_controlled_left_block(
            [carries[i], x_wires[i], y_wires[i], carries[i + 1], aux], zeroed=i % 2 == 0
        )
    _ppm_controlled_sum(
        control,
        [carries[-1], x_wires[-1], y_wires[-1], top, aux],
        zeroed=(num_bits - 1) % 2 == 0,
    )
    for i in reversed(range(num_bits - 1)):
        wires = [carries[i], x_wires[i], y_wires[i], carries[i + 1]]
        _ppm_controlled_erase_carry(wires)
        _ppm_controlled_sum(control, [*wires, aux], zeroed=i % 2 == 0)
    outcome = pauli_measure("Z", [aux])
    cond(outcome == 1, X)(aux)


def _controlled_semi_adder_ppm_condition(base, control_wires, **_):
    """The PPM rule requires capture or an active compiler and at least one control."""
    return len(control_wires) > 0 and _semi_adder_ppm_condition(base.x_wires, base.y_wires)


def _controlled_semi_adder_ppm_work_wires(
    base, control_wires, *_, work_wires=None, work_wire_type="borrowed", **__
):
    """Count the carry and control flags, gadget qubit, zero padding and top-bit AND."""
    num_available = len(base.work_wires)
    if work_wire_type == "zeroed" and work_wires is not None:
        num_available += len(work_wires)
    return {"zeroed": max(len(base.y_wires) + len(control_wires) + 1 - num_available, 0)}


def _controlled_semi_adder_ppm_resources(base, control_wires, *_, **__):
    """Upper bounds with every measurement-based uncomputation taking its correction."""
    num_bits = len(base.y_wires)
    num_carries = num_bits - 1
    num_control_flags = len(control_wires) - 1
    return {
        PPR_8(1, "Y", Wire[1]): num_carries + num_bits + num_control_flags,
        PPR_8(-1, "ZY", Wire[2]): num_bits + 2 * num_control_flags,
        PPR_8(-1, "ZZY", Wire[3]): 2 * num_carries + num_bits,
        PPR_8(1, "ZZY", Wire[3]): num_carries + num_control_flags,
        PPR_8(1, "ZZZY", Wire[4]): num_bits,
        PauliMeasure("X", wires=Wire[1]): 3 * num_bits - 1 + num_control_flags,
        PauliMeasure("Z", wires=Wire[1]): 3 * num_bits - 1 + num_control_flags,
        PauliMeasure("ZX", wires=Wire[2]): 2 * num_bits,
        PauliMeasure("ZZ", wires=Wire[2]): num_carries + num_bits + num_control_flags,
        PauliMeasure("XZ", wires=Wire[2]): num_control_flags,
        PauliMeasure("XX", wires=Wire[2]): num_carries,
        PauliMeasure("ZZZ", wires=Wire[3]): num_carries,
        PauliMeasure("XZZ", wires=Wire[3]): num_carries + num_bits,
        X: 5 * num_bits - 2 + num_control_flags,
        Z: 13 * num_bits - 7 + 3 * num_control_flags,
        GlobalPhase(Float): 2 * (num_carries + num_bits) + num_control_flags,
    }


@register_condition(_controlled_semi_adder_ppm_condition)
@register_resources(
    _controlled_semi_adder_ppm_resources,
    work_wires=_controlled_semi_adder_ppm_work_wires,
    exact=False,
)
def controlled_semi_adder_ppm(base, control_wires, work_wires=None, work_wire_type="borrowed", **_):
    """Gidney's Fig. 4 in PPRs and PPMs, with a TemporaryAND ladder for multiple controls.

    For three output bits, with bit 0 least significant, the block order is::

        carry(0) --> carry(1) --> sum(2) --> erase(1) --> sum(1) --> erase(0) --> sum(0)

    Carry blocks leave both input registers unchanged. Each lower sum reuses the
    outgoing carry erased immediately before it for its temporary AND; the top
    sum has a separate work wire. Control flags are computed before this sequence
    and erased afterwards. The shared auxiliary is reset after the final sum.

    Uses ``len(base.y_wires) + len(control_wires) + 1`` zeroed work wires and restores them.
    """
    zeroed_wires = list(base.work_wires)
    if work_wire_type == "zeroed" and work_wires is not None:
        zeroed_wires += list(work_wires)
    num_ladder_wires = len(base.y_wires) + 2
    num_controls = len(control_wires)
    num_missing = max(num_ladder_wires + num_controls - 1 - len(zeroed_wires), 0)
    with allocate(num_missing, restored=True) as new_wires:
        zeroed_wires += list(new_wires)
        control_chain = [control_wires[0]] + zeroed_wires[
            num_ladder_wires : num_ladder_wires + num_controls - 1
        ]
        for i in range(num_controls - 1):
            # TODO: Use TemporaryAND once Catalyst can lower rules spanning multiple qregs.
            # A control flag from new_wires and an input control belong to different qregs;
            # TemporaryAND then fails with "register-mode decomposition rule cannot span
            # multiple qregs yet". Calling its PPR rule directly also supports this case.
            _temporary_and_to_ppr(
                [control_chain[i], control_wires[i + 1], control_chain[i + 1]], [True, True]
            )

        _ppm_controlled_ladder(base, control_chain[-1], zeroed_wires)

        for i in reversed(range(num_controls - 1)):
            _ppm_erase_and(control_chain[i], [control_wires[i + 1]], control_chain[i + 1])


add_decomps(
    "C(SemiAdder)",
    flip_zero_control(controlled_semi_adder_standard, name="controlled_carry_ladder"),
    flip_zero_control(controlled_semi_adder_ppm),
)
