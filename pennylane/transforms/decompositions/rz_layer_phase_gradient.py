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
r"""
Factory that produces a decomposition rule for :class:`~.RZLayer` in terms of
`phase gradient states <https://pennylane.ai/compilation/phase-gradient/b-rotations>`__.
"""

import numpy as np

import pennylane as qp
from pennylane.ops.op_math import ChangeOpBasis2
from pennylane.templates.subroutines.arithmetic.hamming_weight import _HammingWeight
from pennylane.typing import Bool, Float, Wire

from .rz_phase_gradient import make_rz_to_phase_gradient_decomp, validate_phase_gradient_wires


def _signed_add(table, var_wires, sign_wires, registers):
    r"""Add the entry of the lookup table ``table`` at the input on ``var_wires``, least
    significant bit first, to the phase gradient register, or subtract it if the sign wire, if
    any, is in the state :math:`|1\rangle`. ``sign_wires`` holds zero or one wire, and
    ``registers`` the angle, phase gradient and adder work wires.

    A :class:`~.QROMLoad` loads the table into the angle wires and its adjoint unloads it again,
    both using the adder work wires. The entries are taken modulo :math:`2^b` for :math:`b` angle
    wires, so that negative entries are loaded as their two's complement. The subtraction
    complements the phase gradient register around the addition.

    The integer dtype of ``table`` limits the number of bits: with 32-bit integers, the jax
    default without x64, keep ``len(angle_wires) <= 28``, which leaves headroom for computing the
    tables, or enable x64.
    """
    angle_wires, phase_grad_wires, work_wires = registers
    bits = qp.math.int_to_binary(table, len(angle_wires))
    load = qp.QROMLoad(bits, var_wires[::-1], angle_wires, work_wires)
    add = qp.SemiAdder(angle_wires, phase_grad_wires, work_wires)
    if len(sign_wires):
        flip = qp.ctrl(qp.MultiX([1] * len(phase_grad_wires), phase_grad_wires), sign_wires[0])
        add = qp.change_op_basis(flip, add, flip)
    return qp.change_op_basis(load, add)


def _signed_add_rep(num_entries, num_bits, num_work_wires, num_sign_wires):
    """Resource representation of :func:`~._signed_add` for a table with ``num_entries`` entries,
    ``num_bits`` angle wires, ``num_work_wires`` adder work wires and ``num_sign_wires`` sign
    wires."""
    num_vars = (num_entries - 1).bit_length()
    load = qp.QROMLoad(
        Bool[num_entries, num_bits], Wire[num_vars], Wire[num_bits], Wire[num_work_wires]
    )
    add = qp.SemiAdder(Wire[num_bits], Wire[num_bits], Wire[num_work_wires])
    if num_sign_wires:
        flip = qp.ctrl(qp.MultiX(Bool[num_bits], Wire[num_bits]), control=Wire[1])
        add = ChangeOpBasis2(flip, add, flip)
    return ChangeOpBasis2(load, add)


def _angle_ints(angles, num_bits):
    r"""Integers whose ``num_bits`` bits are the binary decimals of ``angles`` in units of
    :math:`2\pi`."""
    powers_of_two = 2 ** qp.math.arange(num_bits - 1, -1, -1)
    return qp.math.binary_decimals(angles, num_bits, unit=2 * np.pi) @ powers_of_two


def _equal_angle_block(theta, wires, work_wires, registers):
    r"""Apply :math:`R_Z(\theta)` to each of the :math:`m > 1` ``wires`` with a single
    :func:`~._signed_add`. For odd :math:`m`, this omits the ``GlobalPhase(m * theta / 2)``, which
    the rule applies separately.

    For odd :math:`m`, the rotations apply the phase :math:`\exp(-i\theta (m/2 - h))`, where
    :math:`h` is the Hamming weight of the wires. We compute :math:`h` in place, see
    :func:`~._HammingWeight`, and add the lookup table :math:`L(h) = k h \bmod 2^b` to the phase
    gradient register of :math:`b` wires, where :math:`\theta \approx 2\pi k / 2^b`.

    For even :math:`m`, we avoid the global phase with the sign wire :math:`s` = ``wires[-1]``.
    With the parities :math:`y_i = x_i \oplus x_s` of the other wires, the rotations apply the
    phase :math:`\exp(-i\theta z_s (m/2 - h))`, where :math:`z_s = (-1)^{x_s}` and :math:`h` is
    the Hamming weight of the parities. We compute the parities and :math:`h` in place, and add
    the lookup table :math:`L(h) = -k (m/2 - h) \bmod 2^b`, or subtract it if :math:`x_s = 1`.

    The table has an entry for each :math:`h \leq n`, with :math:`n` the number of wires of the
    Hamming weight, whose carries use the ``work_wires``.
    """
    m = len(wires)
    # For even m, we compute the Hamming weight of all but the sign wire
    n = m - 1 + m % 2
    hw_wires, sign_wires = wires[:n], wires[n:]
    var_wires = [hw_wires[-1], *work_wires[: n.bit_length() - 1]]
    k = _angle_ints(theta, len(registers[0]))
    weights = qp.math.arange(n + 1)
    table = k * weights if m % 2 else -k * (m // 2 - weights)
    signed_add = _signed_add(table, var_wires, sign_wires, registers)
    hamming_weight = _HammingWeight(hw_wires, work_wires[: n - n.bit_count()])
    if m % 2:
        qp.change_op_basis(hamming_weight, signed_add)
        return
    # XOR the sign wire into the other wires, which is its own inverse
    parities = qp.ctrl(qp.MultiX([1] * n, hw_wires), control=sign_wires[0])
    qp.change_op_basis(parities, qp.change_op_basis(hamming_weight, signed_add), parities)


def _equal_angle_block_rep(num_wires, num_bits, num_work_wires):
    """Resource representation of :func:`~._equal_angle_block` on ``num_wires`` wires, with
    ``num_bits`` angle wires and ``num_work_wires`` adder work wires."""
    n = num_wires - 1 + num_wires % 2
    num_sign_wires = 1 - num_wires % 2
    hamming_weight = _HammingWeight(Wire[n], Wire[n - n.bit_count()])
    signed_add = _signed_add_rep(n + 1, num_bits, num_work_wires, num_sign_wires)
    if num_wires % 2:
        return ChangeOpBasis2(hamming_weight, signed_add)
    parities = qp.ctrl(qp.MultiX(Bool[n], Wire[n]), control=Wire[1])
    return ChangeOpBasis2(parities, ChangeOpBasis2(hamming_weight, signed_add), parities)


def _num_carry_wires(num_wires):
    """Number of work wires that the Hamming weight of the phase gradient rule uses."""
    if num_wires == 1:
        return 0
    n = num_wires - 1 + num_wires % 2
    return n - n.bit_count()


def make_rzlayer_to_phase_gradient_decomp(angle_wires, phase_grad_wires, work_wires):
    r"""
    Create a custom decomposition rule for :class:`~.RZLayer` operators, in which the rotations by
    an equal angle share one :class:`~.SemiAdder` of the
    `phase gradient decomposition <https://pennylane.ai/compilation/phase-gradient/b-rotations>`__.

    As for :func:`~.make_rz_to_phase_gradient_decomp`, the auxiliary wires of the phase gradient
    decomposition are taken as inputs and bound into the created decomposition rule, which can
    then be registered with :func:`~pennylane.decomposition.add_decomps`. The rule decomposes an
    :class:`~.RZLayer` on :math:`m` wires as follows:

    * **m > 1.** The :math:`m` rotations by an equal angle use one addition. For odd :math:`m`,
      they apply a multiple of the angle that depends on the Hamming weight of the wires, and a
      global phase, which the rule applies with a :class:`~.GlobalPhase`.
      For even :math:`m`, the multiple depends on the Hamming weight of the parities of the
      first :math:`m-1` wires with the last one, and is added or subtracted depending on the last
      wire, without a global phase. The rule computes the Hamming weight in place with
      :math:`n - \|n\|_H` :class:`~.TemporaryAND` gates, loads the multiple from a lookup table
      into the angle wires with a :class:`~.QROMLoad` of :math:`n + 1` entries on :math:`r`
      control wires, adds it, and unloads it with the adjoint :class:`~.QROMLoad`. Here,
      :math:`n=m` for odd and :math:`n=m-1` for even :math:`m`, :math:`\|n\|_H` is the Hamming
      weight of :math:`n`, and :math:`r` the number of bits of :math:`n`.
    * **m = 1.** The rotation uses the circuit of :func:`~.make_rz_to_phase_gradient_decomp`,
      including its :class:`~.GlobalPhase`.

    Each of the :class:`~.TemporaryAND` gates targets a work wire. The rule takes these work
    wires from the ``work_wires`` that the adder does not need, together with the ``work_wires``
    of the :class:`~.RZLayer`. If there are too few,
    it allocates the missing ones dynamically, which excludes it from compilation with Catalyst.
    The ``work_wires`` of the rule and those of the :class:`~.RZLayer` must not overlap.

    The rotations have the precision of :func:`~.make_rz_to_phase_gradient_decomp` with the same
    registers: their angle is rounded to :math:`b` = ``len(angle_wires)`` binary decimals in units
    of :math:`2\pi`.

    Parameters:
        angle_wires (Wires): wires that encode the binary representation of the rotation angle
        phase_grad_wires (Wires): wires that carry a phase gradient state. Should have the same
            length as ``angle_wires``.
        work_wires (Wires): work wires for the :class:`~.SemiAdder` and :class:`~.QROMLoad`
            decompositions, of which at least ``len(angle_wires) - 1`` are required. Any further
            ones are used by the :class:`~.TemporaryAND` gates described above.

    Returns:
        qp.decomposition.DecompositionRule: decomposition rule to be used within
        :func:`~.pennylane.decompose`.

    .. seealso:: :func:`~.make_rz_to_phase_gradient_decomp`

    **Example**

    We decompose four rotations by an equal angle, with one work wire. We register the rule
    and make rotations expensive in the gate set, so that the decomposition favours the rule:

    .. code-block:: python

        import pennylane as qp
        from pennylane.transforms.decompositions import make_rzlayer_to_phase_gradient_decomp

        custom_decomp = make_rzlayer_to_phase_gradient_decomp(
            angle_wires=[5, 6, 7], phase_grad_wires=[8, 9, 10], work_wires=[11, 12]
        )
        qp.add_decomps(qp.RZLayer, custom_decomp)
        gate_set = {
            "RZ": 100, "PhaseShift": 100, "GlobalPhase": 1, "CNOT": 1, "MultiX": 1,
            "C(MultiX)": 1, "TemporaryAND": 1, "Adjoint(TemporaryAND)": 1, "SemiAdder": 1,
            "QROMLoad": 1, "Adjoint(QROMLoad)": 1,
        }

        def rotations(theta):
            qp.RZLayer(theta, wires=[0, 1, 2, 3], work_wires=[4])
            return qp.state()

        circuit = qp.qnode(qp.device("lightning.qubit", wires=13))(rotations)
        compiled = qp.qjit(qp.decompose(circuit, gate_set=gate_set), capture=True)

    The rotations use one :class:`~.SemiAdder`, one :class:`~.QROMLoad` and its adjoint, and one
    :class:`~.TemporaryAND`:

    >>> dict(sorted(qp.analyze(compiled)(2.4).resources.quantum_operations.items()))
    {'1C(MultiX)': 4, 'Adjoint(QROMLoad)': 1, 'Adjoint(TemporaryAND)': 1, 'CNOT': 10,
     'QROMLoad': 1, 'SemiAdder': 1, 'TemporaryAND': 1}
    >>> drawn = qp.transforms._tape_decompose(circuit, gate_set=gate_set)
    >>> print(qp.draw(drawn, max_length=112, show_matrices=False)(2.4))
     0: ─╭MultiX(M0)─╭X────╭●───────╭●─────────────────────────────────────────────────────────────────╭●────── ···
     1: ─├MultiX(M0)─╰●─╭●─│──╭●─╭●─│──────────────────────────────────────────────────────────────────│──╭●─╭● ···
     2: ─├MultiX(M0)────╰X─├●─│──╰X─╰X─╭◑───────────────────────────────────────────────╭◑─────────────╰X─╰X─│─ ···
     3: ─╰●────────────────│──│────────│─────────────╭●─────────────────────╭●──────────│────────────────────│─ ···
     4: ───────────────────╰⊕─╰X───────├◑────────────│──────────────────────│───────────├◑───────────────────╰X ···
     5: ───────────────────────────────├QROMLoad(M1)─│───────────╭SemiAdder─│───────────├QROMLoad(M1)†───────── ···
     6: ───────────────────────────────├QROMLoad(M1)─│───────────├SemiAdder─│───────────├QROMLoad(M1)†───────── ···
     7: ───────────────────────────────├QROMLoad(M1)─│───────────├SemiAdder─│───────────├QROMLoad(M1)†───────── ···
     8: ───────────────────────────────│─────────────├MultiX(M0)─├SemiAdder─├MultiX(M0)─│────────────────────── ···
     9: ───────────────────────────────│─────────────├MultiX(M0)─├SemiAdder─├MultiX(M0)─│────────────────────── ···
    10: ───────────────────────────────│─────────────╰MultiX(M0)─├SemiAdder─╰MultiX(M0)─│────────────────────── ···
    11: ───────────────────────────────├work─────────────────────├SemiAdder─────────────├work────────────────── ···
    12: ───────────────────────────────╰work─────────────────────╰SemiAdder─────────────╰work────────────────── ···
    <BLANKLINE>
     0: ··· ──●╮────╭X─╭MultiX(M0)─┤ ╭State
     1: ··· ───│─╭●─╰●─├MultiX(M0)─┤ ├State
     2: ··· ──●┤─╰X────├MultiX(M0)─┤ ├State
     3: ··· ───│───────╰●──────────┤ ├State
     4: ··· ──⊕╯───────────────────┤ ├State
     5: ··· ───────────────────────┤ ├State
     6: ··· ───────────────────────┤ ├State
     7: ··· ───────────────────────┤ ├State
     8: ··· ───────────────────────┤ ├State
     9: ··· ───────────────────────┤ ├State
    10: ··· ───────────────────────┤ ├State
    11: ··· ───────────────────────┤ ├State
    12: ··· ───────────────────────┤ ╰State

    The wire ``3`` is XORed into the wires ``0, 1, 2``, and wire ``2`` and the work wire ``4``
    end up holding the Hamming weight of the parities. The :class:`~.QROMLoad` loads the lookup
    table into the angle wires ``5, 6, 7``, controlled on the wires ``4`` and ``2`` and using the
    adder work wires ``11, 12``. The phase gradient wires ``8, 9, 10`` are flipped if wire ``3``
    is in the state :math:`|1\rangle`, so that the :class:`~.SemiAdder` subtracts instead of
    adding. Afterwards, everything is uncomputed.
    """
    angle_wires, phase_grad_wires, rule_work_wires = validate_phase_gradient_wires(
        angle_wires, phase_grad_wires, work_wires
    )
    registers = (angle_wires, phase_grad_wires, rule_work_wires[: len(angle_wires) - 1])
    spare_work_wires = rule_work_wires[len(angle_wires) - 1 :]
    rz_rule = make_rz_to_phase_gradient_decomp(*registers)

    def _resource_fn(wires, **_):
        """Resources of the rule."""
        if len(wires) == 1:
            return rz_rule.compute_resources(Float, Wire[1]).gate_counts
        block = _equal_angle_block_rep(len(wires), len(angle_wires), len(registers[2]))
        if len(wires) % 2:
            return {block: 1, qp.GlobalPhase: 1}
        return {block: 1}

    def _work_wires_fn(wires, work_wires, **_):
        """Work wires that the rule needs on top of the spare ones and those of the RZLayer."""
        needed = _num_carry_wires(len(wires))
        return {"zeroed": max(needed - len(spare_work_wires) - len(work_wires), 0)}

    @qp.register_resources(_resource_fn, work_wires=_work_wires_fn, name="phase_gradient")
    def _rzlayer_phase_gradient_decomp(angle, wires, work_wires):
        """Phase gradient decomposition of an :class:`~.RZLayer`."""
        if len(wires) == 1:
            rz_rule(angle, wires[0])
            return
        work_wires = [*work_wires, *spare_work_wires]
        needed = _num_carry_wires(len(wires))
        with qp.allocate(max(needed - len(work_wires), 0), restored=True) as extra_work_wires:
            _equal_angle_block(angle, wires, [*work_wires, *extra_work_wires], registers)
        if len(wires) % 2:
            qp.GlobalPhase(len(wires) * angle / 2)

    return _rzlayer_phase_gradient_decomp
