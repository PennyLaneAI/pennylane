# Copyright 2025 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Contains the SemiAdder template for performing the semi-out-place addition."""

from math import pi

from pennylane import capture, compiler
from pennylane.allocation import allocate
from pennylane.core.operator import Operator2
from pennylane.decomposition import add_decomps, register_condition, register_resources
from pennylane.decomposition.resources import resolve_work_wire_type
from pennylane.ops import (
    CNOT,
    PPR_8,
    GlobalPhase,
    X,
    Z,
    adjoint,
    change_op_basis,
    cond,
    ctrl,
    pauli_measure,
)
from pennylane.ops.mid_measure.pauli_measure import PauliMeasure
from pennylane.ops.op_math.change_op_basis2 import _change_op_basis_abstract
from pennylane.ops.op_math.controlled2 import flip_zero_control as flip_zero_control2
from pennylane.typing import Bool, Float, Wire
from pennylane.wires import Wires, WiresLike, validate_no_wire_overlaps

from ..multix import MultiX
from .temporary_and import TemporaryAND, _temporary_and_to_ppr


def _left_block(wires: list):
    """Left full adder unit. Wires are input carry, input bit, target bit and output carry."""
    ck, ik, tk, aux = wires
    CNOT([ck, ik])
    CNOT([ck, tk])
    TemporaryAND([ik, tk, aux])
    CNOT([ck, aux])


_left_block_zeroed = TemporaryAND
"""Left half adder unit. Wires are input carry, target bit and output carry."""


def _right_block(wires: list):
    """Right full adder unit. Wires are input carry, input bit, target bit and output carry."""
    ck, ik, tk, aux = wires
    CNOT([ck, aux])
    adjoint(TemporaryAND([ik, tk, aux]))
    CNOT([ck, ik])
    CNOT([ik, tk])


def _right_block_zeroed(wires: list):
    """Right half adder unit. Wires are input carry, target bit and output carry."""
    adjoint(TemporaryAND(wires))
    CNOT(wires[:2])


def _left_ladder(x_wires, y_wires, work_wires, carry_flip=None, skip_input_pos=None):
    """Implement a ladder formed from the left block in figure 2, https://arxiv.org/pdf/1709.06648.

    Args:
        x_wires(WiresLike): Wires encoding the integer :math:`x` to be added onto :math:`y`.
            Must be in non-PennyLane ordering, i.e., little endian.
        y_wires(WiresLike): Wires encoding the integer :math:`y` onto which :math:`x` is added.
            Must be in non-PennyLane ordering, i.e., little endian.
        work_wires(WiresLike): Work wires for the addition.
        carry_flip(Callable[[Wire], None], optional): if given, called with ``work_wires[0]``
            right after it is computed, to simulate a ``1`` input carry (see
            ``_adder_flipped_first_work_wire`` and ``_c_subtract_then_add_one``).
    """
    num_y_wires = len(y_wires)

    TemporaryAND([x_wires[0], y_wires[0], work_wires[0]])
    if carry_flip is not None:
        carry_flip(work_wires[0])

    x_pos = 1
    for i in range(1, num_y_wires - 1):
        if i in skip_input_pos:
            # For a skipped input position, we don't have an input bit in x, so we just
            # need to propagate the carry over y
            _left_block_zeroed([work_wires[i - 1], y_wires[i], work_wires[i]])
        else:
            # Add the bit of x as well as the previous carry to the bit of y, and compute
            # the next carry
            _left_block([work_wires[i - 1], x_wires[x_pos], y_wires[i], work_wires[i]])
            x_pos += 1

    return x_pos


def _right_ladder(x_wires, y_wires, work_wires, carry_flip=None, skip_input_pos=None):
    """Implement a ladder formed from the right block in figure 2, https://arxiv.org/pdf/1709.06648.

    Args:
        x_wires(WiresLike): Wires encoding the integer :math:`x` to be added onto :math:`y`.
            Must be in non-PennyLane ordering, i.e., little endian.
        y_wires(WiresLike): Wires encoding the integer :math:`y` onto which :math:`x` is added.
            Must be in non-PennyLane ordering, i.e., little endian.
        work_wires(WiresLike): Work wires for the addition.
        carry_flip(Callable[[Wire], None], optional): if given, called with ``work_wires[0]``
            right before it is uncomputed, undoing the flip applied by ``_left_ladder``'s own
            ``carry_flip`` (see ``_adder_flipped_first_work_wire`` and ``_c_subtract_then_add_one``).
        skip_input_pos (set[int]): Set of input qubit positions at which no qubit from ``x_wires``
            is used. Instead, a fixed zeroed input is assumed, and all subsequent input qubits
            from ``x_wires`` are shifted to the next (not skipped) position.
    """
    num_y_wires = len(y_wires)
    # This is x_pos as computed by _left_ladder, minus one.
    x_pos = sum(i not in skip_input_pos for i in range(1, num_y_wires - 1))

    for i in range(num_y_wires - 2, 0, -1):
        if i in skip_input_pos:
            # For these bits, we don't have any bits in x, we only need to uncompute the
            # carry propagation
            _right_block_zeroed([work_wires[i - 1], y_wires[i], work_wires[i]])
        else:
            # Uncompute the carry and the addition of the bit of x and the next
            # less-significant carry into the bit of y.
            _right_block([work_wires[i - 1], x_wires[x_pos], y_wires[i], work_wires[i]])
            x_pos -= 1

    if carry_flip is not None:
        carry_flip(work_wires[0])
    adjoint(TemporaryAND([x_wires[0], y_wires[0], work_wires[0]]))
    CNOT([x_wires[0], y_wires[0]])


def _ctrl_right_block_zeroed(wires, **ctrl_kwargs):
    ck, tk, aux = wires
    adjoint(TemporaryAND([ck, tk, aux]))
    ctrl(CNOT(wires=[ck, tk]), **ctrl_kwargs)


def _ctrl_right_block(wires, **ctrl_kwargs):
    ck, ik, tk, aux = wires
    CNOT([ck, aux])
    adjoint(TemporaryAND([ik, tk, aux]))
    ctrl(CNOT(wires=[ik, tk]), **ctrl_kwargs)
    CNOT([ck, tk])
    CNOT([ck, ik])


def _ctrl_middle_cnots(carry, x_msb, target, **ctrl_kwargs):
    """Controlled addition of the carry and, if given, of ``x_msb`` onto ``target``. Instead of
    two ctrl-CNOTs, the parity of both is computed onto ``carry`` with a CNOT, added with
    one ctrl-CNOT, and uncomputed with another CNOT."""
    if x_msb is not None:
        CNOT([x_msb, carry])
    ctrl(CNOT([carry, target]), **ctrl_kwargs)
    if x_msb is not None:
        CNOT([x_msb, carry])


def _controlled_right_ladder(x_wires, y_wires, non_ctrl_work_wires, carry_flip=None, **ctrl_kwargs):
    """Implement a ladder formed from the right block in figure 4, https://arxiv.org/pdf/1709.06648.

    Args:
        x_wires(WiresLike): Wires encoding the integer :math:`x` to be added onto :math:`y`.
            Must be in non-PennyLane ordering, i.e., little endian.
        y_wires(WiresLike): Wires encoding the integer :math:`y` onto which :math:`x` is added.
            Must be in non-PennyLane ordering, i.e., little endian.
        work_wires(WiresLike): Work wires for the addition.
        carry_flip(Callable[[Wire], None], optional): see ``_right_ladder``.
    """
    # We need to use a different name for this variable in the function signature because
    # work_wires is a key in ctrl_kwargs. This allows us to keep passing ctrl_kwargs around as
    # a convenient variable. Here we rename the variable passed to the function to work_wires,
    # in order to be more consistent with `_left_ladder` and `_right_ladder`.
    work_wires = non_ctrl_work_wires
    num_x_wires = len(x_wires)
    num_y_wires = len(y_wires)
    crossover = min(num_y_wires - 1, num_x_wires)

    for i in range(len(y_wires) - 2, crossover - 1, -1):
        _ctrl_right_block_zeroed([work_wires[i - 1], y_wires[i], work_wires[i]], **ctrl_kwargs)
    for i in range(crossover - 1, 0, -1):
        _ctrl_right_block([work_wires[i - 1], x_wires[i], y_wires[i], work_wires[i]], **ctrl_kwargs)

    if carry_flip is not None:
        carry_flip(work_wires[0])
    adjoint(TemporaryAND([x_wires[0], y_wires[0], work_wires[0]]))
    ctrl(CNOT([x_wires[0], y_wires[0]]), **ctrl_kwargs)


class SemiAdder(Operator2):
    r"""This operator performs the plain addition of two integers :math:`x` and :math:`y` in the computational basis:

    .. math::

        \text{SemiAdder} |x \rangle | y \rangle = |x \rangle | (x + y) \bmod 2^n \rangle,

    where ``n = len(y_wires)``. Both registers are ordered from the most significant
    bit to the least significant bit, and ``x_wires`` is left unchanged.
    This operation is also referred to as semi-out-place addition or quantum-quantum in-place addition in the literature.

    The implementation is based on `arXiv:1709.06648 <https://arxiv.org/abs/1709.06648>`_.

    Args:
        x_wires (Sequence[int]): The wires that store the integer :math:`x`. The number of wires must be sufficient to
            represent :math:`x` in binary.
        y_wires (Sequence[int]): The wires that store the integer :math:`y`. The number of wires must be sufficient to
            represent :math:`y` in binary. These wires are also used
            to encode the integer :math:`x+y` which is computed modulo :math:`2^{\text{len(y_wires)}}` in the computational basis.
        work_wires (Optional(Sequence[int])): Auxiliary wires initialized and returned to
            :math:`|0\rangle`. The standard decomposition uses ``len(y_wires) - 1``;
            the Pauli product measurement (PPM) decomposition uses ``len(y_wires) + 1``,
            plus one per control.

    **Example**

    This example computes the sum of two integers :math:`x=3` and :math:`y=4`.

    .. code-block:: python

        x = 3
        y = 4

        wires = qp.registers({"x":3, "y":6, "work":5})

        dev = qp.device("default.qubit")

        @qp.set_shots(1)
        @qp.qnode(dev)
        def circuit():
            x_bin = qp.math.int_to_binary(x, len(wires["x"]))
            y_bin = qp.math.int_to_binary(y, len(wires["y"]))
            qp.BasisEmbedding(x_bin, wires=wires["x"])
            qp.BasisEmbedding(y_bin, wires=wires["y"])
            qp.SemiAdder(wires["x"], wires["y"], wires["work"])
            return qp.sample(wires=wires["y"])

    .. code-block:: pycon

        >>> print(circuit())
        [[0 0 0 1 1 1]]

    The result :math:`[[0 0 0 1 1 1]]`, is the binary representation of :math:`3 + 4 = 7`.

    Note that the result is computed modulo :math:`2^{\text{len(y_wires)}}` which makes the computed value dependent on the size of the ``y_wires`` register. This behavior is demonstrated in the following example.

    .. code-block:: python

        x = 3
        y = 1

        wires = qp.registers({"x":3, "y":2, "work":1})

        dev = qp.device("default.qubit")

        @qp.set_shots(1)
        @qp.qnode(dev)
        def circuit():
            x_bin = qp.math.int_to_binary(x, len(wires["x"]))
            y_bin = qp.math.int_to_binary(y, len(wires["y"]))
            qp.BasisEmbedding(x_bin, wires=wires["x"])
            qp.BasisEmbedding(y_bin, wires=wires["y"])
            qp.SemiAdder(wires["x"], wires["y"], wires["work"])
            return qp.sample(wires=wires["y"])

    >>> print(circuit())
    [[0 0]]

    The result :math:`[0\ 0]` is the binary representation of :math:`3 + 1 = 4` where :math:`4 \mod 2^2 = 0`.

    The PPM decompositions require capture or an active compiler and ``len(y_wires) + 1``
    zeroed work wires, plus one per control.

    .. details::
        :title: Available decompositions

        .. decomposition-table:: qp.SemiAdder
            :stacked:
            :symbols: :math:`m` ``x_wires`` and :math:`n \geq 2` ``y_wires``
            :example: :math:`m=n=3`

            .. decomposition-rule:: carry_ladder
                :image: /_static/decomposition_thumbnails/semi_adder_elbow_ladder.svg
                :where: :math:`\ell = \min(m, n - 1)`, and :math:`[m \geq n]` equal to 1 if
                    :math:`m \geq n` and 0 otherwise

                :class:`~.TemporaryAND` | :math:`n - 1` | 2
                :class:`Adjoint(TemporaryAND) <.TemporaryAND>` | :math:`n - 1` | 2
                :class:`~.CNOT` | :math:`n + 5\ell - 5 + [m \geq n]` | 9

        The PPM circuits below use one-bit registers. The uncontrolled example reduces to
        addition modulo two and needs no :class:`~.PPR_8` rotations.
        Read the controlled circuit panels from top to bottom; wires absent from a panel
        are unchanged. Both measurement-dependent branches are shown, with dashed boxes
        around conditional measurements. Measurement and correction counts are upper
        bounds for a single execution; counts for
        :class:`~.PPR_8` and :func:`~.pauli_measure` are summed over Pauli words.

        .. decomposition-table:: qp.SemiAdder
            :stacked:
            :symbols: :math:`m` ``x_wires`` and :math:`n \geq 1` ``y_wires``
            :example: :math:`m=n=1`

            .. decomposition-rule:: semi_adder_ppm
                :image: /_static/decomposition_thumbnails/semi_adder_ppm.svg
                :lightbox:
                :requires: capture or an active compiler, and :math:`n + 1` zeroed work wires

                :class:`~.PPR_8` | :math:`4n - 4` | 0
                :func:`PauliMeasure <.pauli_measure>` | :math:`\leq 10n - 6` | :math:`\leq 4`
                :class:`~.X` | :math:`\leq 4n - 2` | :math:`\leq 2`
                :class:`~.Z` | :math:`\leq 9n - 6` | :math:`\leq 3`
                :class:`~.GlobalPhase` | :math:`\leq 3n - 2` | :math:`\leq 1`

            .. decomposition-rule:: flip_zero_ctrl_values(controlled_semi_adder_ppm)
                :image: /_static/decomposition_thumbnails/semi_adder_controlled_ppm.svg
                :lightbox:
                :region: controlled
                :requires: capture or an active compiler, and :math:`n + c + 1` zeroed work wires
                :where: :math:`c \geq 1` is the number of control wires; the circuit shows
                    :math:`c = 1`. Each control value :math:`0` adds two :class:`~.X` gates
                    beyond the counts shown.

                :class:`~.PPR_8` | :math:`8n + 4c - 8` | 4
                :func:`PauliMeasure <.pauli_measure>` | :math:`\leq 14n + 4c - 10` | :math:`\leq 8`
                :class:`~.X` | :math:`\leq 5n + c - 3` | :math:`\leq 3`
                :class:`~.Z` | :math:`\leq 13n + 3c - 10` | :math:`\leq 6`
                :class:`~.GlobalPhase` | :math:`\leq 4n + c - 3` | :math:`\leq 2`

        .. decomposition-table:: qp.SemiAdder
            :symbols: :math:`m` ``x_wires`` and :math:`n \geq 1` ``y_wires``
            :example: :math:`m=n=3`

            .. decomposition-rule:: adjoint_semi_adder_bit_flips
                :image: /_static/decomposition_thumbnails/semi_adder_adjoint.svg
                :region: adjoint

                :class:`~.MultiX` on :math:`n` wires | :math:`2`
                :class:`~.SemiAdder` | :math:`1`
    """

    grad_method = None

    wire_argnames = ("x_wires", "y_wires", "work_wires")
    arg_specs = {"x_wires": Wire[-1], "y_wires": Wire[-1], "work_wires": Wire[-1]}

    def __init__(self, x_wires: WiresLike, y_wires: WiresLike, work_wires: WiresLike | None = None):

        x_wires = Wires(x_wires)
        y_wires = Wires(y_wires)
        work_wires = Wires(work_wires if work_wires is not None else [])

        wire_args = {"x_wires": x_wires, "y_wires": y_wires, "work_wires": work_wires}
        validate_no_wire_overlaps(wire_args)

        super().__init__(x_wires=x_wires, y_wires=y_wires, work_wires=work_wires)

    @property
    def wires(self):
        """Input, output and work wires, in register order."""
        return self.x_wires + self.y_wires + self.work_wires


def _effective_skip_input_pos(num_x_wires, num_y_wires, skip_input_pos):
    if skip_input_pos is None:
        skip_input_pos = []
    assert 0 not in skip_input_pos
    used_x = 0
    new_skip_input_pos = []
    for i in range(num_y_wires):
        if i in skip_input_pos or used_x >= num_x_wires:
            new_skip_input_pos.append(i)
        else:
            used_x += 1
    return set(new_skip_input_pos)


# pylint: disable-next=unused-argument
def _semi_adder_standard_resources(x_wires, y_wires, work_wires=None, skip_input_pos=None):
    num_x_wires = len(x_wires)
    num_y_wires = len(y_wires)
    if num_y_wires == 1:
        return {CNOT: 1}

    # Process skip_input_pos into standard format, taking
    # size of x_wires into account
    skip_input_pos = _effective_skip_input_pos(num_x_wires, num_y_wires, skip_input_pos)
    num_elbows = num_y_wires - 1
    # Determine whether the second CNOT in the middle of the decomposition is present
    second_middle_cnot = int((num_y_wires - 1) not in skip_input_pos)
    # The number of zeroed blocks is given by skip_input_pos, except for the value
    # `num_y_wires-1`, which does not modify a block but the second middle CNOT
    num_zeroed_blocks = max(len(skip_input_pos) - (1 - second_middle_cnot), 0)
    # There are num_y_wires-2 blocks in total, not counting the initial half adder
    # and the middle CNOTs
    num_nonzeroed_blocks = max((num_y_wires - 2) - num_zeroed_blocks, 0)
    # each _left_block uses 3 CNOTs, each _left_block_zeroed none
    # each _right_block uses 3 CNOTs, each _right_block_zeroed just 1 CNOT
    # the remaining construction uses 2 + int(num_y_wires-1 not in skip_input_pos) CNOTs
    return {
        TemporaryAND: num_elbows,
        adjoint(TemporaryAND(Wire[3])): num_elbows,
        CNOT: num_zeroed_blocks + 6 * num_nonzeroed_blocks + 2 + second_middle_cnot,
    }


# pylint: disable-next=unused-argument
def _semi_adder_standard_work_wires(x_wires, y_wires, work_wires):
    """The work wires that the ladders need, minus the ones that were already provided.

    Symbolic rules like ``C(SemiAdder)`` reuse this spec but are called with the symbolic
    operator's arguments, so ``base`` is set instead of ``y_wires``. The requirement is the one
    of the wrapped ``SemiAdder``, whose own ``work_wires`` are the relevant ones.
    """
    num_work_wires_needed = len(y_wires) - 1
    num_work_wires_provided = len(work_wires)
    return {"zeroed": max(num_work_wires_needed - num_work_wires_provided, 0)}


@register_resources(
    _semi_adder_standard_resources, work_wires=_semi_adder_standard_work_wires, name="carry_ladder"
)
def _semi_adder_standard(x_wires, y_wires, work_wires=None, carry_flip=None, skip_input_pos=None):
    num_y_wires = len(y_wires)
    num_x_wires = len(x_wires)

    if num_y_wires == 1:
        CNOT([x_wires[-1], y_wires[0]])
        return

    skip_input_pos = _effective_skip_input_pos(num_x_wires, num_y_wires, skip_input_pos)
    work_wires = [] if work_wires is None else list(work_wires)
    # The right ladder restores the work wires to zero, so they can be borrowed and returned.
    # ``allocate(0)`` records nothing when every work wire was already provided.
    with allocate(max(num_y_wires - 1 - len(work_wires), 0), restored=True) as extra_work_wires:
        work_wires += list(extra_work_wires)

        # Turn wires from big endian to little endian
        # Truncate x_wires, as values larger than 2**num_y_wires-1 can anyways not be stored. If
        # there are skipped input positions in skip_input_pos, we could truncate even further,
        # which happens anyways in the ladder functions.
        x_wires = x_wires[::-1][:num_y_wires]
        y_wires = y_wires[::-1]
        work_wires = work_wires[: num_y_wires - 1][::-1]

        x_pos = _left_ladder(
            x_wires, y_wires, work_wires, carry_flip=carry_flip, skip_input_pos=skip_input_pos
        )

        CNOT([work_wires[-1], y_wires[-1]])

        if num_y_wires - 1 not in skip_input_pos:
            CNOT([x_wires[x_pos], y_wires[-1]])

        _right_ladder(
            x_wires,
            y_wires,
            work_wires,
            carry_flip=carry_flip,
            skip_input_pos=skip_input_pos,
        )


#######################################################################################
# Measurement-based (Pauli-product) decomposition
#######################################################################################


def _ppm_z_controlled_pauli(control_wires, target_wires, aux, target_basis="Z", zeroed=True):
    """Apply a Z-parity-controlled Pauli, toggling the auxiliary between zero and plus.

    The control is the product of Z on ``control_wires``; the target is the product of
    ``target_basis`` on ``target_wires``. Overlapping control and target wires are
    supported when ``target_basis="Z"``.
    """

    def flip_control():
        for wire in control_wires:
            Z(wire)

    def flip_target():
        for wire in target_wires:
            (X if target_basis == "X" else Z)(wire)

    first_basis, second_basis = ("X", "Z") if zeroed else ("Z", "X")
    m1 = pauli_measure("Z" * len(control_wires) + first_basis, [*control_wires, aux])
    m2 = pauli_measure(second_basis + target_basis * len(target_wires), [aux, *target_wires])
    m3 = pauli_measure(first_basis, [aux])
    cond(m3 == 1, Z if zeroed else X)(aux)
    cond(m2 == 1, flip_control)()
    cond(m1 != m3, flip_target)()
    cond((m2 == 1) & (m1 != m3), GlobalPhase)(pi)


def _ppm_left_block(wires):
    """Wires are input carry, input bit, target bit, output carry, shared auxiliary qubit."""
    ck, ik, tk, out, aux = wires

    PPR_8(1, "Y", wires=[out])
    PPR_8(-1, "ZZY", wires=[ck, tk, out])
    PPR_8(-1, "ZZY", wires=[ck, ik, out])
    PPR_8(1, "ZZY", wires=[ik, tk, out])

    # Lambda(Z_ck | X_tk X_out), auxiliary qubit |0> -> |+>
    m1 = pauli_measure("ZX", wires=[ck, aux])
    m2 = pauli_measure("ZXX", wires=[aux, tk, out])
    m3 = pauli_measure("X", wires=[aux])
    cond(m3 == 1, Z)(aux)
    cond(m2 == 1, Z)(ck)
    cond(m1 != m3, X)(out)
    cond((m2 == 1) & (m1 != m3), GlobalPhase)(pi)

    # Lambda(Z_ik | X_tk), auxiliary qubit |+> -> |0>
    m4 = pauli_measure("ZZ", wires=[ik, aux])
    m5 = pauli_measure("XX", wires=[aux, tk])
    m6 = pauli_measure("Z", wires=[aux])
    cond(m6 == 1, X)(aux)
    cond(m5 == 1, Z)(ik)
    # X_tk of the first gadget commutes with all three measurements of the second one, so
    # it is deferred and grouped with the X_tk correction of the second gadget.
    cond((m1 != m3) != (m4 != m6), X)(tk)
    cond((m5 == 1) & (m4 != m6), GlobalPhase)(pi)


def _ppm_last_block(wires):
    """Update the last sum bit with a single parity-controlled X, then reset the auxiliary."""
    ck, ik, tk, aux = wires

    # Lambda(Z_ck Z_ik | X_tk), auxiliary qubit |0> -> |+>
    _ppm_z_controlled_pauli([ck, ik], [tk], aux, target_basis="X")

    # Only one gadget ran, so the auxiliary qubit is left in |+>: reset it to |0>.
    outcome = pauli_measure("Z", wires=[aux])
    cond(outcome == 1, X)(aux)


def _ppm_right_block(wires):
    """Wires are input carry, input bit, target bit, output carry."""
    ck, ik, tk, out = wires

    def correct():
        Z(out)  # |-> -> |+>
        Z(ck)

        # Lambda(Z_ck Z_ik | Z_ik Z_tk), with the freed carry as the |+> auxiliary qubit
        _ppm_z_controlled_pauli([ck, ik], [ik, tk], out, zeroed=False)

    def clean():
        outcome = pauli_measure("Z", wires=[out])
        cond(outcome == 1, X)(out)

    readout = pauli_measure("X", wires=[out])
    cond(readout == 1, correct, clean)()


def _ppm_ladder(x_wires, y_wires, work_wires):
    """The left/last/right block sequence of the PPM decomposition of ``SemiAdder``."""
    num_y_wires = len(y_wires)

    aux = work_wires[num_y_wires - 1]
    # TODO: Specialize the first carry and missing-input blocks in both PPM ladders
    # to remove the dedicated zero wire.
    zero = work_wires[num_y_wires]

    # Turn wires from big endian to little endian.
    # Truncate x_wires, as values larger than 2**num_y_wires-1 can anyways not be stored.
    x_wires = list(x_wires[::-1][:num_y_wires])
    x_wires += [zero] * (num_y_wires - len(x_wires))
    y_wires = list(y_wires[::-1])
    carries = [zero] + list(work_wires[: num_y_wires - 1])

    for i in range(num_y_wires - 1):
        _ppm_left_block([carries[i], x_wires[i], y_wires[i], carries[i + 1], aux])

    _ppm_last_block([carries[-1], x_wires[-1], y_wires[-1], aux])

    for i in reversed(range(num_y_wires - 1)):
        _ppm_right_block([carries[i], x_wires[i], y_wires[i], carries[i + 1]])


def _semi_adder_ppm_work_wires(y_wires=None, work_wires=(), **_):
    """The carries, the shared auxiliary qubit and one wire held at |0>."""
    return {"zeroed": max(len(y_wires) + 1 - len(work_wires), 0)}


def _semi_adder_ppm_condition(*_, **__):
    """Measurements inside conditional branches require capture or an active compiler."""
    return capture.enabled() or compiler.active()


def _semi_adder_ppm_resources(y_wires=None, **_):
    """Upper bounds with every right block taking its correction branch."""
    num_blocks = len(y_wires) - 1
    return {
        PPR_8(1, "Y", Wire[1]): num_blocks,
        PPR_8(-1, "ZZY", Wire[3]): 2 * num_blocks,
        PPR_8(1, "ZZY", Wire[3]): num_blocks,
        # left blocks + last block + right block readouts
        PauliMeasure("X", wires=Wire[1]): 2 * num_blocks + 1,
        # left blocks + auxiliary reset of the last block + right block corrections
        PauliMeasure("Z", wires=Wire[1]): 2 * num_blocks + 1,
        PauliMeasure("ZX", wires=Wire[2]): num_blocks + 1,
        PauliMeasure("ZZ", wires=Wire[2]): num_blocks,
        PauliMeasure("XX", wires=Wire[2]): num_blocks,
        PauliMeasure("ZXX", wires=Wire[3]): num_blocks,
        PauliMeasure("ZZX", wires=Wire[3]): 1,
        PauliMeasure("ZZZ", wires=Wire[3]): num_blocks,
        PauliMeasure("XZZ", wires=Wire[3]): num_blocks,
        X: 4 * num_blocks + 2,
        Z: 9 * num_blocks + 3,
        GlobalPhase(Float): 3 * num_blocks + 1,
    }


@register_condition(_semi_adder_ppm_condition)
@register_resources(_semi_adder_ppm_resources, work_wires=_semi_adder_ppm_work_wires, exact=False)
def _semi_adder_ppm(x_wires, y_wires, work_wires=None):
    """Gidney's Fig. 2 in PPRs and PPMs, using ``len(y_wires) + 1`` zeroed work wires.

    For three output bits, with bit 0 least significant, the block order is::

        left(0) --> left(1) --> last(2) --> right(1) --> right(0)

    Each left block writes a sum bit and the next carry; each right block erases
    that carry. Left/last blocks share one auxiliary, while right blocks reuse
    their outgoing carry. The work wires also include one wire held at zero.
    """
    work_wires = [] if work_wires is None else list(work_wires)
    num_missing = max(len(y_wires) + 1 - len(work_wires), 0)
    with allocate(num_missing, restored=True) as new_wires:
        _ppm_ladder(x_wires, y_wires, work_wires + list(new_wires))


add_decomps(SemiAdder, _semi_adder_standard, _semi_adder_ppm)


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
def _controlled_semi_adder_standard(  # pylint: disable=too-many-arguments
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
def _controlled_semi_adder_ppm(
    base, control_wires, work_wires=None, work_wire_type="borrowed", **_
):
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
    flip_zero_control2(_controlled_semi_adder_standard, name="controlled_carry_ladder"),
    flip_zero_control2(_controlled_semi_adder_ppm),
)


def _adjoint_semi_adder_resources(base):
    num_x_wires = len(base.x_wires)
    num_y_wires = len(base.y_wires)
    multix = MultiX(Bool[num_y_wires], Wire[num_y_wires])
    semi_adder = SemiAdder(Wire[num_x_wires], Wire[num_y_wires], Wire[len(base.work_wires)])
    return {_change_op_basis_abstract(multix, semi_adder, multix): 1}


@register_resources(_adjoint_semi_adder_resources, name="adjoint_semi_adder_bit_flips")
def _adjoint_semi_adder_bit_flips(base):
    """Decompose subtraction into addition conjugated by bit flips on ``y``,
    ``y - x = ~(~y + x)``."""
    y_wires = base.y_wires
    ones = [1] * len(y_wires)
    change_op_basis(
        MultiX(ones, y_wires),
        SemiAdder(base.x_wires, y_wires, work_wires=base.work_wires),
        MultiX(ones, y_wires),
    )


add_decomps("Adjoint(SemiAdder)", _adjoint_semi_adder_bit_flips)


def _self_ctrl_one_sparse_add_resources(
    num_x_wires, num_y_wires, num_work_wires, first_and_is_output_copy=False
):
    """Resources for _self_ctrl_one_sparse_add below."""
    if num_y_wires == 1:
        return {CNOT: 1}

    skip_input_pos = _effective_skip_input_pos(num_x_wires, num_y_wires, skip_input_pos=[1])
    num_elbows = num_y_wires - 1 - int(first_and_is_output_copy)
    num_blocks = num_y_wires - 2
    second_middle_cnot = int(num_y_wires - 1 not in skip_input_pos)
    num_zeroed_blocks = len(skip_input_pos) - (1 - second_middle_cnot)
    # each _left_block uses 3 CNOTs, each _left_block_zeroed none
    # each _ctrl_right_block uses 3 CNOTs, each _right_block_zeroed none
    # each _ctrl_right_block or _ctrl_right_block_zeroed uses 1 ctrl(CNOT)
    # the remaining construction uses 1 + 2 * second_middle_cnot CNOTs and 1 ctrl(CNOT)
    ccnot_rep = ctrl(
        CNOT(Wire[2]),
        Wire[1],
        work_wires=Wire[num_work_wires - (num_y_wires - 1)],
        work_wire_type="zeroed",
    )
    return {
        TemporaryAND: num_elbows,
        adjoint(TemporaryAND(Wire[3])): num_elbows,
        CNOT: 6 * (num_blocks - num_zeroed_blocks)
        + 1
        + 2 * second_middle_cnot
        + 2 * int(first_and_is_output_copy),
        ccnot_rep: num_blocks + 1,
    }


def _self_ctrl_one_sparse_add(x_wires, y_wires, work_wires, first_and_is_output_copy=False):
    """Specialized arithmetic unit: Addition controlled on the first qubit of the first addend,
    with a classically fixed bit in state |0> injected into first addend register at the position
    of the 2's bit. All other input bits are shifted in position.

    Effectively, we are adding :math:`x_0 * (x_{n-1} x_{n-2} ... x_1 0 x_0)_2` to ``y_wires``.
    """
    num_y_wires = len(y_wires)
    if num_y_wires == 1:
        CNOT([x_wires[0], y_wires[0]])
        return

    # Set up control structure for controlled ops within decomposition
    ctrl_kwargs = {
        "control": x_wires[:1],
        "control_values": [1],
        "work_wires": work_wires[num_y_wires - 1 :],  # Pass only additional work qubits
        "work_wire_type": "zeroed",
    }

    num_x_wires = len(x_wires)
    # We use static zeroed=[1] for this subroutine
    skip_input_pos = _effective_skip_input_pos(num_x_wires, num_y_wires, skip_input_pos=[1])
    work_wires = work_wires[: num_y_wires - 1]

    if first_and_is_output_copy:
        CNOT([y_wires[0], work_wires[0]])
    else:
        TemporaryAND([x_wires[0], y_wires[0], work_wires[0]])
    x_pos = 1
    for i in range(1, num_y_wires - 1):
        if i in skip_input_pos:
            _left_block_zeroed([work_wires[i - 1], y_wires[i], work_wires[i]])
        else:
            _left_block([work_wires[i - 1], x_wires[x_pos], y_wires[i], work_wires[i]])
            x_pos += 1

    x_msb = x_wires[x_pos] if num_y_wires - 1 not in skip_input_pos else None
    _ctrl_middle_cnots(work_wires[-1], x_msb, y_wires[-1], **ctrl_kwargs)

    x_pos -= 1
    for i in range(num_y_wires - 2, 0, -1):
        if i in skip_input_pos:
            _ctrl_right_block_zeroed([work_wires[i - 1], y_wires[i], work_wires[i]], **ctrl_kwargs)
        else:
            _wires = [work_wires[i - 1], x_wires[x_pos], y_wires[i], work_wires[i]]
            _ctrl_right_block(_wires, **ctrl_kwargs)
            x_pos -= 1

    if first_and_is_output_copy:
        CNOT([y_wires[0], work_wires[0]])
    else:
        adjoint(TemporaryAND([x_wires[0], y_wires[0], work_wires[0]]))
    CNOT([x_wires[0], y_wires[0]])
