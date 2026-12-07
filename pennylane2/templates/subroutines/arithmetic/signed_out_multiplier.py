# Copyright 2018-2026 Xanadu Quantum Technologies Inc.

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
Contains the SignedOutMultiplier template.
"""

from pennylane2.core.operator import Operator2
from pennylane2.typing import Wire
from pennylane2.wires import (
    Wires,
    WiresLike,
    validate_no_wire_overlaps,
)


class SignedOutMultiplier(Operator2):
    r"""
    Implements signed out-place multiplication

    This operator performs the modular multiplication of integers x and y modulo the two to the size of the output register
    in the computational basis:

    .. math::
        |x,y,z\rangle \mapsto |x,y,(z + xy) \mod 2^{|z|}\rangle

    Args:
        x_wires (Sequence[int]): wires that store the signed integer :math:`x`
        y_wires (Sequence[int]): wires that store the signed integer :math:`y`
        output_wires (Sequence[int]): wires that store the multiplication result. If the
            register is in a non-zero state :math:`z`, the product :math:`xy` will be added to this value
        work_wires (Sequence[int]): auxiliary wires to use for the multiplication. The needed
            number of work wires depends on the decomposition, the register sizes and
            ``output_wires_zeroed``. If the output wires are zeroed, we only need 2 work wires.
            Otherwise, we need ``2*len(output_wires) + 1`` work wires. The work wires
            must start in :math:`|0\rangle`. With zeroed output, they return to
            :math:`|0\rangle`; otherwise, ``work_wires[2:len(output_wires)+2]``
            retains the product modulo :math:`2^{|z|}`.
        output_wires_zeroed (bool): Whether the ``output_wires`` are guaranteed to be in state
            :math:`|0\rangle` initially. Setting this argument to ``True`` reduces the cost of
            the operation.

    **Example**

    This example performs the multiplication of two integers :math:`x=-3` and :math:`y=3`.
    We'll let :math:`z=0`.

    .. code-block:: python

        x = -3
        y = 3

        x_wires = [0, 1, 2]
        y_wires = [3, 4, 5]
        output_wires = [6, 7, 8, 9, 10, 11]
        work_wires = [12, 13, 14, 15]

        dev = qp.device("default.qubit")

        @qp.qnode(dev, shots=1)
        def circuit():
            x_bin = qp.math.int_to_binary(x, len(x_wires))
            y_bin = qp.math.int_to_binary(y, len(y_wires))
            qp.BasisState(x_bin, wires=x_wires)
            qp.BasisState(y_bin, wires=y_wires)
            qp.SignedOutMultiplier(
                x_wires,
                y_wires,
                output_wires,
                work_wires,
                output_wires_zeroed=True,
            )
            return qp.sample(wires=output_wires)

    >>> print(circuit())
    [[1 1 0 1 1 1]]

    The result :math:`[[1 1 0 1 1 1]]`, is the binary representation of
    :math:`-3 \cdot 3 \; = -9` in 2s complement form. We can tell it is negative since the first bit is 1.
    Then we can find the magnitude by flipping the bits and adding 1. This gives us :math:`[[0 0 1 0 0 1]]`.
    The sum of these bits is :math:`2^3 + 2^0 = 9` for :math:`k=6`.

    .. details::
        :title: Available decompositions

        .. decomposition-table:: qp.SignedOutMultiplier
            :stacked:
            :symbols: :math:`n` ``x_wires``, :math:`m` ``y_wires``, :math:`k` ``output_wires`` and
                :math:`w` ``work_wires``
            :example: :math:`n=m=1`, :math:`k=2`

            .. decomposition-rule:: borrowed
                :image: /_static/decomposition_thumbnails/signed_out_multiplier_not_zeroed.svg
                :requires: ``output_wires_zeroed=False`` and :math:`w \geq 2k + 1` work wires

                :class:`~.SignedOutMultiplier` with ``output_wires_zeroed=True`` | :math:`1` | 1
                :class:`~.SemiAdder` | :math:`1` | 1

            .. decomposition-rule:: zeroed
                :image: /_static/decomposition_thumbnails/signed_out_multiplier_zeroed.svg
                :requires: ``output_wires_zeroed=True`` and :math:`w \geq 2` work wires

                :class:`~.CNOT` | :math:`2(n + m) + k + 6` | 12
                :class:`~.Incrementer` with 1 control | :math:`5` | 5
                :class:`~.OutMultiplier` | :math:`1` | 1

    .. details::
        :title: Theoretical background
        :href: theory

        The inputs and output are given in `2s complement <https://en.wikipedia.org/wiki/Two%27s_complement>`__.
        Specifically, the values :math:`x`, :math:`y` and :math:`z` are encoded in big-endian 2s complement.
        Wire :math:`0` stores the sign bit and wire :math:`i` stores the bit with weight :math:`2^{n-1-i}`
        for a register of length :math:`n`. For example, the value :math:`x` encoded by a bitstring
        :math:`x_0 x_1\dots x_{n-1}` is given by the following.

        .. math::
            \begin{align}
                x &= - 2^{n-1} x_0 + \sum_{j=1}^{n-1} x_j 2^{n-1-j}, \\
                y &= - 2^{m-1} y_0 + \sum_{j=1}^{m-1} y_j 2^{m-1-j}, \\
                z &= - 2^{k-1} z_0 + \sum_{j=1}^{k-1} z_j 2^{k-1-j}.
            \end{align}

        For a negative input, flipping every bit and adding one modulo the input
        register size gives its unsigned magnitude. For example,
        :math:`-6=(1010)_2` in four-bit two's complement, and
        :math:`\overline{(1010)_2}+1=(0101)_2+1=(0110)_2=6`.

        The zeroed-output decomposition first caches the two input signs in clean
        work wires and converts the inputs to unsigned magnitudes. It multiplies
        these magnitudes into all :math:`k` output bits:

        .. math::
            p = |x|\,|y| \bmod 2^k.

        The XOR of the cached signs, :math:`s=x_0\oplus y_0`, temporarily replaces
        the second cached sign. If :math:`s=1`, the decomposition takes the two's
        complement of the entire output register. The resulting output is

        .. math::
            (-1)^s p \bmod 2^k = xy \bmod 2^k.

        This also holds when the product is zero or exceeds the signed output
        range. The top output bit is part of the modular product; it is not set
        independently from the input signs. The decomposition then restores the
        second cached sign, both input registers, and the two clean sign work wires.

        **Non-zero initial state of output wires**

        If we have a non-zero initial state :math:`z_i` in the output register, we will end up with :math:`xy + z_i` in the
        output register once the template has executed. This requires more work wires and a more costly decomposition.

        Basically, we use auxiliary registers to first 1) compute the multiplication of the operands into a zeroed register,
        2) use an Adder to add :math:`z_i` to this result.


        .. code-block::

            |x⟩ ───────────[n]─────────■────────────────────────────────────────────────────────
                                       │
            |y⟩ ───────────[m]─────────■────────────────────────────────────────────────────────
                                   ┌───┴───┐
            |0⟩ ───────────[k]─────┤Signed ├─────|x·y⟩ ───────■─────────────────────────────────
                                   │ Mult  │                  │
                                   └───────┘                  │
            |z_s⟩ ─────────[1]────────────────────────────────┼─────────────────────────────────
                                                              │
                                                            ┌─┴─┐
            |z_i⟩ ─────────[k]──────────────────────────────┤ + ├──────|x·y + z_i⟩──────────────
                                                            └───┘

    """

    wire_argnames = ("x_wires", "y_wires", "output_wires", "work_wires")
    compilable_argnames = ("output_wires_zeroed",)

    arg_specs = {
        "x_wires": Wire[-1],
        "y_wires": Wire[-1],
        "output_wires": Wire[-1],
        "work_wires": Wire[-1],
    }

    def __init__(
        self,
        x_wires: WiresLike,
        y_wires: WiresLike,
        output_wires: WiresLike,
        work_wires: WiresLike,
        output_wires_zeroed: bool = False,
    ):

        x_wires = Wires(x_wires)
        y_wires = Wires(y_wires)
        output_wires = Wires(output_wires)
        work_wires = Wires(work_wires)

        wire_args = {
            "x_wires": x_wires,
            "y_wires": y_wires,
            "output_wires": output_wires,
            "work_wires": work_wires,
        }
        validate_no_wire_overlaps(wire_args)

        super().__init__(
            x_wires,
            y_wires,
            output_wires,
            work_wires,
            output_wires_zeroed=output_wires_zeroed,
        )

    @property
    def wires(self):
        """All wires involved in the operation."""
        return self.x_wires + self.y_wires + self.output_wires + self.work_wires
