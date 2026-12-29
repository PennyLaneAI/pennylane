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

from pennylane2.core.operator import Operator2
from pennylane2.typing import Wire
from pennylane2.wires import Wires, WiresLike, validate_no_wire_overlaps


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

        dev = qp.device("lightning.qubit", wires=14)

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

    The result :math:`[[0 0 0 1 1 1]]` is the binary representation of :math:`3 + 4 = 7`.

    Note that the result is computed modulo :math:`2^{\text{len(y_wires)}}` which makes the computed value dependent on the size of the ``y_wires`` register. This behavior is demonstrated in the following example.

    .. code-block:: python

        x = 3
        y = 1

        wires = qp.registers({"x":3, "y":2, "work":1})

        dev = qp.device("lightning.qubit", wires=6)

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

            .. decomposition-rule:: controlled_carry_ladder
                :image: /_static/decomposition_thumbnails/semi_adder_controlled_carry_ladder.svg
                :lightbox:
                :region: controlled
                :requires: :math:`n-1` zeroed work wires
                :where: :math:`c \geq 1` control wires, :math:`n_0` zero-valued controls,
                    :math:`\ell=\min(m,n-1)`, and :math:`[m \geq n]` is 1 if :math:`m \geq n`
                    and 0 otherwise. :math:`N=6(\ell-1)+2[m \geq n]`.
                    The circuit shows :math:`c=1` and :math:`n_0=0`.

                :class:`~.TemporaryAND` | :math:`n-1` | 2
                :class:`Adjoint(TemporaryAND) <.TemporaryAND>` | :math:`n-1` | 2
                :class:`~.CNOT` | :math:`N` | 8
                :class:`~.CNOT` with :math:`c` additional controls | :math:`n` | 3
                :class:`~.PauliX` (control-value flips) | :math:`2n_0` | 0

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
                :requires: :math:`n + 1` zeroed work wires

                :class:`~.PPR_8` | :math:`4n - 4` | 0
                :func:`PauliMeasure <.pauli_measure>` | :math:`\leq 10n - 6` | :math:`\leq 4`
                :class:`~.X` | :math:`\leq 4n - 2` | :math:`\leq 2`
                :class:`~.Z` | :math:`\leq 9n - 6` | :math:`\leq 3`
                :class:`~.GlobalPhase` | :math:`\leq 3n - 2` | :math:`\leq 1`

            .. decomposition-rule:: flip_zero_ctrl_values(controlled_semi_adder_ppm)
                :image: /_static/decomposition_thumbnails/semi_adder_controlled_ppm.svg
                :lightbox:
                :region: controlled
                :requires: :math:`n + c + 1` zeroed work wires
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
