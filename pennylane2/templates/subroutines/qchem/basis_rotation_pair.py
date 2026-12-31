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
"""Contains the BasisRotationPair template."""

from pennylane2 import math
from pennylane2.core.operator import Operator2
from pennylane2.typing import TensorLike, Wire
from pennylane2.wires import Wires, WiresLike, validate_no_wire_overlaps


class BasisRotationPair(Operator2):
    r"""Applies the same :class:`~.BasisRotation` to the spin-up and to the spin-down wires.

    For an :math:`N\times N` unitary matrix :math:`u`, this is

    .. math::

        \operatorname{BasisRotationPair}(u) = U(u)_{\uparrow} U(u)_{\downarrow},

    where :math:`U(u)` is the basis rotation of :class:`~.BasisRotation`, applied to the
    :math:`N` spin-up and to the :math:`N` spin-down wires, respectively. Both rotations consist of
    the same Givens rotations and phase shifts, so that decompositions can apply each Givens
    rotation as one :class:`~.GivensPair` and each phase shift as two equal rotations in an
    :class:`~.RZLayer`, whose decompositions can exploit the equal angles.

    Args:
        unitary_matrix (TensorLike): :math:`N\times N` matrix specifying the basis transformation
        wires_up (WiresLike): the :math:`N` spin-up wires
        wires_down (WiresLike): the :math:`N` spin-down wires
        work_wires (WiresLike): zeroed auxiliary wires that decompositions may use.
        check (bool): test unitarity of the provided ``unitary_matrix``

    Raises:
        ValueError: if the matrix is not square, if ``wires_up`` and ``wires_down`` differ in
            length or contain fewer than two wires each, or if the wire arguments overlap
        ValueError: if ``check=True`` and the matrix is not unitary

    **Example**

    In the simplest scenario, the operator decomposes into one :class:`~.BasisRotation` per spin:

    >>> U = np.array([[0.6, -0.8], [0.8, 0.6]])
    >>> op = qp.BasisRotationPair(U, wires_up=[0, 2], wires_down=[1, 3])
    >>> rule = qp.list_decomps(op)["to_basis_rotations"]
    >>> [(o.name, o.wires) for o in qp.tape.make_qscript(rule)(**op.arguments).operations]
    [('BasisRotation', Wires([0, 2])), ('BasisRotation', Wires([1, 3]))]

    Alternatively, the ``real`` and ``complex`` rules apply each Givens rotation to both spins as
    one :class:`~.GivensPair`. For the real-valued matrix above:

    >>> rule = qp.list_decomps(qp.BasisRotationPair)["real"]
    >>> [(o.name, o.wires) for o in qp.tape.make_qscript(rule)(**op.arguments).operations]
    [('GivensPair', Wires([0, 2, 1, 3]))]

    .. details::
        :title: Available decompositions

        .. decomposition-table:: qp.BasisRotationPair
            :stacked:
            :symbols: :math:`N \times N` matrix :math:`u` (``unitary_matrix``) on :math:`N`
                spin-up and :math:`N` spin-down wires
            :example: :math:`N=3`, with :math:`\det u = -1` for the real-valued rule

            .. decomposition-rule:: to_basis_rotations
                :image: /_static/decomposition_thumbnails/basis_rotation_pair_basis_rotations.svg

                :class:`~.BasisRotation` on :math:`N` wires | :math:`2` | 2

            .. decomposition-rule:: real
                :image: /_static/decomposition_thumbnails/basis_rotation_pair_real_givens.svg
                :requires: real-valued :math:`u`
                :where: :math:`[\cdot]` is 1 if the condition holds and 0 otherwise, and the
                    :class:`~.GivensPair` gates receive the ``work_wires``

                :class:`~.PauliZ` | :math:`2\,[\det u = -1]` | 2
                :class:`~.GivensPair` | :math:`N(N-1)/2` | 3

            .. decomposition-rule:: complex
                :image: /_static/decomposition_thumbnails/basis_rotation_pair_complex_givens.svg
                :requires: complex-valued :math:`u`
                :where: the :class:`~.GivensPair` and :class:`~.RZLayer` gates receive the
                    ``work_wires``

                :class:`~.RZLayer` on two wires | :math:`\leq N(N+1)/2` | 6
                :class:`~.GivensPair` | :math:`N(N-1)/2` | 3
                :class:`~.GlobalPhase` | :math:`1` | 1
    """

    dynamic_argnames = ("unitary_matrix",)
    wire_argnames = ("wires_up", "wires_down", "work_wires")
    compilable_argnames = ("check",)

    # As for BasisRotation, 'unitary_matrix' is deliberately left out of the 'arg_specs'
    # so that real-valued and complex-valued matrices decompose differently.
    arg_specs = {"wires_up": Wire[-1], "wires_down": Wire[-1], "work_wires": Wire[-1]}

    grad_method = None

    def __init__(
        self,
        unitary_matrix: TensorLike,
        wires_up: WiresLike,
        wires_down: WiresLike,
        work_wires: WiresLike = (),
        check: bool = False,
    ):
        M, N = math.shape(unitary_matrix)

        if M != N:
            raise ValueError(f"The unitary matrix should be of shape NxN, got {(M, N)}")

        if check:
            if not math.is_tracer(unitary_matrix) and not math.allclose(
                unitary_matrix @ math.conj(unitary_matrix).T,
                math.eye(M, dtype=complex),
                atol=1e-4,
            ):
                raise ValueError("The provided transformation matrix should be unitary.")

        wires_up, wires_down, work_wires = Wires(wires_up), Wires(wires_down), Wires(work_wires)
        if len(wires_up) != len(wires_down):
            raise ValueError(
                "wires_up and wires_down must have the same number of wires, got "
                f"{len(wires_up)} and {len(wires_down)}."
            )
        if len(wires_up) < 2:
            raise ValueError(
                f"This template requires at least two wires per spin, got {len(wires_up)}"
            )
        validate_no_wire_overlaps(
            {"wires_up": wires_up, "wires_down": wires_down, "work_wires": work_wires}
        )

        super().__init__(
            unitary_matrix, wires_up=wires_up, wires_down=wires_down, work_wires=work_wires
        )

    @property
    def wires(self) -> Wires:
        """All wires involved in the operation, with the work wires last."""
        return self.wires_up + self.wires_down + self.work_wires
