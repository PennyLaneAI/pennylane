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


"""Built-in decomposition rules for templates.subroutines.superposition_thc."""

import numpy as np

from pennylane2 import math
from pennylane2.control_flow import for_loop
from pennylane2.decomposition import add_decomps, register_resources
from pennylane2.ops import RY, GlobalPhase, Hadamard, MultiControlledX, X, Z, adjoint, ctrl
from pennylane2.templates.subroutines.arithmetic.left_classical_comparator import (
    LeftClassicalComparator,
)
from pennylane2.templates.subroutines.arithmetic.left_quantum_comparator import (
    LeftQuantumComparator,
)
from pennylane2.templates.subroutines.arithmetic.temporary_and import TemporaryAND
from pennylane2.templates.subroutines.flip_sign import FlipSign
from pennylane2.templates.subroutines.superposition_thc import (
    SuperpositionTHC,
    _num_amplification_rounds,
)
from pennylane2.typing import Bool, Wire
from pennylane2.wires import Wires, concatenate_wires

from .alias_sampling import _apply_hadamards


# pylint: disable-next=too-many-arguments
def _left_inequalities(M, N, mu_wires, nu_wires, work_wires, keep_eq=False):
    r"""Apply the inequality tests that flag a valid THC index pair.

    Computes the comparisons that define the valid index set onto dedicated flag
    wires of the auxiliary register (Fig. 3 of `Lee et al. (2021)
    <https://arxiv.org/abs/2011.03494>`_):

    * ``work_wires[1]``: :math:`\nu <= M` (classical comparison against the THC rank).
    * ``work_wires[2]``: :math:`\mu \leq \nu` (quantum comparison between the two registers).
    * ``work_wires[3]``: :math:`\nu = M` (classical equality against the THC rank,
      i.e. the one-body sentinel column). Only computed when ``keep_eq`` is ``False``.
    * ``work_wires[4]``: :math:`\mu \geq N/2` (classical comparison selecting two-body
      terms; equivalently, the one-body block keeps :math:`\mu < N/2`, the :math:`N/2`
      one-body terms).

    The auxiliary wires used on each comparator are drawn from disjoint slices of ``work_wires``
    starting at index ``7``, except for the one-body sentinel flag calculator, which resets its
    work wires directly and therefore takes the whole pool from index ``7`` on.

    Args:
        M (int): The THC rank.
        N (int): The number of spin orbitals.
        mu_wires (WiresLike): The wires storing the first THC index :math:`\mu`.
        nu_wires (WiresLike): The wires storing the second THC index :math:`\nu`.
        work_wires (WiresLike): The auxiliary wires.
        keep_eq (bool): If ``False`` (the default, used in the forward passes and the
            first adjoint), ``work_wires[3]`` is computed via the zero-controlled
            ``MultiControlledX``. If ``True`` (used only in the final
            ``adjoint(_left_inequalities)``), that gate is skipped so the prepared
            ``work_wires[3]`` flag is left in place as an output.
    """
    mu_wires = Wires(mu_wires)
    nu_wires = Wires(nu_wires)
    work_wires = Wires(work_wires)

    n = len(mu_wires)

    if not keep_eq:
        # We check if the register is in state M.
        # To do so, we use the fact that a MultiControlledX with control_values = 0 detects if
        # the register is in state 0, and we shift that state with MultiX before and after.
        # TODO: Replace by TemporaryAND ladder if it does not cost the qubits for too long
        MultiControlledX(
            wires=nu_wires + work_wires[3:4],
            control_values=math.int_to_binary(M, n),
            work_wires=work_wires[7:],
            work_wire_type="zeroed",
        )

    LeftClassicalComparator(
        nu_wires,
        M,
        target_wire=work_wires[1],
        work_wires=work_wires[7 : 7 + n - 1],
        comparator="<=",
    )
    LeftQuantumComparator(
        mu_wires,
        nu_wires,
        target_wire=work_wires[2],
        work_wires=work_wires[7 + n - 1 : 7 + 2 * n - 1],
        comparator="<=",
    )

    LeftClassicalComparator(
        mu_wires,
        N // 2,
        target_wire=work_wires[4],
        work_wires=work_wires[7 + 2 * n - 1 : 7 + 3 * n - 2],
        comparator=">=",
    )


# pylint: disable-next=unused-argument
def _superposition_thc_standard_resources(M, N, mu_wires, nu_wires, work_wires):
    r"""Returns the exact gate counts of the SuperpositionTHC decomposition."""

    n = len(mu_wires)
    num_work_wires = len(work_wires)
    num_rounds = _num_amplification_rounds(M, N, n)

    # Number of zeroed work wires available to each gate, spelled as in the decomposition:
    # extra_work = work_wires[3n+5:], the MCX of _left_inequalities takes work_wires[7:], the
    # reflection takes work_wires[1:] and the Controlled(Z) of step 3 one wire more than
    # extra_work. The Controlled(X) of step 6 is the only one left with extra_work alone.
    extra_work = max(0, num_work_wires - (3 * n + 5))

    lcc_le = LeftClassicalComparator(Wire[n], M, Wire[1], Wire[n - 1], comparator="<=")
    lcc_gt = LeftClassicalComparator(Wire[n], N // 2, Wire[1], Wire[n - 1], comparator=">=")
    lqc = LeftQuantumComparator(Wire[n], Wire[n], Wire[1], Wire[n], comparator="<=")
    mcx = MultiControlledX(Wire[n + 1], Bool[n], Wire[num_work_wires - 7], work_wire_type="zeroed")

    return {
        GlobalPhase: num_rounds,
        Hadamard: 2 * n + 4 * n * num_rounds,
        X: 2 * num_rounds + 2,
        RY: 2 * num_rounds,
        TemporaryAND: num_rounds + 1,
        FlipSign(
            [0] * (2 * n + 1), Wire[2 * n + 1], work_wires=Wire[num_work_wires - 1]
        ): num_rounds,
        adjoint(TemporaryAND(Wire[3])): num_rounds + 1,
        MultiControlledX(Wire[4], work_wires=Wire[extra_work], work_wire_type="zeroed"): 1,
        ctrl(
            Z(Wire[1]), Wire[3], work_wires=Wire[extra_work + 1], work_wire_type="zeroed"
        ): num_rounds,
        # _left_inequalities applied once per round and once for the output flags, in the
        # forward direction
        lcc_le: num_rounds + 1,
        lcc_gt: num_rounds + 1,
        lqc: num_rounds + 1,
        # and as many times as an adjoint.
        adjoint(lcc_le): num_rounds + 1,
        adjoint(lcc_gt): num_rounds + 1,
        adjoint(lqc): num_rounds + 1,
        mcx: num_rounds + 1,
        # The final adjoint keeps the equality flag and skips this gate.
        adjoint(mcx): num_rounds,
    }


@register_resources(_superposition_thc_standard_resources, name="amplitude_amplification")
def superposition_thc_standard(M, N, mu_wires, nu_wires, work_wires, **_):
    #
    # The first seven `work_wires` correspond to the flag/auxiliary register in Fig. 3 of
    # https://arxiv.org/pdf/2011.03494. After the routine, all work wires return to the zero
    # state except the flags work_wires[3] and work_wires[6], and work_wires[0], whose cleaning
    # rotation we omit. Note that the paper uses 1-based indexing, whereas we use 0-based indexing.

    """Decompose ``SuperpositionTHC`` using the ``amplitude_amplification`` strategy."""
    mu_wires = Wires(mu_wires)
    nu_wires = Wires(nu_wires)
    work_wires = Wires(work_wires)

    n = len(mu_wires)
    extra_work = work_wires[7 + 3 * n - 2 :]
    index_wires = list(mu_wires + nu_wires)
    num_rounds = _num_amplification_rounds(M, N, n)

    # 1. Equal superposition over both index registers.
    _apply_hadamards(index_wires)

    # 2. The rotation of work_wires[0] lowers the amplitude of the valid pairs to
    # sin(pi / (4k + 2)), which k rounds of amplitude amplification raise to exactly one.
    frac_valid = (N // 2 + M * (M + 1) // 2) / 4**n
    angle = 2 * math.arcsin(math.sin(np.pi / (4 * num_rounds + 2)) / math.sqrt(frac_valid))

    @for_loop(num_rounds)
    def _amplification_round(_):
        # Each round rotates work_wires[0] for its oracle and undoes the rotation in step 4.
        RY(angle, wires=work_wires[0])

        # 3. Flag the valid index pairs, then mark the "success" subspace with a phase.
        _left_inequalities(M, N, mu_wires, nu_wires, work_wires)

        # Replace Toffolis by temporary ANDs. For this, we need to move the PauliX on
        # work_wires[5] around a little bit
        TemporaryAND(work_wires[3:6])
        X(wires=work_wires[5])
        # The comparators leave their scratch dirty until the adjoint of step 4, so the only
        # zeroed wires here are the not-yet-written success flag and whatever was passed in
        # extra.
        ctrl(
            Z(work_wires[5]),
            control=work_wires[0:3],
            work_wires=work_wires[6:7] + extra_work,
            work_wire_type="zeroed",
        )
        X(wires=work_wires[5])
        adjoint(TemporaryAND(work_wires[3:6]))

        # 4. Uncompute the flags and the amplitude-marking rotation. The closure keeps ``M``
        # and ``N`` concrete; passing them as traced arguments breaks the comparators, whose
        # classical operands must be compile-time constants.
        # Keep the comparators symbolic so their adjoint rules can select measurement-based
        # uncomputation without reversing measurements in an expanded forward rule.
        adjoint(lambda: _left_inequalities(M, N, mu_wires, nu_wires, work_wires))()
        RY(-angle, wires=work_wires[0])

        # 5. Reflection about the equal-superposition state (the amplification step).
        _apply_hadamards(index_wires)

        # Fig. 3 has a typo; the correct reflection state is [0...0]
        # Step 4 undid every flag and every comparator, so all of ``work_wires`` but the
        # amplitude amplification wire is zeroed and can absorb the controls of this reflection.
        FlipSign([0] * (2 * n + 1), mu_wires + nu_wires + work_wires[:1], work_wires=work_wires[1:])
        GlobalPhase(np.pi)

        _apply_hadamards(index_wires)

    _amplification_round()  # pylint: disable=no-value-for-parameter

    # 6. Recompute the flags onto the output auxiliary register (work_wires[5], work_wires[6]).
    _left_inequalities(M, N, mu_wires, nu_wires, work_wires)

    TemporaryAND(work_wires[3:6])
    X(wires=work_wires[5])
    MultiControlledX(
        wires=concatenate_wires(work_wires[1:3], work_wires[5:7]),
        work_wires=extra_work,
        work_wire_type="zeroed",
    )
    X(wires=work_wires[5])
    adjoint(TemporaryAND(work_wires[3:6]))

    # 7. Final uncomputation, keeping the diagonal (mu = nu) equality flag.
    # The rotation that would clean work_wires[0] back to |0> is omitted (see note above).
    adjoint(lambda: _left_inequalities(M, N, mu_wires, nu_wires, work_wires, keep_eq=True))()


add_decomps(SuperpositionTHC, superposition_thc_standard)
