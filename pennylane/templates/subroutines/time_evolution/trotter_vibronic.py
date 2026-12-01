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
"""Contains the ``TrotterVibronic`` template for vibronic Hamiltonian time evolution."""

from functools import reduce

import numpy as np

from pennylane import capture, compiler, math
from pennylane.allocation import allocate
from pennylane.capture import hint
from pennylane.control_flow import for_loop
from pennylane.core.operator import Operator2
from pennylane.decomposition import add_decomps, register_resources
from pennylane.numeric_hamiltonians import VibronicHamiltonian
from pennylane.ops import CNOT, Hadamard, adjoint, change_op_basis, cond
from pennylane.ops.op_math.change_op_basis2 import _change_op_basis_abstract
from pennylane.ops.subcircuit import subcircuit
from pennylane.typing import AbstractArray, AbstractWires, Float, Wire
from pennylane.wires import Wires, WiresLike

from ..aqft import AQFT
from ..arithmetic.out_multiplier import (
    OutMultiplier,
    _caddsub_multiplication,
    _caddsub_multiplication_resources,
)
from ..arithmetic.semi_adder import SemiAdder
from ..arithmetic.signed_out_multiplier import SignedOutMultiplier
from ..arithmetic.signed_out_square import SignedOutSquare
from ..multix import MultiX
from ..qrom import QROM

_BRANCH_TERMS = ("constant", "linear", "quadratic", "bilinear", "kinetic")


class TrotterVibronic(Operator2):
    r"""Second-order Trotter circuit for vibronic Hamiltonian simulation using phase-gradient
    arithmetic.

    This template realizes :math:`U \approx e^{-iHt}` for a vibronic Hamiltonian, using the
    phase-gradient arithmetic construction of `Motlagh et al, arXiv:2411.13669
    <https://arxiv.org/abs/2411.13669>`__,

    .. math::

        H = \sum_{i=0}^{F-1} H_i + H_{\text{kin}},
        \qquad
        H_i = V_i D_i(Q) V_i^\dagger,
        \qquad
        H_{\text{kin}} = \sum_r t_r P_r^2 .

    .. seealso:: :class:`pennylane.VibronicHamiltonian`

    Args:
        evolution_time (float): time :math:`t` for which to evolve under the vibronic Hamiltonian.
        num_trotter_steps (int): number of second-order Trotter steps to use.
        hamiltonian (:class:`pennylane.VibronicHamiltonian`): A
            :class:`pennylane.VibronicHamiltonian` instance whose arguments are ``constant``,
            ``linear``, ``quadratic`` and ``kinetic``. The expected shapes are
            ``constant: (F, N, N)``, ``linear: (F, N, N, M)``, ``quadratic: (F, N, N, M, M)`` and
            ``kinetic: (N, N, M, M)``, where ``F`` is the number of position fragments, ``N`` the
            number of electronic states and ``M`` the number of vibrational modes. ``N`` must be a
            power of 2, and the fragments must follow the "XOR" scheme described in the
            Implementation Details section. See the documentation for
            :class:`pennylane.VibronicHamiltonian` for more information.
        electronic_wires (WiresLike): the :math:`n` electronic-state wires.
        vib_wires (WiresLike): the :math:`M \cdot k` vibrational-mode wires, provided as a single
            flattened register. Internally these are reshaped into ``M`` registers of ``k`` wires,
            one per mode, via ``np.array(vib_wires).reshape(M, -1)``.
        phase_gradient_wires (WiresLike): at least :math:`b` wires holding the `phase-gradient
            resource state <https://pennylane.ai/compilation/phase-gradient>`__, assumed to be
            prepared upfront. Only the first :math:`b` wires are used.
        coefficient_wires (WiresLike): the :math:`b` wires of the Hamiltonian-coefficient
            register. If omitted (default), they are dynamically allocated in the decomposition,
            with :math:`b` equal to ``len(phase_gradient_wires)``.
        cache_wires (WiresLike): the :math:`2k` cache wires for squared/multiplied mode registers.
            If omitted (default), they are dynamically allocated in the decomposition.
        work_wires (WiresLike): the :math:`\max(n-1, b+1, 2k+2)` work wires for data loading and
            arithmetic. If omitted (default), they are dynamically allocated in the decomposition.
        aqft_order (int): approximation order of the :class:`~.AQFT` used to transform between
            position and momentum space. If ``None`` (default), no approximation is made
            (``aqft_order = k - 1``).
        branch_probs (dict[str, float]): probabilities for the fragment terms to be applied rather
            than skipped for vanishing coefficients, used as resource hints.
            See note below for details.

    **Example**

    Let's first create a :class:`pennylane.VibronicHamiltonian` with dummy data.

    .. code-block:: python

        import numpy as np
        import pennylane as qp

        n_states, n_modes, k, b = 2, 1, 2, 3
        n = int(np.ceil(np.log2(n_states)))
        # A single diagonal position fragment with non-zero constant/linear coefficients, and a
        # diagonal kinetic fragment.
        constant = np.zeros((1, n_states, n_states))
        constant[0, 0, 0], constant[0, 1, 1] = 0.4, -0.4
        linear = np.zeros((1, n_states, n_states, n_modes))
        linear[0, 0, 0, 0], linear[0, 1, 1, 0] = 0.2, -0.2

        hamiltonian = qp.VibronicHamiltonian(
            constant=constant,
            linear=linear,
            quadratic=np.zeros((1, n_states, n_states, n_modes, n_modes)),
            kinetic=np.einsum(
                "ab,cd->abcd", np.eye(n_states), np.diag(0.3 * np.ones(n_modes))
            ),
        )

    We can analyze a compiled circuit that includes ``TrotterVibronic``.

    .. code-block:: python

        wires = qp.registers({
            "electronic": n, "vib_wires": n_modes * k, "cache": 2 * k,
            "coefficients": b, "phase_gradient": b, "work": max(n - 1, b + 1, 2 * k + 2),
        })
        all_wires = qp.wires.Wires.all_wires(list(wires.values()))

        # Retain the arithmetic subtemplates in the resource counts.
        gate_set = qp.gate_sets.ALL_OPS | {
            qp.PhaseGradientStatePrep, qp.QROM, qp.SemiAdder, qp.MultiX,
            qp.MultiControlledX, qp.TemporaryAND, "Adjoint(TemporaryAND)",
            qp.AQFT, "Adjoint(AQFT)", qp.SignedOutSquare, "Adjoint(SignedOutSquare)",
            qp.OutMultiplier, "C(MultiX)",
        }

        @qp.qjit(target="mlir")
        @qp.decompose(gate_set=gate_set)
        @qp.qnode(qp.device("null.qubit", wires=all_wires))
        def circuit():
            qp.PhaseGradientStatePrep(wires["phase_gradient"])
            qp.TrotterVibronic(
                evolution_time=1.0, num_trotter_steps=1, hamiltonian=hamiltonian,
                electronic_wires=wires["electronic"], vib_wires=wires["vib_wires"],
                cache_wires=wires["cache"], coefficient_wires=wires["coefficients"],
                phase_gradient_wires=wires["phase_gradient"], work_wires=wires["work"],
                aqft_order=1,
            )
            return qp.probs(wires=wires["electronic"])

    >>> qp.analyze(circuit)().resources.quantum_operations
    {'1C(MultiX)': 8, 'AQFT': 1, 'Adjoint(AQFT)': 1, 'Adjoint(SignedOutSquare)': 1, 'Adjoint(TemporaryAND)': 10, 'CNOT': 48, 'MultiControlledX': 16, 'MultiX': 2, 'OutMultiplier': 1, 'PauliX': 28, 'PhaseGradientStatePrep': 1, 'QROM': 6, 'SemiAdder': 4, 'SignedOutSquare': 1, 'TemporaryAND': 10}

    .. note::

        The keys of ``branch_probs`` are ``"constant"``, ``"linear"``, ``"quadratic"``,
        ``"bilinear"`` and ``"kinetic"``. The probabilities are attached as ``"branch-prob"``
        hints via :func:`~.hint` to the conditionals that skip the respective terms, and thus
        only expect resource accounting but not the circuit itself. In addition,
        they weight the gate counts of the terms in the resource estimates of the decomposition,
        rounded up per fragment visit, and thus affect the weights in the graph-based
        decomposition system.

        If ``branch_probs=None`` (default), the probablities are computed from ``hamiltonian``
        and ``evolution_time`` if both are concrete, and omitted otherwise.

        Providing ``branch_probs`` replaces the probabilities computed from ``hamiltonian`` and
        ``evolution_time`` entirely, rather than updating them. Terms missing from
        ``branch_probs`` are left unhinted and counted at every visit.

    .. details::
        :title: Available decompositions

        .. decomposition-table:: qp.TrotterVibronic
            :stacked:
            :symbols: :math:`F` position fragments, :math:`M` modes with :math:`k` wires each,
                :math:`n` electronic wires, :math:`b` coefficient and phase gradient wires, and
                :math:`r` = ``num_trotter_steps``
            :example: :math:`F=1`, :math:`M=1`, :math:`k=1`, :math:`n=1`,
                :math:`b=1`, :math:`r=1`

            .. decomposition-rule:: vibronic_trotter_steps
                :image: /_static/decomposition_thumbnails/trotter_vibronic_phase_gradient.svg
                :where: :math:`P = 2Fr` position-fragment visits and :math:`K = M(M-1)/2` mode
                    pairs, and :math:`[b > 1]` is 1 if :math:`b > 1` and 0 otherwise.
                    All counts are upper bounds: terms with zero coefficients are
                    skipped, and the :class:`~.Hadamard` and :class:`~.CNOT` counts also depend
                    on each fragment's electronic diagonalization. The counts of the gates from
                    the half-signed multipliers assume :math:`k \leq b`, and :math:`2k \leq b`
                    if :math:`K > 0`

                :class:`~.Hadamard` | :math:`2P` | 0
                :class:`~.CNOT` | :math:`2P(n-1) + 3Pk(M(2b-k) + 4K(b-k))` | 6
                :class:`~.X` | :math:`P(M + K)(2b + 8)` | 20
                :class:`~.X` with 1 control on :math:`|0\rangle` | :math:`4Pk(M + 2K)` | 8
                :class:`~.MultiX` with 1 control on :math:`|0\rangle` | :math:`2Pk(M + 2K)\,[b > 1]` | 0
                :class:`~.TemporaryAND` | :math:`\tfrac{Pk}{2}(M(2b-k+1) + 2K(2b-2k+1))` | 2
                :class:`Adjoint(TemporaryAND) <.TemporaryAND>` | :math:`\tfrac{Pk}{2}(M(2b-k+1) + 2K(2b-2k+1))` | 2
                :class:`~.QROM` | :math:`P(2 + 2M + K)` | 6
                :class:`~.SemiAdder` | :math:`P(1 + M + K)` | 4
                :class:`~.OutMultiplier` | :math:`PM + rM` | 1
                :class:`~.SignedOutSquare` | :math:`PM + rM` | 1
                :class:`Adjoint(SignedOutSquare) <.SignedOutSquare>` | :math:`PM + rM` | 1
                :class:`~.SignedOutMultiplier` | :math:`PK` | 0
                :class:`Adjoint(SignedOutMultiplier) <.SignedOutMultiplier>` | :math:`PK` | 0
                :class:`~.MultiX` | :math:`2rM` | 2
                :class:`~.AQFT` | :math:`rM` | 1
                :class:`Adjoint(AQFT) <.AQFT>` | :math:`rM` | 1

    .. details::
        :title: Register Sizes
        :href: register-sizes

        With :math:`N` electronic states (:math:`n = \lceil\log_2(N)\rceil` qubits), :math:`M`
        vibrational modes (:math:`k` qubits each), and :math:`b`-qubit coefficient and
        phase-gradient registers, the wire registers should have the following sizes:

        .. list-table::
           :widths: 25 25 50
           :header-rows: 1

           * - Argument
             - Expected size
             - Physical meaning / information content
           * - ``electronic_wires``
             - :math:`n`
             - electronic state
           * - ``vib_wires``
             - :math:`M \cdot k`
             - positions of all vibrational modes (signed), flattened
           * - ``cache_wires``
             - :math:`2k`
             - cached squares/products of modes (signed/unsigned)
           * - ``coefficient_wires``
             - :math:`b`
             - Hamiltonian coefficients (unsigned); optional, dynamically allocated if omitted
           * - ``phase_gradient_wires``
             - :math:`\ge b`
             - phase-gradient state (unsigned)
           * - ``work_wires``
             - :math:`\max(n-1, b+1, 2k+2)`
             - data-loading/arithmetic scratch

    .. details::
        :title: Implementation Details
        :href: implementation-details

        This section shows how the dense :class:`pennylane.VibronicHamiltonian` is turned into gates,
        making every phase prefactor explicit, following `Motlagh et al, arXiv:2411.13669
        <https://arxiv.org/abs/2411.13669>`__ (see also this `PennyLane demo
        <https://pennylane.ai/demos/simulating_vibronic_dynamics>`__ for a from-scratch,
        step-by-step implementation). The mode positions :math:`Q_r` and momenta
        :math:`P_r` are the signed (two's-complement) integers on the mode sub-registers of
        ``vib_wires``, and :math:`a` labels an ``electronic_wires`` basis state. Operator products
        below use the standard convention that the rightmost factor is applied first.

        The Hamiltonian is a sum of :math:`F` position fragments and one kinetic fragment,

        .. math::

            H = \sum_{i=0}^{F-1} H_i + H_{\text{kin}},
            \qquad
            H_i = V_i D_i(Q) V_i^\dagger,
            \qquad
            H_{\text{kin}} = \sum_r t_r P_r^2 .

        Here :math:`V_i` (step 3) rotates into a fragment-specific electronic eigenbasis, and
        :math:`D_i(Q)` is the diagonal generator on ``electronic_wires``,

        .. math::

            D_i(Q) = \sum_a \theta_{i,a}(Q) |a\rangle\langle a|,

        whose entries for electronic state :math:`a` are degree-2 polynomials in the mode positions,

        .. math::

            \theta_{i,a}(Q) = c_a + \sum_r l_{a,r} Q_r + \sum_r q_{a,r} Q_r^2
                              + \sum_{r<s} \beta_{a,rs} Q_r Q_s .

        The entries :math:`c, l, q, \beta` are the diagonalized ``constant``/``linear``/``quadratic``
        tensors of the :class:`~.VibronicHamiltonian` and :math:`t_r` the diagonal of its
        ``kinetic`` tensor. The ``quadratic`` tensor packs both
        :math:`q_{a,r}` (diagonal, ``[..., r, r]``) and :math:`\beta_{a,rs}` (read once from the
        entry with :math:`r < s`). The mirror entry :math:`(s, r)` is ignored, so put the full
        weight on :math:`r < s`. Splitting it evenly between the two would drop half.

        The Hamiltonian must follow the "XOR" fragmentation scheme of the reference above:
        position fragment :math:`i` may only populate the electronic matrix elements at index
        pairs :math:`(j, i \oplus j)` (bitwise XOR), for :math:`i = 0, \dots, F-1`. This is what
        lets :math:`V_i` (step 3) be the fixed single-Hadamard/CNOT circuit derived from the key
        :math:`(0, i)`. A Hamiltonian with a different fragment structure will silently produce an
        incorrect circuit. :math:`N` itself must be a power of 2, since :math:`V_i` is only
        guaranteed orthogonal when it spans the full :math:`2^n`-dimensional electronic space. See
        the demo's `fragmentation and diagonalization
        <https://pennylane.ai/demos/simulating_vibronic_dynamics#fragmentation-and-diagonalization>`__
        section for the general (non-XOR) construction of :math:`V_i`.

        **1. Second-order Trotter.**
        With :math:`n_T =` ``num_trotter_steps`` and :math:`\Delta t = t/n_T`, :math:`e^{-iHt}` is
        approximated by :math:`n_T` repetitions of the symmetric step

        .. math::

            S_2(\Delta t) = \Big(\prod_{i=0}^{F-1} e^{-i H_i \Delta t/2}\Big)
                            e^{-i H_{\text{kin}} \Delta t}
                            \Big(\prod_{i=F-1}^{0} e^{-i H_i \Delta t/2}\Big),

        so each position fragment is visited twice per step at :math:`\tau = \Delta t/2` and the
        kinetic fragment once at :math:`\Delta t`. See the demo's `assembling the Trotter step
        <https://pennylane.ai/demos/simulating_vibronic_dynamics#assembling-the-trotter-step>`__
        section for the fragment loop this unrolls into.

        **2. Phase-gradient arithmetic.**
        Each fragment is diagonal, so evolving it reduces to imprinting a phase per basis state
        with the `phase-gradient trick <https://pennylane.ai/compilation/phase-gradient>`__: the
        ``phase_gradient_wires`` are required to hold

        .. math::

            |\nabla n\rangle = \tfrac{1}{\sqrt{2^b}}\sum_{j=0}^{2^b-1} e^{-2\pi i j/2^b}|j\rangle,
            \qquad
            \text{ADD}(m)|\nabla n\rangle = e^{+2\pi i m/2^b}|\nabla n\rangle .

        A phase :math:`\tau\,\theta_{i,a}` is imprinted by loading its :math:`b`-bit fixed-point
        encoding :math:`m` into ``coefficient_wires`` and adding it into ``phase_gradient_wires``
        with a :class:`~.SemiAdder`:

        .. code-block::

            coefficient : ─|m⟩─╭SemiAdder─|m⟩─┤
            |∇n⟩        : ─────╰SemiAdder─────┤  e^{+2πi m/2^b}|∇n⟩

        The sign of the ADD identity is positive, so coefficients are negated before encoding,
        :math:`m = \text{encode}(-\tau\theta_{i,a})`, giving the target :math:`e^{-i\tau\theta}`.
        Rounding to :math:`b` bits (mod :math:`2\pi`) is a discretization error on top of the
        Trotter truncation.

        **3. Electronic diagonalization.**
        Each position fragment is diagonalized by a Clifford :math:`V_i` (Fig. 2 of the reference),

        .. math::

            e^{-i H_i \tau} = V_i e^{-i D_i(Q)\tau} V_i^\dagger,
            \qquad
            V_i = \Big(\prod_{j \ne c} \text{CNOT}_{c \to j}\Big) H_c,
            \quad V_0 = I .

        Here :math:`c` is the least-significant set bit of :math:`i`, and the product runs over its
        other set bits :math:`j`. For :math:`i = 3` on two ``electronic_wires``:

        .. code-block::

            electronic[0]: ──────╭X─┤
            electronic[1]: ──H───╰●─┤

        **4. Position fragment.**
        Each monomial of :math:`\theta_{i,a}(Q)` follows the same pattern: a :class:`~.QROM`
        controlled on ``electronic_wires`` loads its coefficient into ``coefficient_wires``
        (differentially, i.e. only the change from the previous term), an arithmetic block writes
        the monomial's phase into ``phase_gradient_wires`` as in step 2, and a final
        :class:`~.QROM` unloads the last coefficient back to :math:`|0\rangle`:

        .. code-block::

            electronic  : ─╭QROM─────────────╭QROM─┤
            coefficient : ─╰QROM─╭arithmetic─╰QROM─┤
            |∇n⟩        : ───────╰arithmetic───────┤  e^{-iτ θ}

        The arithmetic block per monomial (skipped when the coefficient vanishes):

        * :math:`c_a` -- :class:`~.SemiAdder`.
        * :math:`l_{a,r} Q_r` -- a half-signed multiply of the (unsigned) coefficient by the
          signed :math:`Q_r`.
        * :math:`q_{a,r} Q_r^2` -- :class:`~.SignedOutSquare` then a plain :class:`~.OutMultiplier`.
        * :math:`\beta_{a,rs} Q_r Q_s` -- :class:`~.SignedOutMultiplier` then the same
          half-signed multiply as the linear term.

        The half-signed multiply uses the controlled add/subtract decomposition of
        :class:`~.OutMultiplier` (`arXiv:2410.00899 <https://arxiv.org/abs/2410.00899>`__), with
        the bits of the signed register controlling the add/subtract steps. Flipping its sign bit
        swaps the add and subtract branches of the sign bit's step, which accounts for the
        negative weight of the sign bit in two's complement and makes the final correction step
        of the unsigned multiplication obsolete. Its gates are
        applied directly, without an :class:`~.OutMultiplier` wrapper.
        :math:`Q_r^2` uses the low :math:`2k-1` ``cache_wires`` and :math:`Q_r Q_s` all
        :math:`2k`, and each square/product is uncomputed after use. See the
        demo's `potential step
        <https://pennylane.ai/demos/simulating_vibronic_dynamics#the-potential-step>`__ section for
        an explicit, ungraphed version of this pattern.

        **5. Kinetic fragment.**
        The kinetic fragment is mode-diagonal in momentum space,

        .. math::

            e^{-i H_{\text{kin}} \Delta t} = \prod_r \text{QFT}_r^\dagger e^{-i t_r P_r^2 \Delta t}
                                             \text{QFT}_r,

        where :math:`\text{QFT}_r` maps mode :math:`r` from position to momentum space
        (implemented as an :class:`~.AQFT`), :math:`t_r` is read from the :math:`(0,0)` electronic
        block of ``kinetic`` (any electronic dependence is ignored), and
        :math:`e^{-i t_r P_r^2 \Delta t}` reuses the
        square-and-multiply of the quadratic term (step 4). Since :math:`t_r` is state-independent,
        it is written directly to ``coefficient_wires`` without a :class:`~.QROM`. See the demo's
        `kinetic step <https://pennylane.ai/demos/simulating_vibronic_dynamics#the-kinetic-step>`__
        section for an explicit, ungraphed version of this basis change and arithmetic.
    """

    dynamic_argnames = ("evolution_time",)
    hybrid_argnames = ("hamiltonian",)
    wire_argnames = (
        "cache_wires",
        "coefficient_wires",
        "electronic_wires",
        "phase_gradient_wires",
        "vib_wires",
        "work_wires",
    )
    # Static rather than dynamic: sets the resource-function gate counts or compiler hints, and
    # can't be `compilable_argnames` alongside the hybrid `hamiltonian` argument.
    static_argnames = ("num_trotter_steps", "aqft_order", "branch_probs")

    arg_specs = {
        "evolution_time": Float,
        "electronic_wires": Wire[-1],
        "vib_wires": Wire[-1],
        "phase_gradient_wires": Wire[-1],
        "coefficient_wires": Wire[-1],
        "cache_wires": Wire[-1],
        "work_wires": Wire[-1],
    }

    def __init__(  # pylint: disable=too-many-arguments
        self,
        evolution_time,
        num_trotter_steps,
        hamiltonian: VibronicHamiltonian,
        *,
        cache_wires: WiresLike = (),
        coefficient_wires: WiresLike = (),
        electronic_wires: WiresLike,
        phase_gradient_wires: WiresLike,
        vib_wires: WiresLike,
        work_wires: WiresLike = (),
        aqft_order=None,
        branch_probs=None,
    ):
        _validate_hamiltonian(hamiltonian)
        # Reject ``bool`` (subclass of ``int``); accept numpy integers.
        if (
            isinstance(num_trotter_steps, bool)
            or not isinstance(num_trotter_steps, (int, np.integer))
            or num_trotter_steps <= 0
        ):
            raise ValueError(
                "The number of Trotter steps should be a positive integer, "
                f"but got {num_trotter_steps}."
            )

        # Check register sizes against the Hamiltonian shape eagerly, when possible (wires may
        # be abstract, e.g. under capture, in which case this is deferred to decomposition time).
        if _wires_are_concrete(vib_wires) and _wires_are_concrete(electronic_wires):
            n_states = hamiltonian.num_states
            n_modes = hamiltonian.num_modes
            # `Wires(...)` cast needed since a single wire label is valid `WiresLike` but not
            # itself `len()`-able.
            num_vib_wires = len(Wires(vib_wires))
            if num_vib_wires % n_modes != 0:
                raise ValueError(
                    f"The number of vibrational wires ({num_vib_wires}) must be divisible by the "
                    f"number of modes ({n_modes})."
                )
            num_electronic = math.ceil_log2(n_states)
            if len(Wires(electronic_wires)) != num_electronic:
                raise ValueError(
                    f"Expected {num_electronic} electronic qubits for {n_states} electronic "
                    f"states, but got {len(Wires(electronic_wires))}."
                )

        if branch_probs is None:
            branch_probs = _branch_probs(hamiltonian, evolution_time, num_trotter_steps)
        if branch_probs is not None:
            # Static arguments must be hashable, and a fixed order lets equal values hash equally
            branch_probs = dict(branch_probs)
            branch_probs = tuple((t, branch_probs[t]) for t in _BRANCH_TERMS if t in branch_probs)

        super().__init__(
            evolution_time,
            num_trotter_steps,
            hamiltonian,
            cache_wires=cache_wires,
            coefficient_wires=coefficient_wires,
            electronic_wires=electronic_wires,
            phase_gradient_wires=phase_gradient_wires,
            vib_wires=vib_wires,
            work_wires=work_wires,
            aqft_order=aqft_order,
            branch_probs=branch_probs,
        )


def _trotter_vibronic_standard_resources(  # pylint: disable=too-many-arguments,unused-argument
    evolution_time,
    num_trotter_steps,
    hamiltonian,
    electronic_wires,
    vib_wires,
    coefficient_wires,
    phase_gradient_wires,
    cache_wires,
    work_wires,
    aqft_order,
    branch_probs,
):
    """Gate counts for the vibronic Trotter circuit.

    The counts of the position and kinetic fragment operators are exact at this level. The
    fragment operators carry their own inexact estimates: their terms are weighted with
    ``branch_probs`` and rounded up per visit, and the electronic diagonalization is bounded.
    """
    # ``evolution_time`` is part of the shared resource/decomposition signature but does not
    # affect the gate counts.
    num_fragments = hamiltonian.num_fragments
    n_states = hamiltonian.num_states
    n_modes = hamiltonian.num_modes
    n_elec = len(electronic_wires)
    b = _coefficient_register_size(coefficient_wires, phase_gradient_wires)
    k = len(vib_wires) // n_modes
    # Dynamically allocated registers are empty here; fall back to their allocated sizes so the
    # fragment operators are counted consistently with the decomposition.
    cache_size, work_size = _required_work_wire_sizes(hamiltonian, vib_wires, b)
    n_cache = len(cache_wires) if len(cache_wires) > 0 else cache_size
    n_work = len(work_wires) if len(work_wires) > 0 else work_size
    num_pairs = n_modes * (n_modes - 1) // 2

    fragment_wires = {
        "vib_wires": Wire[len(vib_wires)],
        "coefficient_wires": Wire[b],
        "phase_gradient_wires": Wire[b],
        "cache_wires": Wire[n_cache],
        "work_wires": Wire[n_work],
    }
    coefficients = (
        Float[n_states],
        Float[n_modes, n_states],
        Float[n_modes, n_states],
        Float[num_pairs, n_states] if num_pairs else None,
    )
    position = _VibronicPositionFragment(
        coefficients, electronic_wires=Wire[n_elec], **fragment_wires, branch_probs=branch_probs
    )
    diagonalization, undiagonalization = (
        _XorDiagonalization(0, Wire[n_elec], num_fragments=num_fragments, inverse=inverse)
        for inverse in (True, False)
    )
    kinetic = _VibronicKineticFragment(
        Float[n_modes],
        **fragment_wires,
        aqft_order=(aqft_order if aqft_order is not None else k - 1),
        branch_probs=branch_probs,
    )
    # Each Trotter step visits every position fragment twice (forward + backward).
    return {
        _change_op_basis_abstract(diagonalization, position, undiagonalization): (
            2 * num_fragments * num_trotter_steps
        ),
        kinetic: num_trotter_steps,
    }


def _square_and_multiply_rep(k, b, n_work):
    """Resource key of :func:`_square_and_multiply` for a ``k``-wire mode register, the
    ``b``-wire coefficient register and ``n_work`` work wires."""
    signed_square = SignedOutSquare(
        x_wires=Wire[k],
        output_wires=Wire[max(2 * k - 1, 1)],
        work_wires=Wire[n_work],
        output_wires_zeroed=True,
    )
    out_mult = OutMultiplier(
        x_wires=Wire[max(2 * k - 1, 1)],
        y_wires=Wire[b],
        output_wires=Wire[b],
        work_wires=Wire[n_work],
    )
    return _change_op_basis_abstract(signed_square, out_mult, adjoint(signed_square))


def _num_applied_terms(branch_probs, term, num_terms):
    """Number of applications of ``term`` out of ``num_terms`` visited terms, weighted with its
    probability in ``branch_probs`` and rounded up.

    A visited term is counted at least once, because the resources must contain the gates in its
    conditional branch, which is traced under capture even if it is never taken.
    """
    prob = dict(branch_probs or ()).get(term)
    if prob is None or num_terms == 0:
        return num_terms
    # Rounding first keeps float errors in exact products, e.g. ``6 * (2 / 3)``, from rounding up
    return max(int(np.ceil(round(prob * num_terms, 9))), 1)


def _coefficient_register_size(coefficient_wires, phase_gradient_wires):
    """Size ``b`` of the coefficient register: its own length, or ``len(phase_gradient_wires)``
    when dynamically allocated (both hold ``b``-bit precision data, see the class docstring)."""
    return len(coefficient_wires) if len(coefficient_wires) > 0 else len(phase_gradient_wires)


def _required_work_size(n, k, b):
    """Required size of the ``work`` register for ``n`` electronic qubits, ``k`` qubits per mode
    and ``b`` coefficient (and used phase-gradient) qubits.

    The largest requirements come from the QROM (``n - 1``), the multipliers into the
    phase-gradient register (``b + 1`` for controlled add/subtract multiplication), and the
    ``SignedOutMultiplier`` of two mode registers for the bilinear terms (``2k + 2``).
    """
    return max(n - 1, b + 1, 2 * k + 2)


def _required_work_wire_sizes(hamiltonian, vib_wires, b):
    """Required ``(cache, work)`` register sizes for the vibronic Trotter circuit."""
    n_states = hamiltonian.num_states
    n_modes = hamiltonian.num_modes
    k = len(vib_wires) // n_modes
    n = math.ceil_log2(n_states)
    return 2 * k, _required_work_size(n, k, b)


def _trotter_vibronic_standard_work_wires(  # pylint: disable=too-many-arguments
    hamiltonian, vib_wires, coefficient_wires, phase_gradient_wires, cache_wires, work_wires, **_
):
    """Number of zeroed work wires allocated when ``coefficient_wires``/``cache_wires``/
    ``work_wires`` are omitted."""
    b = _coefficient_register_size(coefficient_wires, phase_gradient_wires)
    cache_size, work_size = _required_work_wire_sizes(hamiltonian, vib_wires, b)
    num_alloc = 0
    if len(coefficient_wires) == 0:
        num_alloc += b
    if len(cache_wires) == 0:
        num_alloc += cache_size
    if len(work_wires) == 0:
        num_alloc += work_size
    return {"zeroed": num_alloc}


@register_resources(
    _trotter_vibronic_standard_resources,
    exact=True,
    work_wires=_trotter_vibronic_standard_work_wires,
    name="vibronic_trotter_steps",
)
def _trotter_vibronic_standard(  # pylint: disable=too-many-arguments
    evolution_time,
    num_trotter_steps,
    hamiltonian,
    electronic_wires,
    vib_wires,
    coefficient_wires,
    phase_gradient_wires,
    cache_wires,
    work_wires,
    aqft_order,
    branch_probs,
):
    n_states = hamiltonian.num_states
    n_modes = hamiltonian.num_modes
    n_elec = len(electronic_wires)

    mode_registers = _mode_registers(vib_wires, n_modes)

    resolved_aqft_order = aqft_order if aqft_order is not None else mode_registers.shape[1] - 1

    def _run(coefficients, cache, work):
        registers = {
            "electronic": electronic_wires,
            "cache": cache,
            "coefficients": coefficients,
            # The first ``b`` wires of a phase-gradient state form a ``b``-wire phase-gradient state
            "phase_gradient": phase_gradient_wires[:b],
            "work": work,
        }
        _validate_registers(registers, mode_registers, n_modes, n_states)
        _run_trotter_vibronic(
            evolution_time,
            num_trotter_steps,
            hamiltonian,
            registers,
            vib_wires,
            resolved_aqft_order,
            n_states,
            n_modes,
            n_elec,
            branch_probs,
        )

    # Dynamically allocate ``coefficient_wires``/``cache_wires``/``work_wires`` when omitted.
    b = _coefficient_register_size(coefficient_wires, phase_gradient_wires)
    cache_size, work_size = _required_work_wire_sizes(hamiltonian, vib_wires, b)
    coefficients = coefficient_wires
    cache = cache_wires
    work = work_wires
    need_coefficients = len(coefficients) == 0
    need_cache = len(cache) == 0
    need_work = len(work) == 0
    num_alloc = (
        (b if need_coefficients else 0)
        + (cache_size if need_cache else 0)
        + (work_size if need_work else 0)
    )

    with allocate(num_alloc, state="zero", restored=True) as allocated:
        start = 0
        if need_coefficients:
            coefficients = allocated[start : (start := start + b)]
        if need_cache:
            cache = allocated[start : (start := start + cache_size)]
        if need_work:
            work = allocated[start : (start := start + work_size)]
        _run(coefficients, cache, work)


add_decomps(TrotterVibronic, _trotter_vibronic_standard)


# ---------------------------------------------------------------------------
# ---------------------------- Electronic diagonalization -------------------
# ---------------------------------------------------------------------------


def _diagonalization_support(key, n_wires):
    """Return the control wire index and the CNOT target indices for a fragment key.

    ``key`` is the ``(row, column)`` index of the (first) non-zero off-diagonal
    electronic matrix element of a fragment. Following Fig. 2 of
    `Motlagh et al, arXiv:2411.13669 <https://arxiv.org/abs/2411.13669>`__, the
    fragment is diagonalized on the electronic register with a single Hadamard and a
    number of CNOTs, all acting on the wires where the bit strings of ``key[0]`` and
    ``key[1]`` differ.
    """
    bitstrings = [math.int_to_binary(int(k), n_wires) for k in key]
    diagonalization_key = (np.array(bitstrings[0]) + np.array(bitstrings[1])) % 2
    support = np.where(diagonalization_key)[0][::-1]
    return int(support[0]), [int(k) for k in support[1:]]


def _diagonalize_probs(num_fragments, n):
    """Compute the probabilities for the outer loop and the CNOT loop in
    ``_diagonalize_vibronic_circuit``."""
    # at least a Hadamard is applied for all but the first fragment
    apply_anything_prob = (num_fragments - 1) / num_fragments
    # CNOTs are applied whenever more than one bit is set in the fragment index, overall we compute
    # all set bits and subtract `num_fragments-1`, the number of "first set bits":
    num_cnots = np.sum(np.bitwise_count(np.arange(num_fragments))) - (num_fragments - 1)
    # For the probability we have to normalize by the inner loop size (n) and the effective outer
    # loop size (num_fragments - 1)
    cnot_prob = num_cnots / (n * (num_fragments - 1))
    return apply_anything_prob, cnot_prob


def _diagonalize_vibronic_circuit(fragment_idx, wires, num_fragments, inverse=False):
    r"""Diagonalize position fragment ``fragment_idx`` by applying Clifford operations on the
    electronic register, following the ``key = (0, fragment_idx)`` convention (see
    :func:`_diagonalization_matrix`).

    Based on Fig. 2 of `Motlagh et al, arXiv:2411.13669 <https://arxiv.org/abs/2411.13669>`__.
    Requires one :class:`~.Hadamard` and at most :math:`\lceil\log_2(N)\rceil - 1`
    :class:`~.CNOT` gates, where :math:`N` is the number of electronic states.

    ``fragment_idx`` may be a traced integer, so the circuit structure (whether any gate is
    applied, which wire is the control, which wires receive a CNOT) is expressed with
    ``cond``/``for_loop`` rather than Python-level branching.

    Args:
        fragment_idx (int): index of the position fragment. The circuit is the identity if
            ``fragment_idx == 0``.
        wires (WiresLike): electronic wires on which the fragment acts.
        inverse (bool): Apply the inverse gate sequence.
        num_fragments (int): total number of position fragments. The conditionals carry branch
            probability hints that assume ``fragment_idx`` to be uniformly distributed over
            ``range(num_fragments)``.
    """
    if num_fragments == 1:
        # Only have fragment_idx 0, which does not need a circuit.
        return
    n = len(wires)

    # Compute resource hints probabilities
    apply_anything_prob, cnot_prob = _diagonalize_probs(num_fragments, n)

    # ``key = (0, fragment_idx)``, so the bits that differ between ``key[0]`` and ``key[1]``
    # (see ``_diagonalization_support``) are exactly the bits of ``fragment_idx`` itself.
    shifts = np.arange(n - 1, -1, -1)
    if compiler.active() or capture.enabled():
        wires_arr = math.array(list(wires), like="jax")
        shifts = math.array(shifts, like="jax")
    else:
        wires_arr = list(wires)
    diff = (fragment_idx >> shifts) & 1
    any_diff = math.sum(diff) > 0
    # Largest wire index with a set bit == least-significant differing bit, since wire 0 holds
    # the most significant bit (matching ``qp.math.int_to_binary``).
    control_pos = math.max(math.where(diff > 0, math.arange(n), -1))
    control_wire = wires_arr[control_pos]

    def _cnots(start, stop, step):
        @for_loop(start, stop, step)
        def loop(w):
            @cond((diff[w] > 0) & (w != control_pos))
            @hint({"branch-prob": cnot_prob})
            def _maybe_cnot():
                CNOT(wires=[control_wire, wires_arr[w]])

            _maybe_cnot()

        loop()  # pylint: disable=no-value-for-parameter

    @cond(any_diff)
    @hint({"branch-prob": apply_anything_prob})
    def _apply():
        Hadamard(wires=[control_wire])
        _cnots(n - 1, -1, -1)

    @cond(any_diff)
    @hint({"branch-prob": apply_anything_prob})
    def _adjoint_apply():
        _cnots(0, n, 1)
        Hadamard(wires=[control_wire])

    if inverse:
        _adjoint_apply()
    else:
        _apply()


def _xor_diagonalization_resources(  # pylint: disable=unused-argument
    fragment_idx, wires, num_fragments, inverse
):
    """Upper bound on the gates of :func:`_diagonalize_vibronic_circuit`."""
    return {Hadamard(wires=Wire[1]): 1, CNOT(wires=Wire[2]): max(len(wires) - 1, 0)}


@subcircuit(
    dynamic_argnames=("fragment_idx",),
    static_argnames=("num_fragments", "inverse"),
    arg_specs={"wires": Wire[-1]},
)
@register_resources(_xor_diagonalization_resources, exact=False)
def _XorDiagonalization(fragment_idx, wires, num_fragments, inverse) -> None:
    """Diagonalize position fragment ``fragment_idx``, see :func:`_diagonalize_vibronic_circuit`."""
    _diagonalize_vibronic_circuit(fragment_idx, wires, num_fragments, inverse=inverse)


def _diagonalization_matrix(key, n_wires):
    """Dense matrix implemented by :func:`_diagonalize_vibronic_circuit` for ``key``.

    The matrix acts on ``2 ** n_wires`` basis states with wire ``0`` being the most
    significant qubit (matching :func:`pennylane.math.int_to_binary`).
    """
    dim = 2**n_wires
    if int(key[0]) == int(key[1]):
        return np.eye(dim)

    identity = np.eye(2)
    hadamard = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2.0)
    proj_0 = np.array([[1.0, 0.0], [0.0, 0.0]])
    proj_1 = np.array([[0.0, 0.0], [0.0, 1.0]])
    pauli_x = np.array([[0.0, 1.0], [1.0, 0.0]])

    def _embed(gate, wire):
        return reduce(np.kron, [gate if w == wire else identity for w in range(n_wires)])

    def _embed_cnot(control, target):
        term0 = reduce(np.kron, [proj_0 if w == control else identity for w in range(n_wires)])
        term1 = reduce(
            np.kron,
            [
                proj_1 if w == control else (pauli_x if w == target else identity)
                for w in range(n_wires)
            ],
        )
        return term0 + term1

    control, targets = _diagonalization_support(key, n_wires)
    matrix = _embed(hadamard, control)
    for target in targets:
        matrix = _embed_cnot(control, target) @ matrix
    return matrix


# ---------------------------------------------------------------------------
# ---------------------------- Arithmetic terms -----------------------------
# ---------------------------------------------------------------------------


def _half_signed_out_multiplier_resources(x_wires, y_wires, output_wires, work_wires):
    """Resources of the controlled add/subtract multiplication, controlled by ``y``."""
    return _caddsub_multiplication_resources(
        len(y_wires), len(x_wires), len(output_wires), len(work_wires), False, x_signed=True
    )


@subcircuit(
    wire_argnames=("x_wires", "y_wires", "output_wires", "work_wires"),
    arg_specs={name: Wire[-1] for name in ("x_wires", "y_wires", "output_wires", "work_wires")},
)
@register_resources(_half_signed_out_multiplier_resources)
def _HalfSignedOutMultiplier(x_wires, y_wires, output_wires, work_wires) -> None:
    r"""Out-of-place multiplier of an unsigned register ``x`` and a signed register ``y``.

    Computes :math:`|z\rangle \mapsto |(z + xy) \bmod 2^k\rangle` on ``output_wires``, where
    ``k = len(output_wires)``, ``x`` is an unsigned integer and ``y`` is a two's-complement
    signed integer. This is a specialized primitive used by :class:`~.TrotterVibronic`.

    The multiplication uses the controlled add/subtract decomposition of
    :class:`~.OutMultiplier`, with the bits of ``y`` controlling the add/subtract steps. Flipping
    the sign bit of ``y`` swaps the add and subtract branches of its step, which makes one of
    the correction steps of the unsigned multiplication obsolete. It requires
    ``len(output_wires) + 1`` work wires.
    """
    _caddsub_multiplication(
        y_wires, x_wires, output_wires, work_wires, output_wires_zeroed=False, x_signed=True
    )


def _square_and_multiply(square_wires, mult_wires):
    """Square a signed mode register into the cache register, multiply the square with the
    coefficient register into the phase-gradient register, and uncompute the square."""
    return change_op_basis(
        SignedOutSquare(**square_wires, output_wires_zeroed=True),
        OutMultiplier(**mult_wires),
        adjoint(SignedOutSquare(**square_wires, output_wires_zeroed=True)),
    )


# ---------------------------------------------------------------------------
# ------------------------- Coefficient preprocessing -----------------------
# ---------------------------------------------------------------------------


# pylint: disable-next=too-many-arguments
def _position_coefficients(matrix, constant, linear, quadratic, n_states, n_modes):
    """Diagonalize a single position fragment and extract its phase coefficients.

    Args:
        matrix (np.ndarray): dense ``(n_states, n_states)`` diagonalization matrix of the fragment.
        constant (TensorLike): dense ``(n_states, n_states)`` constant coefficients.
        linear (TensorLike): dense ``(n_states, n_states, n_modes)`` linear coefficients.
        quadratic (TensorLike): dense ``(n_states, n_states, n_modes, n_modes)`` quadratic
            coefficients.
        n_states (int): number of electronic states.
        n_modes (int): number of vibrational modes.

    Returns:
        tuple: ``(constant, linear, quadratic, bilinear)`` diagonalized coefficient tensors of
        shapes ``(n_states,)``, ``(n_modes, n_states)``, ``(n_modes, n_states)`` and
        ``(n_pairs, n_states)``, where ``n_pairs = n_modes * (n_modes - 1) / 2``.
    """
    matrix_t = matrix.T

    rotated_constant = matrix_t @ constant @ matrix
    constant_diag = math.stack([rotated_constant[a, a] for a in range(n_states)])

    linear_full = math.einsum("ba,bcz,cd->zad", matrix, linear, matrix)
    linear_diag = math.stack([linear_full[:, a, a] for a in range(n_states)], axis=1)

    sec_order = math.einsum("ba,bcyz,cd->yzad", matrix, quadratic, matrix)
    sec_order_diag = math.stack([sec_order[:, :, a, a] for a in range(n_states)], axis=2)
    quadratic_diag = math.stack([sec_order_diag[k, k] for k in range(n_modes)])

    rows, cols = np.triu_indices(n_modes, 1)
    if len(rows) > 0:
        bilinear = math.stack([sec_order_diag[int(r), int(c)] for r, c in zip(rows, cols)])
    else:
        bilinear = np.zeros((0, n_states))

    return constant_diag, linear_diag, quadratic_diag, bilinear


def _momentum_coefficients(kinetic):
    """Extract per-mode momentum coefficients from a dense kinetic fragment.

    Args:
        kinetic (TensorLike): dense ``(n_states, n_states, n_modes, n_modes)`` kinetic
            coefficients.

    Returns:
        TensorLike: momentum coefficients of shape ``(n_modes,)``.
    """
    # The kinetic fragment is electronic-diagonal and mode-diagonal, so the per-mode momentum
    # coefficients are the diagonal of its ``(n_modes, n_modes)`` block for electronic state 0.
    return math.diag(kinetic[0, 0])


def _preprocess_data(time, hamiltonian, n_elec, n_states, n_modes):
    """Diagonalize all position fragments and scale their coefficients by the time step.

    Returns the tuple ``(constant, linear, quadratic, bilinear)`` of coefficient tensors stacked
    over the position fragments and scaled by ``time / 2`` (the first-order time step of the
    symmetric second-order Trotter step). Fragment ``i`` is diagonalized with the ``(0, i)`` key.
    """
    first_order_time_step = time / 2
    constant_dense = hamiltonian.constant
    linear_dense = hamiltonian.linear
    quadratic_dense = hamiltonian.quadratic
    num_fragments = hamiltonian.num_fragments

    all_constant, all_linear, all_quadratic, all_bilinear = [], [], [], []
    for i in range(num_fragments):
        matrix = _diagonalization_matrix((0, i), n_elec)[:n_states, :n_states]
        constant, linear, quadratic, bilinear = _position_coefficients(
            matrix,
            constant_dense[i],
            linear_dense[i],
            quadratic_dense[i],
            n_states,
            n_modes,
        )
        all_constant.append(constant * first_order_time_step)
        all_linear.append(linear * first_order_time_step)
        all_quadratic.append(quadratic * first_order_time_step)
        all_bilinear.append(bilinear * first_order_time_step)

    all_constant = math.stack(all_constant)
    all_linear = math.stack(all_linear)
    all_quadratic = math.stack(all_quadratic)
    all_bilinear = math.stack(all_bilinear)

    return all_constant, all_linear, all_quadratic, all_bilinear


def _applied_fraction(coeffs):
    """Fraction of the terms, each given by a coefficient vector along the last axis of
    ``coeffs``, that are applied rather than skipped for vanishing coefficients.

    The tolerance must match the ``math.allclose(..., 0.0)`` skip conditions of the Trotter step.
    """
    applied = ~np.isclose(coeffs, 0.0).all(axis=-1)
    return float(np.mean(applied)) if applied.size else None


def _branch_probs(hamiltonian, evolution_time, num_trotter_steps):
    """Probabilities for the terms of a Trotter step to be applied rather than skipped for
    vanishing coefficients, see the ``branch_probs`` argument of :class:`~.TrotterVibronic`.

    The coefficients are scaled by the time steps as in :func:`_trotter_step_second_order`,
    because the skip conditions compare the scaled coefficients against a fixed tolerance.

    Returns ``None`` if the Hamiltonian data or the evolution time are not concrete, or if the
    Hamiltonian has more position fragments than the XOR scheme on the electronic register allows.
    """
    data = (evolution_time, *hamiltonian.tensors)
    if any(math.is_tracer(t) or isinstance(t, AbstractArray) for t in data):
        return None
    n_states, n_modes = hamiltonian.num_states, hamiltonian.num_modes
    n_elec = math.ceil_log2(n_states)
    if hamiltonian.num_fragments > 2**n_elec:
        return None
    # Compute on NumPy copies: within an active JAX trace, e.g., while capturing a circuit, JAX
    # operations return tracers even for concrete inputs.
    hamiltonian = VibronicHamiltonian(*(math.toarray(t) for t in hamiltonian.tensors))
    time_step = float(evolution_time) / num_trotter_steps
    coeffs = _preprocess_data(time_step, hamiltonian, n_elec, n_states, n_modes)
    kinetic = (_momentum_coefficients(hamiltonian.kinetic) * time_step)[:, None]
    return {term: _applied_fraction(c) for term, c in zip(_BRANCH_TERMS, (*coeffs, kinetic))}


# ---------------------------------------------------------------------------
# ------------------------------ Data loading -------------------------------
# ---------------------------------------------------------------------------


def _load_coefficients(coefficients, precision, prev_bitstrings, qrom_wires):
    """Load ``coefficients`` into the data-loading register via a differential :class:`~.QROM`.

    The coefficients are converted into ``precision``-bit strings, XOR-ed with the currently
    loaded ``prev_bitstrings`` reference point, and loaded with a :class:`~.QROM`. The newly
    loaded bit strings are returned so that they can be used as the reference point for the next
    data-loading step.

    The coefficients are negated before encoding: adding an integer into the standard
    phase-gradient state :math:`|\\nabla n\\rangle` imprints :math:`e^{+2\\pi i m/2^b}`, so the
    negation is what turns the accumulated phase into :math:`e^{-i\\theta}` (i.e. :math:`e^{-iHt}`).
    """
    new_bitstrings = math.binary_decimals(-coefficients, precision, unit=2 * np.pi)
    change_bitstrings = (prev_bitstrings + new_bitstrings) % 2
    QROM(change_bitstrings, **qrom_wires)
    return new_bitstrings


def _mode_registers(vib_wires, n_modes):
    """Reshape the flat ``vib_wires`` into per-mode registers for dynamic-index access."""
    if compiler.active() or capture.enabled():
        return math.array(list(vib_wires), like="jax").reshape(n_modes, -1)
    return np.array(list(vib_wires)).reshape(n_modes, -1)


def _extract_registers(registers, mode_registers, term, *mode_ids):
    r"""Extract the wire registers required for a specific term of the Trotter step.

    See :class:`~.TrotterVibronic` for the meaning of the individual registers. ``term`` is one
    of ``"constant"``, ``"linear"``, ``"quadratic"``, ``"bilinear"`` or ``"QROM"``, and
    ``mode_ids`` are the indices of the mode(s) involved in the term.
    """
    if term == "quadratic":
        (k,) = mode_ids
        square_wires = {"output_wires": "cache", "work_wires": "work"}
        square_wires = {new: registers[old] for new, old in square_wires.items()}
        square_wires["x_wires"] = mode_registers[k]
        # The cache contains 2k wires, we just need 2k-1 here
        square_wires["output_wires"] = square_wires["output_wires"][1:]
        mult_wires = {
            "x_wires": "cache",
            "y_wires": "coefficients",
            "output_wires": "phase_gradient",
            "work_wires": "work",
        }
        mult_wires = {new: registers[old] for new, old in mult_wires.items()}
        # The cache contains 2k wires, we just need 2k-1 here, see above
        mult_wires["x_wires"] = mult_wires["x_wires"][1:]
        return square_wires, mult_wires

    if term == "bilinear":
        k, ell = mode_ids
        mode_mult_wires = {
            "output_wires": "cache",
            "work_wires": "work",
        }
        mode_mult_wires = {new: registers[old] for new, old in mode_mult_wires.items()}
        mode_mult_wires["x_wires"] = mode_registers[k]
        mode_mult_wires["y_wires"] = mode_registers[ell]
        # The signed register for _HalfSignedOutMultiplier must be the _second_ input
        coeff_mult_wires = {
            "x_wires": "coefficients",
            "y_wires": "cache",
            "output_wires": "phase_gradient",
            "work_wires": "work",
        }
        coeff_mult_wires = {new: registers[old] for new, old in coeff_mult_wires.items()}
        return mode_mult_wires, coeff_mult_wires

    if term == "QROM":
        reg = {"control_wires": "electronic", "target_wires": "coefficients", "work_wires": "work"}
        qrom_wires = {new: registers[old] for new, old in reg.items()}
        # Fix lambda=1
        qrom_wires["work_wires"] = qrom_wires["work_wires"][: len(qrom_wires["control_wires"]) - 1]
        return qrom_wires

    if term == "linear":
        (k,) = mode_ids
        # The signed register for _HalfSignedOutMultiplier must be the _second_ input
        reg = {
            "x_wires": "coefficients",
            "output_wires": "phase_gradient",
            "work_wires": "work",
        }
        mult_wires = {new: registers[old] for new, old in reg.items()}
        mult_wires["y_wires"] = mode_registers[k]
        return mult_wires

    if term == "constant":
        reg = {"x_wires": "coefficients", "y_wires": "phase_gradient", "work_wires": "work"}
    return {new: registers[old] for new, old in reg.items()}


# ---------------------------------------------------------------------------
# ---------------------------- Kinetic fragment -----------------------------
# ---------------------------------------------------------------------------

_FRAGMENT_WIRE_ARGNAMES = (
    "vib_wires",
    "coefficient_wires",
    "phase_gradient_wires",
    "cache_wires",
    "work_wires",
)


def _vibronic_kinetic_fragment_resources(  # pylint: disable=too-many-arguments,unused-argument
    coefficients,
    vib_wires,
    coefficient_wires,
    phase_gradient_wires,
    cache_wires,
    work_wires,
    aqft_order,
    branch_probs,
):
    """Gate counts for one visit of the kinetic fragment, with the terms weighted by
    ``branch_probs`` and rounded up."""
    n_modes = math.shape(coefficients)[0]
    b = len(coefficient_wires)
    k = len(vib_wires) // n_modes
    num_kinetic = _num_applied_terms(branch_probs, "kinetic", n_modes)
    aqft = AQFT(order=aqft_order, wires=Wire[k])
    multi_x = MultiX(np.zeros(b, dtype=bool), wires=Wire[b])
    phase = _change_op_basis_abstract(
        multi_x, _square_and_multiply_rep(k, b, len(work_wires)), multi_x
    )
    return {_change_op_basis_abstract(aqft, phase, adjoint(aqft)): num_kinetic}


@subcircuit(
    dynamic_argnames=("coefficients",),
    wire_argnames=_FRAGMENT_WIRE_ARGNAMES,
    static_argnames=("aqft_order", "branch_probs"),
    arg_specs={"coefficients": Float[-1], **{name: Wire[-1] for name in _FRAGMENT_WIRE_ARGNAMES}},
)
@register_resources(_vibronic_kinetic_fragment_resources, exact=False)
def _VibronicKineticFragment(  # pylint: disable=too-many-arguments
    coefficients,
    vib_wires,
    coefficient_wires,
    phase_gradient_wires,
    cache_wires,
    work_wires,
    aqft_order,
    branch_probs,
) -> None:
    """Evolve under the kinetic fragment, with ``coefficients`` the per-mode momentum
    coefficients :math:`t_r` scaled by the time step. See :class:`~.TrotterVibronic`."""
    branch_probs = dict(branch_probs or ())
    n_modes = math.shape(coefficients)[0]
    mode_registers = _mode_registers(vib_wires, n_modes)
    registers = {
        "cache": cache_wires,
        "coefficients": coefficient_wires,
        "phase_gradient": phase_gradient_wires,
        "work": work_wires,
    }
    precision = len(coefficient_wires)

    @for_loop(n_modes)
    def kinetic_terms(k):
        _coeffs = coefficients[k]

        def skip_fn():
            """Do nothing."""

        @hint({"branch-prob": branch_probs.get("kinetic")})
        def actual_fn():
            square_wires, mult_wires = _extract_registers(registers, mode_registers, "quadratic", k)
            # Negated for the same phase-gradient sign convention as ``_load_coefficients``.
            bitstring = math.binary_decimals(-_coeffs, precision, unit=2 * np.pi)
            change_op_basis(
                AQFT(order=aqft_order, wires=mode_registers[k]),
                # ``MultiX`` is self-adjoint, so the unload is the same call.
                change_op_basis(
                    MultiX(bitstring, registers["coefficients"]),
                    _square_and_multiply(square_wires, mult_wires),
                    MultiX(bitstring, registers["coefficients"]),
                ),
                adjoint(AQFT(order=aqft_order, wires=mode_registers[k])),
            )

        cond(math.allclose(_coeffs, 0.0), skip_fn, actual_fn)()

    kinetic_terms()  # pylint: disable=no-value-for-parameter


# ---------------------------------------------------------------------------
# ---------------------------- Position fragment ----------------------------
# ---------------------------------------------------------------------------


def _vibronic_position_fragment_resources(  # pylint: disable=too-many-arguments,unused-argument
    coefficients,
    electronic_wires,
    vib_wires,
    coefficient_wires,
    phase_gradient_wires,
    cache_wires,
    work_wires,
    branch_probs,
):
    """Gate counts for one visit of a position fragment in its electronic eigenbasis, with the
    terms weighted by ``branch_probs`` and rounded up."""
    _, linear, _, bilinear = coefficients
    n_modes, n_states = linear.shape
    num_pairs = 0 if bilinear is None else bilinear.shape[0]
    n_elec = len(electronic_wires)
    b = len(coefficient_wires)
    k = len(vib_wires) // n_modes
    n_work = len(work_wires)

    num_constant = _num_applied_terms(branch_probs, "constant", 1)
    num_linear = _num_applied_terms(branch_probs, "linear", n_modes)
    num_quadratic = _num_applied_terms(branch_probs, "quadratic", n_modes)
    num_bilinear = _num_applied_terms(branch_probs, "bilinear", num_pairs)

    # Data loading (QROM) and the arithmetic primitives, sized to match ``_extract_registers``.
    # ``Wire[size]`` builds an abstract wire register of the given size; only the sizes matter
    # for resource counting, so registers of the same operator need not be kept disjoint.
    qrom = QROM(
        np.zeros((n_states, b), dtype=int),
        control_wires=Wire[n_elec],
        target_wires=Wire[b],
        work_wires=Wire[max(n_elec - 1, 0)],
    )
    semi_adder = SemiAdder(x_wires=Wire[b], y_wires=Wire[b], work_wires=Wire[n_work])

    # The half-signed multipliers are controlled by the ``k``-wire mode register (linear terms)
    # or the ``2k``-wire cache register (bilinear terms).
    half_signed_linear, half_signed_bilinear = (
        _HalfSignedOutMultiplier(
            x_wires=Wire[b], y_wires=Wire[m], output_wires=Wire[b], work_wires=Wire[n_work]
        )
        for m in (k, 2 * k)
    )
    signed_out_mult = SignedOutMultiplier(
        x_wires=Wire[k],
        y_wires=Wire[k],
        output_wires=Wire[2 * k],
        work_wires=Wire[n_work],
        output_wires_zeroed=True,
    )
    bilinear_term = _change_op_basis_abstract(
        signed_out_mult, half_signed_bilinear, adjoint(signed_out_mult)
    )

    return {
        # Each applied constant/linear/quadratic/bilinear term loads its coefficients, plus the
        # final unload
        qrom: num_constant + num_linear + num_quadratic + num_bilinear + 1,
        semi_adder: num_constant,
        half_signed_linear: num_linear,
        _square_and_multiply_rep(k, b, n_work): num_quadratic,
        bilinear_term: num_bilinear,
    }


@subcircuit(
    hybrid_argnames=("coefficients",),
    wire_argnames=("electronic_wires", *_FRAGMENT_WIRE_ARGNAMES),
    static_argnames=("branch_probs",),
    arg_specs={name: Wire[-1] for name in ("electronic_wires", *_FRAGMENT_WIRE_ARGNAMES)},
)
@register_resources(_vibronic_position_fragment_resources, exact=False)
def _VibronicPositionFragment(  # pylint: disable=too-many-arguments
    coefficients,
    electronic_wires,
    vib_wires,
    coefficient_wires,
    phase_gradient_wires,
    cache_wires,
    work_wires,
    branch_probs,
) -> None:
    r"""Evolve under the diagonal generator :math:`D_i(Q)` of a position fragment in its electronic
    eigenbasis. ``coefficients`` is the tuple ``(constant, linear, quadratic, bilinear)`` of the
    fragment's diagonalized coefficients scaled by the time step, of shapes ``(N,)``, ``(M, N)``,
    ``(M, N)`` and ``(M(M-1)/2, N)``, with ``bilinear=None`` if there are no mode pairs
    (``M < 2``). See :class:`~.TrotterVibronic`."""
    # pylint: disable=no-value-for-parameter
    branch_probs = dict(branch_probs or ())
    const_coeffs, linear_coeffs, quadratic_coeffs, bilinear_coeffs = coefficients
    n_modes, n_states = math.shape(linear_coeffs)
    mode_registers = _mode_registers(vib_wires, n_modes)
    registers = {
        "electronic": electronic_wires,
        "cache": cache_wires,
        "coefficients": coefficient_wires,
        "phase_gradient": phase_gradient_wires,
        "work": work_wires,
    }
    precision = len(coefficient_wires)
    bilinear_indices = np.array(np.triu_indices(n_modes, 1))
    if compiler.active() or capture.enabled():
        bilinear_indices = math.array(bilinear_indices, like="jax")
    qrom_wires = _extract_registers(registers, mode_registers, "QROM")

    def constant_term(prev_bitstrings):
        def skip_fn():
            return prev_bitstrings

        @hint({"branch-prob": branch_probs.get("constant")})
        def actual_fn():
            new_bitstrings = _load_coefficients(
                const_coeffs, precision, prev_bitstrings, qrom_wires
            )
            SemiAdder(**_extract_registers(registers, mode_registers, "constant"))
            return new_bitstrings

        return cond(math.allclose(const_coeffs, 0.0), skip_fn, actual_fn)()

    @for_loop(n_modes)
    def linear_terms(k, prev_bitstrings):
        _coeffs = linear_coeffs[k]

        def skip_fn():
            return prev_bitstrings

        @hint({"branch-prob": branch_probs.get("linear")})
        def actual_fn():
            new_bitstrings = _load_coefficients(_coeffs, precision, prev_bitstrings, qrom_wires)
            _HalfSignedOutMultiplier(**_extract_registers(registers, mode_registers, "linear", k))
            return new_bitstrings

        return cond(math.allclose(_coeffs, 0.0), skip_fn, actual_fn)()

    @for_loop(n_modes)
    def quadratic_terms(k, prev_bitstrings):
        _coeffs = quadratic_coeffs[k]

        def skip_fn():
            return prev_bitstrings

        @hint({"branch-prob": branch_probs.get("quadratic")})
        def actual_fn():
            new_bitstrings = _load_coefficients(_coeffs, precision, prev_bitstrings, qrom_wires)
            _square_and_multiply(*_extract_registers(registers, mode_registers, "quadratic", k))
            return new_bitstrings

        return cond(math.allclose(_coeffs, 0.0), skip_fn, actual_fn)()

    @for_loop(bilinear_indices.shape[1])
    def bilinear_terms(k, prev_bitstrings):
        _coeffs = bilinear_coeffs[k]
        ids = bilinear_indices[:, k]

        def skip_fn():
            return prev_bitstrings

        @hint({"branch-prob": branch_probs.get("bilinear")})
        def actual_fn():
            mode_mult_wires, coeff_mult_wires = _extract_registers(
                registers, mode_registers, "bilinear", *ids
            )
            new_bitstrings = _load_coefficients(_coeffs, precision, prev_bitstrings, qrom_wires)
            change_op_basis(
                SignedOutMultiplier(**mode_mult_wires, output_wires_zeroed=True),
                _HalfSignedOutMultiplier(**coeff_mult_wires),
                adjoint(SignedOutMultiplier(**mode_mult_wires, output_wires_zeroed=True)),
            )
            return new_bitstrings

        return cond(math.allclose(_coeffs, 0.0), skip_fn, actual_fn)()

    prev_bitstrings = np.zeros((n_states, precision), dtype=int)
    prev_bitstrings = constant_term(prev_bitstrings)
    prev_bitstrings = linear_terms(prev_bitstrings)
    prev_bitstrings = quadratic_terms(prev_bitstrings)
    if bilinear_coeffs is not None:
        prev_bitstrings = bilinear_terms(prev_bitstrings)

    # Finish up the coefficients register by unloading the last loaded coefficients
    QROM(prev_bitstrings, **qrom_wires)


# ---------------------------------------------------------------------------
# ------------------------------ Trotter step -------------------------------
# ---------------------------------------------------------------------------


def _trotter_step_second_order(  # pylint: disable=too-many-arguments
    time, hamiltonian, registers, vib_wires, aqft_order, n_states, n_modes, n_elec, branch_probs
):
    r"""Emit a single symmetric second-order Trotter step.

    The (first-Trotter-order) kinetic evolution is placed in the middle, wrapped by the
    second-Trotter-order position-fragment evolutions (forward, then backward). Each position
    fragment is a ``change_op_basis`` sandwich of a :func:`_VibronicPositionFragment` between the
    electronic diagonalizations (:func:`_XorDiagonalization`), and the kinetic fragment is a
    :func:`_VibronicKineticFragment`. The fragment loop is a ``for_loop``, so ``fragment_idx``
    may be a traced value.

    ``branch_probs`` holds the ``branch-prob`` hints for applying each term, see
    :class:`~.TrotterVibronic`.
    """
    all_coeffs = _preprocess_data(time, hamiltonian, n_elec, n_states, n_modes)
    if compiler.active() or capture.enabled():
        all_coeffs = tuple(math.array(c, like="jax") for c in all_coeffs)
    num_fragments = hamiltonian.num_fragments
    electronic = registers["electronic"]
    fragment_wires = {
        "vib_wires": vib_wires,
        "coefficient_wires": registers["coefficients"],
        "phase_gradient_wires": registers["phase_gradient"],
        "cache_wires": registers["cache"],
        "work_wires": registers["work"],
    }

    def position_fragment(i):
        coefficients = tuple(c[i] for c in all_coeffs)
        if n_modes < 2:
            # Zero-size arrays can't be abstract operator arguments
            coefficients = (*coefficients[:3], None)
        change_op_basis(
            _XorDiagonalization(i, electronic, num_fragments=num_fragments, inverse=True),
            _VibronicPositionFragment(
                coefficients,
                electronic_wires=electronic,
                **fragment_wires,
                branch_probs=branch_probs,
            ),
            _XorDiagonalization(i, electronic, num_fragments=num_fragments, inverse=False),
        )

    for_loop(num_fragments)(position_fragment)()
    # use ``time``, not ``first_order_time_step`` because the kinetic fragment is the
    # middle one in second-order Trotter, so the two neighbouring first-order steps merge.
    _VibronicKineticFragment(
        _momentum_coefficients(hamiltonian.kinetic) * time,
        **fragment_wires,
        aqft_order=aqft_order,
        branch_probs=branch_probs,
    )
    for_loop(num_fragments - 1, -1, -1)(position_fragment)()


def _run_trotter_vibronic(  # pylint: disable=too-many-arguments
    evolution_time,
    num_trotter_steps,
    hamiltonian,
    registers,
    vib_wires,
    aqft_order,
    n_states,
    n_modes,
    n_elec,
    branch_probs,
):
    """Emit ``num_trotter_steps`` symmetric second-order Trotter steps."""
    trotter_time_step = evolution_time / num_trotter_steps

    def _step(_step_idx, hamiltonian):
        # Carry ``hamiltonian`` through the loop for valid traced loop-body inputs.
        _trotter_step_second_order(
            trotter_time_step,
            hamiltonian,
            registers,
            vib_wires,
            aqft_order,
            n_states,
            n_modes,
            n_elec,
            branch_probs,
        )
        return hamiltonian

    for_loop(num_trotter_steps)(_step)(hamiltonian)


# ---------------------------------------------------------------------------
# ------------------------------ Validation ---------------------------------
# ---------------------------------------------------------------------------


def _wires_are_concrete(wires):
    """Whether a wire register is concrete (i.e. its labels are known, not abstract/traced)."""
    if isinstance(wires, AbstractWires):
        return False
    return not any(math.is_tracer(w) for w in Wires(wires))


def _validate_hamiltonian(hamiltonian):
    """Validate the vibronic Hamiltonian against ``TrotterVibronic``'s own requirements.

    The tensor ranks and the consistency of the shared ``F``/``N``/``M`` dimensions are already
    enforced by :class:`pennylane.VibronicHamiltonian`; only the extra constraint this template imposes on
    top of that shape family is checked here.
    """
    if not isinstance(hamiltonian, VibronicHamiltonian):
        raise ValueError(
            "TrotterVibronic expects a VibronicHamiltonian for the hamiltonian argument. Got "
            f"{type(hamiltonian)}."
        )
    # The electronic diagonalization (see ``_diagonalization_matrix``) embeds each fragment's
    # 2x2 Clifford circuit into a ``2 ** n``-dimensional matrix and then slices it down to
    # ``n_states``. That slice is only guaranteed to stay orthogonal (i.e. a valid change of
    # basis) when it spans the full space, i.e. when ``n_states`` is itself a power of 2.
    # ``num_states`` is ``None`` when no tensor pins that axis (an abstract Hamiltonian declared
    # with a ``-1`` electronic axis), in which case there is nothing to check.
    n_states = hamiltonian.num_states
    if n_states is not None and n_states & (n_states - 1) != 0:
        raise ValueError(
            f"`hamiltonian` implies {n_states} electronic states, but TrotterVibronic currently "
            "only supports a number of electronic states that is a power of 2."
        )


def _validate_registers(registers, mode_registers, n_modes, n_states):
    """Light validation of the wire register sizes. See :class:`~.TrotterVibronic`."""
    b = len(registers["coefficients"])
    k = len(mode_registers[0])
    n = math.ceil_log2(n_states)
    needed_work_wires = _required_work_size(n, k, b)

    if len(registers["electronic"]) != n:
        raise ValueError(
            f"Expected {n} qubits for {n_states} electronic states, but got "
            f"{len(registers['electronic'])}."
        )
    if len(registers["cache"]) != 2 * k:
        raise ValueError(
            f"Expected exactly {2 * k} cache qubits for {k} qubits per vibrational mode, "
            f"but got {len(registers['cache'])}."
        )
    if len(registers["phase_gradient"]) < b:
        raise ValueError(
            "Expected the phase-gradient register to have at least as many qubits as the "
            f"coefficients register ({b} qubits), but got {len(registers['phase_gradient'])}."
        )
    if len(registers["work"]) < needed_work_wires:
        raise ValueError(
            f"Expected at least {needed_work_wires} work qubits, but got {len(registers['work'])}."
        )
    vibr_sizes = [len(mode_registers[i]) for i in range(n_modes)]
    if any(size != vibr_sizes[0] for size in vibr_sizes[1:]):
        raise ValueError(
            f"Expected all vibrational mode registers to have the same size, but got {vibr_sizes}."
        )
