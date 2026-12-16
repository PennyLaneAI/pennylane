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
"""Contains the ``TrotterCGF`` template for Christiansen Greedy Fragmentation Hamiltonians."""

from pennylane2.core.operator import Operator2
from pennylane2.numeric_hamiltonians import CGFHamiltonian
from pennylane2.typing import (
    AbstractArray,
    AbstractWires,
)
from pennylane2.wires import WiresLike


class TrotterCGF(Operator2):
    r"""Second-order Trotter time evolution for a Christiansen Greedy Fragmentation (CGF) Hamiltonian.

    This template realizes :math:`U \approx e^{-iHt}` for a vibrational Hamiltonian in the
    Christiansen Greedy Fragmentation (CGF) form (see `arXiv:2508.11865, Sec. III C
    <https://arxiv.org/abs/2508.11865>`__),

    .. math::

        H = C + \sum_{l,p} \epsilon_{lp}\, \tilde{n}^{(0)}_{lp}
            + \sum_{\nu=1}^{L} \sum_{l>m} \sum_{p,q} \lambda^{(\nu)}_{lmpq}\,
                \tilde{n}^{(\nu)}_{lp} \tilde{n}^{(\nu)}_{mq} .

    .. seealso:: :class:`pennylane2.CGFHamiltonian`

    Args:
        evolution_time (float): Total evolution time ``t``.
        num_trotter_steps (int): Number of second-order Trotter steps.
        hamiltonian (:class:`pennylane2.CGFHamiltonian`): A :class:`pennylane2.CGFHamiltonian`
            instance whose arguments are ``nuc_constant``,
            ``core_tensors``, and ``leaf_tensors``. The expected shapes are
            ``core_tensors: (L+1, M, M, N, N)`` and ``leaf_tensors: (L+1, M, N, N)``,
            where ``M`` is the number of modes, ``N`` is the number of modals per mode,
            and ``L`` is the number of two-body fragments. See the documentation for
            :class:`pennylane2.CGFHamiltonian` for more information.
        wires (Wires): The system wires. CGF expects ``M*N`` wires arranged mode-major:
            wire ``l*N + p`` corresponds to modal ``p`` of mode ``l`` (unary/SBE layout).
        double_phase (bool): Only affects a single-control decomposition. If ``False`` (default),
            :func:`~pennylane2.ctrl` produces a genuine controlled unitary
            :math:`\text{diag}(1, U)` where :math:`U = e^{-iHt}` is the Trotter evolution.
            If ``True``, it produces :math:`\text{diag}(U, U^\dagger)` instead, leading to the
            double phase trick for Hadamard test circuits (see `Fig. 6 <https://arxiv.org/abs/2506.15784>`__ and Usage Details below).

    **Example**

    Let us create mock :class:`pennylane2.CGFHamiltonian` data with the correct tensor shapes and real
    orthogonal leaves.

    .. code-block:: python

        import pennylane2 as qp
        import numpy as np

        rng = np.random.default_rng(42)
        L, M, N = 1, 2, 3  # two-body fragments, modes, modals

        def random_orthogonal(dim):
            q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
            return q * np.sign(np.diag(r))

        hamiltonian = qp.CGFHamiltonian(
            core_tensors = rng.standard_normal((L + 1, M, M, N, N)),
            leaf_tensors = np.stack(
                [np.stack([random_orthogonal(N) for _ in range(M)]) for _ in range(L + 1)]
            ),
            nuc_constant = 0.5,
        )

    With this, we can set up a Hadamard test circuit, consisting of a :class:`~.Hadamard`
    gate and a controlled Trotter evolution obtained via :func:`~pennylane2.ctrl`.

    .. code-block:: python

        registers = qp.registers({"hadamard": 1, "system": M * N})
        gate_set = {"Hadamard", "BasisRotation", "CRZ", "C(IsingZZ)", "CNOT", "PhaseShift", "GlobalPhase"}

        @qp.qjit
        @qp.decompose(gate_set=gate_set)
        @qp.qnode(qp.device("lightning.qubit", wires=1 + M * N))
        def trotter_circuit():
            qp.H(registers["hadamard"])

            qp.ctrl(
                qp.TrotterCGF(
                    evolution_time=1.0, num_trotter_steps=10, hamiltonian=hamiltonian,
                    wires=registers["system"],
                ),
                control=registers["hadamard"],
            )

            return qp.expval(qp.X(registers["hadamard"]))

    We can now run this circuit consisting of just ``10`` Trotter steps.

    >>> trotter_circuit()
    Array(0.99599768, dtype=float64)

    Or check the quantum resources required for this task. Because the (default) controlled
    decomposition is a genuine controlled unitary, each diagonal rotation is individually
    controlled via :class:`~.CRZ` and ``ctrl(IsingZZ(...))``. Note that the order of the keys in
    the ``quantum_operations`` dictionary is not guaranteed, so we sort it before printing:

    >>> specs = qp.track(trotter_circuit)()[1]["resources"].quantum_operations
    >>> dict(sorted(specs.items()))
    {'C(IsingZZ)': 99, 'CRZ': 60, 'Hadamard': 1, 'PhaseShift': 1, 'SingleExcitation': 132}

    The :class:`~.SingleExcitation` gates are due to :class:`~.BasisRotation` decomposing into
    :class:`~.PhaseShift` and :class:`~.SingleExcitation` on ``lightning.qubit``.

    .. details::
        :title: Available decompositions

        .. decomposition-table:: qp.TrotterCGF
            :stacked:
            :symbols: :math:`M` modes with :math:`N` modals each, :math:`L` two-body fragments and
                :math:`n` = ``num_trotter_steps``
            :example: the Hamiltonian above, :math:`M=2`, :math:`N=3`, :math:`L=1`, :math:`n=1`. Note that all expressions below assume :math:`n \gt 0`

            .. decomposition-rule:: compressed_factorized_steps
                :image: /_static/decomposition_thumbnails/trotter_cgf_second_order.svg
                :where: the counts are upper bounds, as basis rotations that are the identity are
                    skipped

                :class:`~.BasisRotation` on :math:`N` wires | :math:`M(2(L-1)n + 2)` | 4
                complex-valued :class:`~.BasisRotation` on :math:`N` wires | :math:`Mn` | 2
                :class:`~.IsingZZ` | :math:`((2L-1)n + 1)\, \frac{M(M-1)}{2} N^2` | 18
                :class:`~.GlobalPhase` | :math:`1` | 1

            .. decomposition-rule:: controlled_compressed_factorized_steps
                :image: /_static/decomposition_thumbnails/trotter_cgf_controlled.svg
                :region: controlled
                :requires: one control wire and ``double_phase=False``
                :where: :math:`B = (2L-1)n + 1` two-body blocks. A control value of
                    :math:`0` adds two :class:`~.PauliX` gates. The counts are upper bounds,
                    as basis rotations that are the identity are skipped

                :class:`~.BasisRotation` on :math:`N` wires | :math:`M(2Ln + 2)` | 8
                :class:`~.IsingZZ` with one control | :math:`B\, \frac{M(M-1)}{2} N^2` | 18
                :class:`~.CRZ` | :math:`nMN` | 6
                :class:`~.PhaseShift` | :math:`1` | 1

            .. decomposition-rule:: controlled_compressed_factorized_steps
                :image: /_static/decomposition_thumbnails/trotter_cgf_controlled_double_phase.svg
                :region: controlled
                :requires: one control wire and ``double_phase=True``
                :where: :math:`B = (2L-1)n + 1` two-body blocks. A control value of
                    :math:`0` adds two :class:`~.PauliX` gates. The counts are upper bounds,
                    as basis rotations that are the identity are skipped

                :class:`~.BasisRotation` on :math:`N` wires | :math:`M(2(L-1)n + 2)` | 4
                complex-valued :class:`~.BasisRotation` on :math:`N` wires | :math:`Mn` | 2
                :class:`~.IsingZZ` | :math:`B\, \frac{M(M-1)}{2} N^2` | 18
                :class:`~.CNOT` | :math:`BM(M-1)N + 2nM\lceil N/2\rceil` | 20
                :class:`~.CY` | :math:`2nM\lfloor N/2\rfloor` | 4
                :class:`~.RZ` | :math:`1` | 1
                :class:`~.GlobalPhase` | :math:`1` | 1

    .. details ::
        :title: Usage Details

        Controlling this operator with :func:`~pennylane2.ctrl` produces by default a genuine
        controlled evolution :math:`\text{diag}(1, U)` (assuming a single control wire),
        where :math:`U = e^{-iHt}` is the Trotter evolution.

        With ``double_phase=True``, :func:`~pennylane2.ctrl` instead produces the double-phase
        Hadamard-test circuit of `Fig. 6 of arXiv:2506.15784 <https://arxiv.org/abs/2506.15784>`__,
        which realizes :math:`\text{diag}(U, U^\dagger)` (control-0 branch :math:`U = e^{-iHt}`,
        control-1 branch :math:`U^\dagger = e^{+iHt}`).

        In this decomposition, each two-body diagonal rotation block is sandwiched by ``CNOT``
        gates from the control wire (a ``ZZ`` coupling between the auxiliary qubit and the
        system). The one-body block instead is a complex-valued :class:`~.BasisRotation` per mode,
        sandwiched by ``CNOT`` and ``CY`` gates from the control wire, and the decomposition adds
        one overall :class:`~.GlobalPhase` (see Implementation Details).

        .. code-block::

            double_phase=True:

                c: ─╭●──────┤ ->        c: ─╭●────────╭●─┤
            wires: ─╰RZ(2ϕ)─┤       wires: ─╰X──RZ(ϕ)─╰X─┤

        This is not a true controlled operation, but can be used to reduce the cost in Hadamard test
        circuits instead of the controlled evolution.

    .. details ::
        :title: Implementation Details

        This section shows how the :class:`pennylane2.CGFHamiltonian` is turned into the concrete gate angles, making
        every numerical prefactor explicit. Throughout we use :math:`n_{lp} = (I - Z_{lp})/2`
        and the PennyLane conventions
        :math:`RZ(\theta) = e^{-i\theta Z/2}` and
        :math:`IsingZZ(\theta) = e^{-i\theta\, Z\otimes Z/2}`.

        Recall that we start from the Hamiltonian

        .. math::

            H = C + \sum_{l,p} \epsilon_{lp}\, \tilde{n}^{(0)}_{lp}
                + \sum_{\nu=1}^{L} \sum_{l>m} \sum_{p,q} \lambda^{(\nu)}_{lmpq}\,
                  \tilde{n}^{(\nu)}_{lp} \tilde{n}^{(\nu)}_{mq} ,

        **1. Fragment splitting and second-order Trotter**
        The Hamiltonian splits into :math:`L+1` fragments,
        :math:`H = C + H_0 + \sum_{\nu=1}^{L} H_\nu`, the one-body fragment :math:`H_0` and
        :math:`L` two-body fragments :math:`H_\nu`,

        .. math::

            H_0 = \sum_{l,p} \epsilon_{lp}\, \tilde{n}^{(0)}_{lp} ,
            \qquad
            H_\nu = \sum_{l>m} \sum_{p,q} \lambda^{(\nu)}_{lmpq}\,
                    \tilde{n}^{(\nu)}_{lp} \tilde{n}^{(\nu)}_{mq}
            \quad (\nu \ge 1) ,

        with :math:`\tilde{n}^{(\nu)}_{lp} = \mathcal{U}^{(\nu,l)\dagger} n_{lp} \mathcal{U}^{(\nu,l)}`
        and the scalar :math:`C =` ``nuc_constant`` (handled in step 5). With
        :math:`n =` ``num_trotter_steps`` and step duration :math:`\Delta t = t/n`, :math:`e^{-iHt}` is
        approximated by :math:`n` repetitions of the second-order (Strang) step

        .. math::

            S_2(\Delta t) = \Big(\prod_{\nu=1}^{L} e^{-i H_\nu \Delta t/2}\Big)\,
                            e^{-i H_0 \Delta t}\,
                            \Big(\prod_{\nu=L}^{1} e^{-i H_\nu \Delta t/2}\Big) ,

        which visits each two-body fragment *twice* per step (at the half-step duration
        ``first_order_time_step`` :math:`= \Delta t/2`) and the central one-body fragment *once* (at the
        full :math:`\Delta t`). The next steps derive :math:`e^{-i H_\nu \tau}` for a single fragment and
        duration :math:`\tau`. In the circuit, adjacent :math:`H_1` half evolutions at
        internal step boundaries are merged into one full-duration evolution.

        **2. Evolving a fragment**
        The fragments are obtained via Christiansen greedy fragmentation (see `arXiv:2508.11865
        <https://arxiv.org/abs/2508.11865>`__). Each fragment is diagonal in its own per-mode basis,
        :math:`H_\nu = \mathcal{U}^{(\nu)\dagger} D_\nu\, \mathcal{U}^{(\nu)}`, where
        :math:`\mathcal{U}^{(\nu)} = \prod_l \mathcal{U}^{(\nu,l)}` is the product of the per-mode
        rotations and :math:`D_\nu` is diagonal, so

        .. math::

            e^{-i H_\nu \tau} = \mathcal{U}^{(\nu)\dagger}\, e^{-i D_\nu \tau}\, \mathcal{U}^{(\nu)} .

        This is implemented as a per-mode :class:`~.BasisRotation` (one on each mode's modal register),
        the diagonal rotations for :math:`e^{-i D_\nu \tau}` (see steps 3-4 below), and the inverse
        rotations. The one-body and two-body leaves store their per-mode rotation with opposite
        conventions, so the emitted rotation is :class:`~.BasisRotation` ``(leaf_tensors[0][l])`` for
        the one-body fragment (eigenvectors on the columns) and :class:`~.BasisRotation`
        ``(leaf_tensors[nu][l].T)`` for a two-body fragment (orbitals on the rows). Consecutive
        fragment rotations telescope: at each fragment boundary the previous fragment's inverse
        rotation and the next fragment's rotation combine into a single per-mode
        :class:`~.BasisRotation`, so only one basis rotation is emitted per mode per boundary. The
        leaves are assumed real orthogonal. Each leaf is
        first normalized to determinant :math:`+1` (negating one orbital line, a no-op on
        :math:`\tilde{n}_{lp}`) so that no :class:`~.BasisRotation` needs a determinant-correcting
        phase flip.

        **3. One-body diagonal**
        The one-body generator is :math:`D_0 = \sum_{l,p} \epsilon_{lp}\, n_{lp}`, with
        :math:`\epsilon_{lp} =` ``core_tensors[0][l, l, p, p]``. Using :math:`n_{lp}=(I-Z_{lp})/2`,

        .. math::

            \epsilon_{lp}\, n_{lp} = \frac{\epsilon_{lp}}{2}\, I - \frac{\epsilon_{lp}}{2}\, Z_{lp} ,

        so the :math:`Z_{lp}` piece over duration :math:`\tau` is
        :math:`e^{+i(\epsilon_{lp}/2) Z_{lp} \tau} = RZ(-\epsilon_{lp} \tau)`. The one-body fragment is
        the central full :math:`\Delta t` term (visited once per step), so the emitted angle is
        :math:`-\epsilon_{lp} \Delta t = -2 \epsilon_{lp} \Delta t/2`, accumulating
        :math:`RZ(-\epsilon_{lp} t)` over the :math:`n` steps. The constant :math:`\epsilon_{lp}/2` is
        deferred to the global phase (step 5). We fuse this layer with the surrounding basis
        rotations (step 6) in the uncontrolled and the double-phase circuits, but not with genuine
        control.

        **4. Two-body diagonal**
        A two-body generator is :math:`D_\nu = \sum_{l>m}\sum_{p,q}\lambda_{lmpq}\, n_{lp} n_{mq}`, with
        :math:`\lambda_{lmpq} =` ``core_tensors[nu][l, m, p, q]``. Using :math:`n=(I-Z)/2`,

        .. math::

            \lambda_{lmpq}\, n_{lp} n_{mq} =
                \frac{\lambda_{lmpq}}{4}\left(I - Z_{lp} - Z_{mq} + Z_{lp} Z_{mq}\right) ,

        a constant :math:`\lambda_{lmpq}/4`, single-site terms
        :math:`-\tfrac{\lambda_{lmpq}}{4}(Z_{lp} + Z_{mq})`, and the two-site term
        :math:`\tfrac{\lambda_{lmpq}}{4} Z_{lp} Z_{mq}`. In the *regrouped* input the single-site terms
        are already absorbed into ``core_tensors[0]`` and the constants into the global phase, so each
        two-body layer implements only the two-site term

        .. math::

            e^{-i(\lambda_{lmpq}/4) Z_{lp} Z_{mq}\, \tau}
                = \text{IsingZZ} \left(\lambda_{lmpq} \tfrac{\tau}{2}\right).

        Each two-body fragment is visited twice per step at :math:`\tau = \Delta t/2`, so the emitted
        angle is :math:`\tfrac{1}{2}\,\lambda_{lmpq}\,(\Delta t/2)` (the ``0.5`` prefactor in the code),
        accumulating :math:`IsingZZ(\lambda_{lmpq}\, t/2)` over the :math:`n` steps.

        **5. Constant terms (global phase / energy shift)**
        The code applies a single :class:`~.GlobalPhase` with angle :math:`s\,t` (i.e. :math:`e^{-ist}`),
        with

        .. math::

            s = C + \frac{1}{2}\sum_{l,p} \epsilon_{lp} ,

        i.e. ``nuc_constant`` plus ``trace(trace(core_tensors[0]))/2`` for the one-body
        :math:`n = (I - Z)/2` identity part (step 3), which moves into the fused one-body block
        if present (step 6). Restricted to the one-excitation-per-mode
        (unary/SBE) subspace the circuit acts on, each two-body :class:`~.IsingZZ` also carries an
        :math:`I`-component, so the two-body layers add a further
        :math:`\tfrac{1}{4}\sum_{\nu}\sum_{l>m}\sum_{p,q}\lambda^{(\nu)}_{lmpq}` identity phase that
        :math:`s` does *not* include. Consequently :math:`C =` ``nuc_constant`` must already have this
        balance folded in,

        .. math::

            C = C_\text{phys} - \frac{1}{4} \sum_{\nu}\sum_{l>m}\sum_{p,q} \lambda^{(\nu)}_{lmpq} ,

        where :math:`C_\text{phys}` is the bare scalar constant of :math:`H`. This is the convention the
        CGF construction pipeline stores; note it differs from :class:`~.TrotterCDF`, whose energy shift
        computes the analogous two-body contribution internally so that its ``nuc_constant`` is the bare
        constant.

        **6. Fused one-body block**
        The one-body evolution sits between the two half evolutions of :math:`H_L`. Together with
        the basis rotations into and out of its frame, it is the per-mode single-particle rotation

        .. math::

            W_l = A_l\, \operatorname{diag}(e^{-i\epsilon_{lp} \Delta t})\, A_l^T,

        in the frame of :math:`H_L`, where :math:`A_l` is the merged rotation from the frame of
        :math:`H_L` into the frame of :math:`H_0` for mode :math:`l`. It includes the identity part
        :math:`\epsilon_{lp}/2` from step 3, which therefore is not part of the global phase. We
        implement :math:`W_l` with one complex-valued :class:`~.BasisRotation` per mode, i.e.,
        :math:`N(N-1)/2` :class:`~.SingleExcitation` and :math:`N(N+1)/2` :class:`~.PhaseShift`
        gates, instead of two basis rotations with :math:`N(N-1)/2` :class:`~.SingleExcitation`
        gates each and :math:`N` :class:`~.RZ` gates.

        For the double-phase circuit, we sandwich each basis rotation with the particle-hole
        transformation :math:`P = X_0 Y_1 X_2 Y_3 \cdots` on the mode register, controlled by the
        control wire (:class:`~.CNOT` and :class:`~.CY` gates). :math:`P` maps any basis rotation
        to its complex conjugate,

        .. math::

            P\, \mathcal{U}(u)\, P^\dagger = \det(u)\, \mathcal{U}(u^\ast),

        where the :math:`Y` gates take care of the Jordan-Wigner signs. As the leaves are real,
        :math:`W_l(\Delta t)^\ast = W_l(-\Delta t)`, so the control-1 branch runs the inverse
        one-body evolution, up to the phase
        :math:`\det W_l = e^{-i\sum_p \epsilon_{lp}\Delta t}` per mode. We compensate this phase
        with the :class:`~.RZ` on the control wire and a :class:`~.GlobalPhase`.
    """

    dynamic_argnames = ("evolution_time",)
    hybrid_argnames = ("hamiltonian",)
    # `hybrid_argnames` and `compilable_argnames` cannot both be non-empty on the same
    # operator, so `num_trotter_steps` (a plain Python int that drives Python-level
    # control flow) is treated as `static_argnames` instead.
    static_argnames = ("num_trotter_steps", "double_phase")

    def __init__(
        self,
        evolution_time: int | AbstractArray,
        num_trotter_steps: float | AbstractArray,
        hamiltonian: CGFHamiltonian,
        wires: WiresLike | AbstractWires,
        double_phase=False,
    ):
        # ``hamiltonian`` is a hybrid argument: its array-like leaves must be arrays (or scalars)
        # to be captured and lowered correctly. Cast only list/tuple inputs, leaving array inputs
        # as-is so the hybrid argument survives the capture round-trip unchanged. Abstract capture
        # placeholders (which are neither list/tuple nor real arrays) are left untouched and skip
        # the ``ndim`` validation below, so the operator can be reconstructed during capture.

        if not isinstance(hamiltonian, CGFHamiltonian):
            raise ValueError(
                "TrotterCGF expects a CGFHamiltonian for the hamiltonian argument. Got "
                f"{type(hamiltonian)}."
            )

        Z = hamiltonian.core_tensors
        U = hamiltonian.leaf_tensors
        if hasattr(Z, "ndim") and hasattr(U, "ndim") and not (Z.ndim == 5 and U.ndim == 4):
            raise ValueError(
                "TrotterCGF expects a CGF Hamiltonian with core_tensors.ndim == 5 and "
                f"leaf_tensors.ndim == 4. Got core_tensors.ndim={Z.ndim}, "
                f"leaf_tensors.ndim={U.ndim}. For electronic (CDF) Hamiltonians, use TrotterCDF."
            )
        if hamiltonian.num_modals == 1:
            raise ValueError("TrotterCGF requires at least two modals per mode.")
        super().__init__(evolution_time, num_trotter_steps, hamiltonian, wires, double_phase)
