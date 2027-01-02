Release 2.0.0 (development release)
====================================

New features since last release
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* Rule collections returned by :func:`~pennylane2.list_decomps` now provide
  :meth:`~pennylane2.decomposition.DecompCollection.applicable_to`. This method returns a new
  collection of the rules that apply to a given operator, preserving their original order.
  `(#10705) <https://github.com/PennyLaneAI/pennylane/pull/10705>`__

  .. code-block:: pycon

      >>> rules = qp.list_decomps("Pow(RX)")
      >>> base = qp.RX(0.5, wires=0)
      >>> [rule.name for rule in rules.applicable_to(qp.pow(base, 2))]
      ['scale_angle', 'repeat_base']
      >>> [rule.name for rule in rules.applicable_to(qp.pow(base, 0.5))]
      ['scale_angle']

* The new :class:`~.GivensPair` and :class:`~.BasisRotationPair` apply the same
  :class:`~.SingleExcitation` or :class:`~.BasisRotation` to the spin-up and spin-down wires.
  Their decompositions apply the shared angles together, using :class:`~.RZLayer`.
  `(#10578) <https://github.com/PennyLaneAI/pennylane/pull/10578>`__
  `(#10579) <https://github.com/PennyLaneAI/pennylane/pull/10579>`__

* The new :class:`~.RZLayer` applies :class:`~.RZ` rotations by the same angle to each of its
  wires. The shared angle allows for more efficient decomposition rules than individual rotations,
  such as Hamming-weight phasing, which applies :math:`\lfloor \log_2 m \rfloor + 1` rotations
  instead of :math:`m` to :math:`m \geq 3` wires. Phase gradient rules created with
  :func:`~.decomposition_rules.make_rzlayer_to_phase_gradient_decomp` need a single adder
  for :math:`m \geq 2` wires.
  `(#10508) <https://github.com/PennyLaneAI/pennylane/pull/10508>`__
  `(#10519) <https://github.com/PennyLaneAI/pennylane/pull/10519>`__
  `(#10577) <https://github.com/PennyLaneAI/pennylane/pull/10577>`__

* Added a lattice-surgery decomposition for :class:`~.MultiX` with one control wire,
  using three Pauli product measurements and one auxiliary qubit.
  `(#10558) <https://github.com/PennyLaneAI/pennylane/pull/10558>`__

* :class:`~.QROM` has been divided by splitting off two new operators, :class:`~.QROMLoad` and
  :class:`~.SelectSwap`, for the specific scenario of zeroed target wires, i.e., for data
  loading rather than XORing. The latter is now done by :class:`~.QROM`.
  Use the three operators as follows:

  .. list-table::
      :header-rows: 1
      :stub-columns: 1

      * -
        - Work wires reset
        - Work wires not reset
      * - Target wires zeroed
        - :class:`~.QROMLoad`
        - :class:`~.SelectSwap`
      * - Target wires not zeroed
        - :class:`~.QROM`
        - currently not supported

  Note that :class:`~.QROMLoad` also has a decomposition using Select-SWAP, but is not allowed to
  leave the work wires in a garbage state. When using :class:`~.SelectSwap` for data loading, it
  can only be unloaded with ``Adjoint(SelectSwap)`` and the work wires are dirty between loading
  and unloading.
  The promise of zeroed target wires and the permission to leave a garbage state behind lead to
  reduced quantum resources, so that ``SelectSwap`` is cheaper than ``QROMLoad``, which is cheaper
  than ``QROM``.
  In addition, ``Adjoint(QROMLoad)`` and ``Adjoint(SelectSwap)`` have new decompositions based on
  measurement-based uncomputation from
  Appendix C of `arXiv:1902.02134 <https://arxiv.org/abs/1902.02134>`__, which reduces their Toffoli
  cost to roughly :math:`2\sqrt{L}` for :math:`L` bitstrings, given enough work wires.
  The same technique gives ``QROMLoad`` a new decomposition, which loads with ``SelectSwap`` and
  then cleans up the garbage on the work wires with ``Adjoint(QROMLoad)``, instead of repeating
  the Select-SWAP circuit.
  `(#10443) <https://github.com/PennyLaneAI/pennylane/pull/10443>`__
  `(#10363) <https://github.com/PennyLaneAI/pennylane/pull/10363>`__
  `(#10588) <https://github.com/PennyLaneAI/pennylane/pull/10588>`__

  For example, we may use ``QROMLoad`` on a zeroed target register, but need ``QROM`` to XOR more
  data onto it afterwards:

  .. code-block:: python

      bitstrings = ["010", "111", "110", "000"]
      xor_updates = ["001", "011", "101", "111"]

      @qp.qjit
      @qp.set_shots(1)
      @qp.qnode(qp.device("lightning.qubit", wires=8))
      def circuit():
          qp.BasisState([1, 0], wires=[0, 1])
          # target wires 2, 3, 4 start in |000>
          qp.QROMLoad(bitstrings, [0, 1], [2, 3, 4], work_wires=[5, 6, 7])
          # target wires now hold |110>
          qp.QROM(xor_updates, [0, 1], [2, 3, 4], work_wires=[5])
          return qp.sample(wires=[2, 3, 4])

  .. code-block:: pycon

      >>> print(circuit())
      [[0 1 1]]

  If we want to load with ``SelectSwap``, we need to use it for unloading as well, and can only
  use the work wires as dirty, or borrowed, wires inbetween.

  .. code-block:: python

      @qp.qjit
      @qp.set_shots(1)
      @qp.qnode(qp.device("lightning.qubit", wires=9))
      def circuit():
          qp.BasisState([1, 0], wires=[0, 1])
          # target wires 2, 3, 4 start in |000>
          qp.SelectSwap(bitstrings, [0, 1], [2, 3, 4], work_wires=[5, 6, 7])
          # target wires now hold |110>, let's control a bit flip on that state
          work_wire_specs = {"work_wires": [5, 6, 7], "work_wire_type": "borrowed"}
          qp.ctrl(qp.X(8), control=[2, 3, 4], control_values=[1, 1, 0], **work_wire_specs)
          # Unload the target wires, cleaning up the work wires as well
          qp.adjoint(qp.SelectSwap(bitstrings, [0, 1], [2, 3, 4], work_wires=[5, 6, 7]))
          return qp.sample(wires=[2, 3, 4]), qp.sample(wires=[5, 6, 7]), qp.sample(wires=[8])

  .. code-block:: pycon

      >>> output = circuit()
      >>> print(f"Target:  {output[0]}\nWork:    {output[1]}\nFlipped: {output[2]}")
      Target:  [[0 0 0]]
      Work:    [[0 0 0]]
      Flipped: [[1]]

  The bitstring has been unloaded from the target wires, and the work wires have been cleaned. The
  wire ``8`` has been flipped in the meantime.

* A new decomposition for ``C(IsingZZ)`` in terms of ``CNOT``, ``C(RZ)``, and ``X`` gates has been added.
  `(#10425) <https://github.com/PennyLaneAI/pennylane/pull/10425>`__

* :func:`~.transforms.gridsynth` has a new ``method`` keyword argument with two randomized
  synthesis methods from `arXiv:2203.10064 <https://arxiv.org/abs/2203.10064>`__, which reduce the
  T-count at the same accuracy of the channel averaged over executions.
  `(#10290) <https://github.com/PennyLaneAI/pennylane/pull/10290>`__
  `(#10729) <https://github.com/PennyLaneAI/pennylane/pull/10729>`__

  - ``method="mixed"`` implements the mixed diagonal approximation (Section 3.4): each rotation
    randomly applies one of eight Clifford+T sequences, an under- or an over-rotation twirled over
    ``{I, S, Z, S†}``, whose coherent errors cancel on average. This roughly halves the T-count of
    the default ``method="deterministic"``.

  - ``method="mixed-fallback"`` implements the mixed fallback approximation (Section 3.5): each
    rotation randomly applies one of two projective rotations on an auxiliary qubit, followed by a
    mixed diagonal fallback if measuring the auxiliary signals failure. This roughly halves the
    T-count of ``method="mixed"`` again, at the cost of one temporary auxiliary qubit and a
    mid-circuit measurement per rotation.

  .. code-block:: python

      @qp.qjit(target="mlir")
      @qp.transforms.gridsynth(epsilon=1e-6, method="mixed")
      @qp.qnode(qp.device("null.qubit", wires=1))
      def circuit(x: float):
          qp.RZ(x, 0)
          return qp.expval(qp.Z(0))

  .. code-block:: pycon

      >>> qp.analyze(circuit, level="user")(1.1).resources.quantum_operations["T"]
      31

* Added a decomposition of ``Adjoint(TemporaryAND)`` to PPMs (:func:`~.pauli_measure`)
  and a :class:`~.CZ` gate, as an alternative to the existing decomposition using
  :func:`qp.measure` with an explicit basis change.
  `(#10310) <https://github.com/PennyLaneAI/pennylane/pull/10310>`__

* A new :func:`~.decomposition.exclude_decomps` function excludes decomposition rules of an operator by name, so
  that they are hidden from :func:`~.decomposition.list_decomps` and the graph-based decomposition system without
  being removed. When used as a context manager, the rules are excluded only within the context.
  `(#10329) <https://github.com/PennyLaneAI/pennylane/pull/10329>`__

* The `alt-decomps` parameter of :func:`~.transforms.decompose` has been removed in favour of `exclude_decomps`, which prevents a set of decomposition rules from being chosen for an operator in a given pass instance.
  `(#10461) <https://github.com/PennyLaneAI/pennylane/pull/10461>`__
  `(#10500) <https://github.com/PennyLaneAI/pennylane/pull/10500>`__


* A new function called :func:`~pennylane2.backline.onnx_decoder` has been added, which runs an
  ONNX model on a Backline :class:`~.Coprocessor`, on the GPU the installed onnxruntime supports or
  on the CPU. See :func:`~pennylane2.backline.onnx_decoder` for the supported providers and usage
  details.
  `(#10225) <https://github.com/PennyLaneAI/pennylane/pull/10225>`__

  .. code-block:: pycon

      >>> fn = qp.backline.onnx_decoder("predecoder.onnx")  # doctest: +SKIP
      >>> coproc = qp.Coprocessor(hardware="gpu", coprocessor_fn=fn)  # doctest: +SKIP
      >>> dev = qp.Backline(  # doctest: +SKIP
      ...     controller=qp.Controller(), coprocessors=[coproc], transport="memcpy"
      ... )

* Adding compiler hints when compiling with :func:`~.qjit` is now possible with :func:`~.hint`. With
  this release, the :func:`~.hint` function can be used on :func:`~.for_loop` and
  :func:`~.while_loop` to specify a heuristic number of times the loop will iterate, and on
  :func:`~.cond` to specify heuristic branch probabilities. This provides more concrete and accurate
  resource estimates with :func:`~.analyze`.
  `(#10230) <https://github.com/PennyLaneAI/pennylane/pull/10230>`__
  `(#10297) <https://github.com/PennyLaneAI/pennylane/pull/10297>`__
  `(#10251) <https://github.com/PennyLaneAI/pennylane/pull/10251>`__
  `(#10428) <https://github.com/PennyLaneAI/pennylane/pull/10428>`__

  By hinting control flow like :func:`~.for_loop` and :func:`~.while_loop`, reosurce profiling with
  :func:`~.analyze` can heuristically specify the number of iterations, leading to concrete
  resource counts (no symbolic expressions).

  .. code-block:: python

      @qp.qjit
      @qp.qnode(qp.device('lightning.qubit', wires=10))
      def c(n):

          @qp.hint({"num-iters": 10})
          @qp.for_loop(n)
          def hinted_loop(i):
              qp.X(i)

          hinted_loop()

          @qp.for_loop(n)
          def unhinted_loop(i):
              qp.Y(i)

          unhinted_loop()

          return qp.expval(qp.Z(0))

  .. code-block:: pycon

      >>> print(qp.analyze(c, level=0)(5).resources)
      Symbolic Variables: a
      Quantum operations:
      - Total: a + 10
        - PauliX: 10
        - PauliY: a
      Measurement processes:
      - expval(PauliZ): 1
      Circuit Depth: Not computed

  The concrete ``10`` corresponds to the hinted loop, contrasting the symbolic ``a`` from the
  unhinted loop.

  A :func:`~.hint` can also be used on :func:`~.cond` branches, which :func:`~.analyze` uses to
  provide a weighted average of resources as opposed to the max union of all unique gate types
  in each branch.

  .. code-block:: python

      import pennylane2 as qp

      @qp.qjit
      @qp.qnode(qp.device("lightning.qubit", wires=2))
      def circuit():
          qp.H(0)
          qp.H(1)

          @qp.for_loop(0, 10)
          def loop_hinted(_):
              m = qp.measure(0)

              @qp.hint({"branch-prob": 0.8})
              def true_fn():
                  qp.CNOT((0, 1))

              @qp.hint({"branch-prob": 0.2})
              def false_fn():
                  qp.CZ((1, 0))

              qp.cond(m, true_fn=true_fn, false_fn=false_fn)()

          loop_hinted()

          return qp.expval(qp.X(0))

  .. code-block:: pycon

      >>> print(qp.analyze(circuit)().resources.quantum_operations)
      {'CNOT': 8, 'CZ': 2, 'Hadamard': 2, 'MidCircuitMeasure': 10}

  With the hinted conditional branches in ``loop_hinted``, :func:`~.analyze` takes the
  weighted sum of each branch's resources
  (:math:`10 \text{iterations} \times (0.8 \times \text{CNOT} + 0.2 \times \text{CZ}) = 8 \times \text{CNOT} + 2 \times \text{CZ}`).
  Remove both hint decorators to compare with the default estimate. In each iteration,
  :func:`~.analyze` takes the maximum count for each gate type across the branches, giving
  10 CNOTs and 10 CZs in total.

* A new state preparation routine called :class:`~.PhaseGradientStatePrep` has been added, which
  prepares the phase gradient state
  :math:`|\nabla_b\rangle = \frac{1}{\sqrt{B}} \sum_{k=0}^{B-1} e^{-2\pi i \frac{k}{B}} |k\rangle`.
  It is a catalytic state for (generalized) rotation gates.
  :func:`~.decomposition_rules.make_phase_gradient_distillation_decomp` can be used to
  create a decomposition rule based on Jones' repeat-until-success construction, which uses only
  Clifford gates, adders, and mid-circuit measurements and supports any number of wires.
  See the `compilation hub <https://pennylane.ai/compilation/phase-gradient/>`__ for more details on the state and how to use it in rotations.
  `(#10227) <https://github.com/PennyLaneAI/pennylane/pull/10227>`__
  `(#10245) <https://github.com/PennyLaneAI/pennylane/pull/10245>`__
  `(#10264) <https://github.com/PennyLaneAI/pennylane/pull/10264>`__
  `(#10446) <https://github.com/PennyLaneAI/pennylane/pull/10446>`__

  The operation has a gridsynth-based decomposition into Pauli product rotations on up to
  30 wires, consisting of :class:`~.PPR_8` operators, at most one :class:`~.PPR_2` or
  :class:`~.PPR_4` operator per wire, and a
  :class:`~.GlobalPhase`. It approximates the phase gradient state on 30 wires to
  precision :math:`10^{-12}` (in 2-norm).
  A second decomposition with the same precision uses :class:`~.Hadamard`, :class:`~.S`,
  :class:`~.T`, and Pauli gates instead, with one :class:`~.T` gate per :class:`~.PPR_8` operator.

* Added a ``qp.math.floor_log2`` function that computes the integer :math:`\lfloor \log_2(x)\rfloor`,
  in analogy to the existing ``qp.math.ceil_log2``.
  `(#10101) <https://github.com/PennyLaneAI/pennylane/pull/10101>`__

* A :func:`pennylane2.decomposition.register_signature` function is added for recording the possible signatures of
  an operator, along with a :func:`pennylane2.decomposition.signature_registry` function for retrieving the recorded
  signatures. The resulting registry is used to identify decomposition rules that can be precompiled, improving
  the performance of decomposition passes in :func:`~.qjit`-compiled workflows.
  `(#9921) <https://github.com/PennyLaneAI/pennylane/pull/9921>`__

* Three new numeric Hamiltonians called :class:`pennylane2.CDFHamiltonian` (based on
  `arXiv:2506.15784, Sec. III A <https://arxiv.org/abs/2506.15784>`__),
  :class:`pennylane2.CGFHamiltonian` (based on
  `arXiv:2508.11865, Sec. III C <https://arxiv.org/abs/2508.11865>`__), and
  :class:`pennylane2.VibronicHamiltonian` (based on
  `arXiv:2411.13669 <https://arxiv.org/abs/2411.13669>`__) have been added, which define compressed
  double-factorized (CDF), Christiansen greedy-fragmentation (CGF) Hamiltonians, and vibronic
  Hamiltonians respectively. These Hamiltonians can be defined with both concrete numeric data or
  abstract data (using ``qp.typing.Float[...]``).
  `(#10048) <https://github.com/PennyLaneAI/pennylane/pull/10048>`__
  `(#10138) <https://github.com/PennyLaneAI/pennylane/pull/10138>`__

* Three new state-of-the-art Trotterization operators called :class:`~.TrotterCDF`,
  :class:`~.TrotterCGF`, and :class:`~.TrotterVibronic` have been added to encode
  fragmentation-based Trotterization procedures of :class:`pennylane2.CDFHamiltonian`,
  :class:`pennylane2.CGFHamiltonian`, and :class:`pennylane2.VibronicHamiltonian` Hamiltonians,
  respectively.
  `(#9459) <https://github.com/PennyLaneAI/pennylane/pull/9459>`__
  `(#9789) <https://github.com/PennyLaneAI/pennylane/pull/9789>`__
  `(#10015) <https://github.com/PennyLaneAI/pennylane/pull/10015>`__
  `(#10074) <https://github.com/PennyLaneAI/pennylane/pull/10074>`__
  `(#10081) <https://github.com/PennyLaneAI/pennylane/pull/10081>`__
  `(#10138) <https://github.com/PennyLaneAI/pennylane/pull/10138>`__
  `(#10120) <https://github.com/PennyLaneAI/pennylane/pull/10120>`__
  `(#10340) <https://github.com/PennyLaneAI/pennylane/pull/10340>`__
  `(#10450) <https://github.com/PennyLaneAI/pennylane/pull/10450>`__
  `(#10720) <https://github.com/PennyLaneAI/pennylane/pull/10720>`__

* Three new operators called :class:`pennylane2.PPR_2`, :class:`pennylane2.PPR_4` and
  :class:`pennylane2.PPR_8` have been added, which represent the Pauli product rotations
  :math:`\exp(-i s \tfrac{\pi}{k} P)` with :math:`k=2, 4, 8` and the sign :math:`s=\pm 1`,
  covering exactly the :math:`\pm\pi/2`, :math:`\pm\pi/4` and :math:`\pm\pi/8` Pauli product
  rotations of Clifford+T circuits. Each of them can be decomposed exactly into the Clifford+T
  gate set. Together with :func:`~.pauli_measure`, this makes the
  building blocks of Pauli-based computations directly expressible.
  `(#10107) <https://github.com/PennyLaneAI/pennylane/pull/10107>`__
  `(#10108) <https://github.com/PennyLaneAI/pennylane/pull/10108>`__
  `(#10287) <https://github.com/PennyLaneAI/pennylane/pull/10287>`__
  `(#10713) <https://github.com/PennyLaneAI/pennylane/pull/10713>`__

  .. code-block:: pycon

      >>> import pennylane2 as qp
      >>> op = qp.PPR_4(-1, "XY", wires=[0, 1])
      >>> op
      PPR_4(-1, 'XY', wires=[0, 1])

* A new decorator is available called :func:`pennylane2.subcircuit`, which can be used to
  create operators directly from quantum functions. This enables fast research and
  development of new operators without the need to create full-fledged operator classes
  manually.
  `(#10126) <https://github.com/PennyLaneAI/pennylane/pull/10126>`__
  `(#10732) <https://github.com/PennyLaneAI/pennylane/pull/10732>`__

  .. code-block:: python

      @qp.subcircuit(dynamic_argnames=("phi",), wire_argnames=("wires",))
      @qp.register_resources({qp.H: 1, qp.RZ: 1}, name="MyOp")
      def MyOp(phi, wires):
          """My custom operator created using qp.subcircuit."""
          qp.H(wires)
          qp.RZ(phi, wires)

  .. code-block:: pycon

      >>> op = MyOp(0.5, wires=0)
      >>> op
      MyOp(0.5, wires=[0])
      >>> isinstance(op, qp.core.Operator2)
      True
      >>> qp.inspect_decomps(op)
      Decomposition 0 (name: MyOp_decomp)
      0: ──H──RZ(0.50)─┤
      Gate Count: {Hadamard: 1, RZ: 1}


  .. code-block:: python

      import numpy as np
      import pennylane2 as qp

      L, M, N = 2, 2, 3
      ham = qp.CGFHamiltonian(
          core_tensors=np.random.rand(L + 1, M, M, N, N),
          leaf_tensors=np.random.rand(L + 1, M, N, N),
          nuc_constant=0.5,
      )

  The same Hamiltonian can be described with abstract data for the purposes of fast, low-fidelity
  resource-estimation workflows where only shape information is available:

  .. code-block:: pycon

      >>> from pennylane2.typing import Float
      >>> qp.CGFHamiltonian(Float[L + 1, M, M, N, N], Float[L + 1, M, N, N]).leaf_tensors
      AbstractArray((3, 2, 3, 3), float64, weak_type=True)

* Added :func:`~pennylane2.backline.triton_decoder` and
  :func:`~pennylane2.backline.css_bp_decoder` for compiling Triton-based coprocessor decoders.
  :func:`~pennylane2.backline.triton_decoder` wraps user-provided Triton decoder tuples, while
  :func:`~pennylane2.backline.css_bp_decoder` builds a CSS belief-propagation decoder from X- and Z-type parity-check
  matrices. In both cases, syndromes and corrections are packed into ``u64`` bitmasks.

  .. code-block:: py

      import numpy as np
      import pennylane2 as qp
      import triton.language as tl

      def steane_lookup(syndrome):
          return tl.where(syndrome != 0, 1 << (syndrome - 1), 0)

      custom_decoder = qp.backline.triton_decoder(
          (steane_lookup, steane_lookup),
          platform="hip:gfx942:64",
      )

      Hz = Hx = np.array([
          [1, 0, 1, 0, 1, 0, 1],
          [0, 1, 1, 0, 0, 1, 1],
          [0, 0, 0, 1, 1, 1, 1],
      ])
      css_decoder = qp.backline.css_bp_decoder(
          Hx,
          Hz,
          postprocess="osd",
          num_iters=10,
          platform="hip:gfx942:64",
      )

  `(#9975) <https://github.com/PennyLaneAI/pennylane/pull/9975>`__

* (Experimental) A new ``qp.backline`` module is added for heterogeneous compilation and execution.
  ``qp.Backline`` builds a device from a controller, zero or more coprocessors, and a transport,
  describing where each part of a workload runs and how the parts communicate. The resulting device
  binds to a QNode, and requires the Catalyst compiler to execute.
  `(#9772) <https://github.com/PennyLaneAI/pennylane/pull/9772>`__

  .. code-block:: python

      import pennylane2 as qp

      controller = qp.Controller(device=qp.device("lightning.qubit", wires=4), name="cpu-controller")
      decoder = qp.Coprocessor(coprocessor_fn="decoder", endpoint=qp.Endpoint("198.51.100.2", 7760))

      dev = qp.Backline(controller=controller, coprocessors=[decoder], transport="rdma")

      @qp.qjit
      @qp.qnode(dev)
      def circuit(x):
          qp.RX(x, wires=0)
          return qp.expval(qp.Z(0))

* ``qp.allocate`` now supports ``state="magic-T"`` and ``state="magic-T-adj"`` for requesting
  magic-state dynamic wires (:math:`|m\rangle = TH|0\rangle` and :math:`|m̄\rangle = T^\dagger H|0\rangle`).
  These states are currently supported when compiling with Catalyst; device simulators raise an
  error via ``resolve_dynamic_wires`` until native support is added.
  `(#9846) <https://github.com/PennyLaneAI/pennylane/pull/9846>`__

* Added a new template :class:`~.PartialUnaryStatePreparation` for sparse state preparation
  using partial unary iteration. It is based on `Rupprecht & Wölk, arXiv:2601.09388 <https://arxiv.org/abs/2601.09388>`__.
  `(#9478) <https://github.com/PennyLaneAI/pennylane/pull/9478>`__
  `(#9656) <https://github.com/PennyLaneAI/pennylane/pull/9656>`__
  `(#9833) <https://github.com/PennyLaneAI/pennylane/pull/9833>`__
  `(#9847) <https://github.com/PennyLaneAI/pennylane/pull/9847>`__
  `(#10008) <https://github.com/PennyLaneAI/pennylane/pull/10008>`__
  `(#10053) <https://github.com/PennyLaneAI/pennylane/pull/10053>`__
  `(#10414) <https://github.com/PennyLaneAI/pennylane/pull/10414>`__
  `(#10623) <https://github.com/PennyLaneAI/pennylane/pull/10623>`__
  `(#10695) <https://github.com/PennyLaneAI/pennylane/pull/10695>`__

  Given the ``coefficients`` and the computational basis state ``indices`` of the sparse state we
  want to prepare, the template is simple to call. Consider the following example:

  .. code-block:: python

      import pennylane2 as qp
      import numpy as np

      coefficients = np.array([0.25, 0.25j, -0.25, 0.5, 0.5, 0.25, -0.25j, 0.25, -0.25, 0.25])
      indices = (0, 1, 4, 13, 14, 17, 19, 22, 23, 25)

  Let's prepare this state on a six-qubit register. For the :math:`L=10` indices, the template
  will use a dense state preparation on :math:`R = \lceil\log_2(L)\rceil = 4` qubits, and
  :math:`R-1=3` auxiliary qubits:

  .. code-block:: python

      wires = list(range(6))
      work_wires = list(range(6, 9))

      dev = qp.device("lightning.qubit", wires=9)

      @qp.qnode(dev)
      def circuit():
          qp.PartialUnaryStatePreparation(coefficients, wires, indices, work_wires)
          return qp.state()

      prepared_state = circuit()[::8] # Slice out three work wires

  We can check that the correct basis states are populated with the correct coefficients:

  .. code-block:: pycon

      >>> where = np.where(np.round(prepared_state, 3))[0]
      >>> print(tuple(where)==indices)
      True
      >>> print(np.allclose(prepared_state[where], coefficients))
      True

* A new arithmetic template called :class:`~.SignedOutMultiplier` has been added that multiplies numbers encoded in the
  input registers using a two's complement.
  `(#9458) <https://github.com/PennyLaneAI/pennylane/pull/9458>`__
  `(#10743) <https://github.com/PennyLaneAI/pennylane/pull/10743>`__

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
          qp.BasisEmbedding(x_bin, wires=x_wires)
          qp.BasisEmbedding(y_bin, wires=y_wires)
          qp.SignedOutMultiplier(
              x_wires,
              y_wires,
              output_wires,
              work_wires,
              output_wires_zeroed=True,
          )
          return qp.sample(wires=output_wires)

  .. code-block:: pycon

      >>> print(circuit())
      [[1 1 0 1 1 1]]

  The result :math:`[[1 1 0 1 1 1]]`, is the binary representation of :math:`-3 \cdot 3 \; = -9` in 2s complement form.

* Added an :class:`~.Incrementer` template that increments a bitstring encoded in a quantum state
  by 1, in twos complement. Based on `Gidney's blog <https://algassert.com/circuits/2015/06/12/Constructing-Large-Increment-Gates.html>`__.
  `(#9458) <https://github.com/PennyLaneAI/pennylane/pull/9458>`__

  In this example, we add :math:`2 + 1` to get :math:`3`, using the ``Incrementer``.

  .. code-block:: python

      from pennylane2 import qnode, device, sample, BasisEmbedding, Incrementer
      import numpy as np

      wires = [0, 1, 2]
      work_wires = [3, 4]
      init_state = [0, 1, 0]  # binary representation of 2

      dev = device("default.qubit", wires=wires + work_wires)

      @qnode(dev, shots=1)
      def increment(wires, init_state, work_wires=None):
          BasisEmbedding(init_state, wires)
          Incrementer(wires, work_wires)
          return sample()

      result = increment(wires, init_state, work_wires)[0]

  .. code-block:: pycon

      >>> result[:len(wires)]
      array([0, 1, 1])

  The result incremented the binary value in the non-work wires by 1: :math:`(010)_2 + (001)_2 = (011)_2`.

* Added new templates :class:`~.OutSquare` and :class:`SignedOutSquare` for out-place squaring
  a quantum register in unsigned or signed encoding convention into another quantum register.
  `(#9003) <https://github.com/PennyLaneAI/pennylane/pull/9003>`__
  `(#9558) <https://github.com/PennyLaneAI/pennylane/pull/9558>`__
  `(#9769) <https://github.com/PennyLaneAI/pennylane/pull/9769>`__
  `(#10743) <https://github.com/PennyLaneAI/pennylane/pull/10743>`__

* A new :func:`~.single_qubit_zyz_angles` function that returns the pre-defined rotation angles
  of a ZYZ decomposition of a single-qubit operator has been added.
  `(#9502) <https://github.com/PennyLaneAI/pennylane/pull/9502>`__
  `(#10746) <https://github.com/PennyLaneAI/pennylane/pull/10746>`__

  .. code-block:: pycon

      >>> qp.single_qubit_zyz_angles(qp.H(0))
      (3.14159..., 1.57079..., 0.0, 1.57079...)

  The new function returns a tuple of four values, where the first three corresponds to the rotation
  angles of the ZYZ decomposition of this operator, and the last one corresponds to the global phase.

* A new function called :func:`~.track` is available, which executes a ``qjit``-compiled QNode while
  tracking the resources it uses, returning both the result of the execution and the corresponding
  :class:`~.resource.CircuitSpecs`. This is the same device-level tracking that the now removed ``qp.specs``
performed with ``level="device"``, but the result of the circuit execution is no longer discarded.
  `(#10228) <https://github.com/PennyLaneAI/pennylane/pull/10228>`__
  `(#10738) <https://github.com/PennyLaneAI/pennylane/pull/10738>`__

  .. code-block:: python

      dev = qp.device("null.qubit", wires=2)

      @qp.qjit
      @qp.qnode(dev)
      def circuit(theta):
          qp.RX(theta, wires=0)
          qp.CNOT(wires=(0, 1))
          return qp.probs(wires=(0, 1))

  .. code-block:: pycon

      >>> result, circuit_specs = qp.track(circuit)(1.23)
      >>> result.shape
      (4,)
      >>> circuit_specs.resources.quantum_operations
      {'CNOT': 1, 'RX': 1}

* A new function called :func:`~.analyze` is available, which estimates the resources of a
  ``qjit``-compiled QNode by compiling it up to the given ``level`` and analyzing the resulting
  program, without executing it. This is the same pass-by-pass analysis that  the removed ``qp.specs``
performed for ``qjit``-compiled QNodes, with further support for device-specific transformations
  in ``level``.
  `(#10237) <https://github.com/PennyLaneAI/pennylane/pull/10237>`__
  `(#10285) <https://github.com/PennyLaneAI/pennylane/pull/10285>`__
  `(#10738) <https://github.com/PennyLaneAI/pennylane/pull/10738>`__
  `(#10748) <https://github.com/PennyLaneAI/pennylane/pull/10748>`__

  .. code-block:: python

      dev = qp.device("null.qubit", wires=2)

      @qp.qjit
      @qp.transforms.merge_rotations
      @qp.transforms.cancel_inverses
      @qp.qnode(dev)
      def circuit(x):
          qp.RX(x, wires=0)
          qp.RX(x, wires=0)
          qp.X(0)
          qp.X(0)
          qp.CNOT([0, 1])
          return qp.probs()

  .. code-block:: pycon

      >>> qp.analyze(circuit, level=0)(1.23).resources.quantum_operations
      {'CNOT': 1, 'PauliX': 2, 'RX': 2}
      >>> qp.analyze(circuit, level="user")(1.23).resources.quantum_operations
      {'CNOT': 1, 'RX': 1}

* A new function called :func:`~pennylane2.estimate` is available, which provides a quick projection of the
  resources of a ``qjit``-compiled QNode onto a ``target``, without executing the circuit. The
  ``target`` is a gate set, or a level of the compile pipeline, which defaults to ``"user"``. The
  original circuit's operations and their possible decomposition pathways to the gates of the
  ``target`` are analyzed and the resulting operations are counted. Note that
  :func:`~pennylane2.estimate` requires a QNode compiled with ``qp.qjit`` and program capture enabled.
  `(#10296) <https://github.com/PennyLaneAI/pennylane/pull/10296>`__
  `(#10572) <https://github.com/PennyLaneAI/pennylane/pull/10572>`__
  `(#10738) <https://github.com/PennyLaneAI/pennylane/pull/10738>`__


  Consider the following circuit.

  .. code-block:: python

      dev = qp.device("null.qubit", wires=2)

      @qp.qjit
      @qp.qnode(dev)
      def circuit(x):
          qp.CZ([0, 1])
          qp.RX(x, wires=1)
          return qp.probs()

  .. code-block:: pycon

      >>> print(qp.estimate(circuit, target={"Hadamard", "CNOT", "RX"})(1.23).resources)
      Quantum operations:
      - Total: 4
        - CNOT: 1
        - Hadamard: 2
        - RX: 1
      Measurement processes:
      - probs(all wires): 1
      Circuit Depth: Not computed

  Gates that are already in the ``target`` gate set are kept:

  .. code-block:: pycon

      >>> print(qp.estimate(circuit, target={"CZ", "RX"})(1.23).resources)
      Quantum operations:
      - Total: 2
        - CZ: 1
        - RX: 1
      Measurement processes:
      - probs(all wires): 1
      Circuit Depth: Not computed

  The ``target`` can also be a level of the compile pipeline, such as ``"user"`` (the default),
  ``"device"``, a marker label, or an ``int``. The resources are then projected onto the gates
  that the circuit can contain at that level, such as the gate set of the last
  :func:`~.transforms.decompose` transform before it, or the gates supported by the QNode's device.
  The :func:`~.transforms.decompose` transforms before that level are applied, with their
  ``fixed_decomps`` and ``exclude_decomps``, while the other transforms are still skipped, as with
  ``level="top"``. If ``target`` is a gate set, the rules of the compile pipeline are ignored,
  with a warning. The decomposition rules are counted with the resources that they
  declare, so the resources can also differ from those of :func:`~.analyze`.
  `(#10541) <https://github.com/PennyLaneAI/pennylane/pull/10541>`__

* :func:`~.analyze` will now output symbolic resource information when it encounters a loop that uses dynamic control-flow
  that can't be resolved at compile time.
  In such cases the returned :class:`~.resource.CircuitSpecs` will contain :class:`~.resource.Expression` instances where ``int`` values would normally appear.

  .. code-block:: python

      @qp.qjit(autograph=True)
      @qp.qnode(qp.device("lightning.qubit", wires=1))
      def circuit(x):
          qp.Hadamard(0)
          qp.PauliX(0)
          for _ in range(x):
              qp.PauliX(0)
          return qp.expval(qp.PauliX(0))

  .. code-block:: pycon

      >>> specs_result = qp.analyze(circuit, level=0)(5)
      >>> print(specs_result)
      Device: lightning.qubit
      Device wires: 1
      Shots: Shots(total=None)
      Level: Before MLIR Passes
      <BLANKLINE>
      Symbolic Variables: a
      Quantum operations:
      - Total: a + 2
        - Hadamard: 1
        - PauliX: a + 1
      Measurement processes:
      - expval(PauliX): 1
      Circuit Depth: Not computed

  These symbolic resources include expressions with variables which can substituted for concrete values to compute the associated resources for a circuit, via the ``subs`` method.

  .. code-block:: pycon

      >>> res = specs_result.resources
      >>> print(res.subs(a=5))
      Quantum operations:
      - Total: 7
        - Hadamard: 1
        - PauliX: 6
      Measurement processes:
      - expval(PauliX): 1
      Circuit Depth: Not computed

* A new template for probabilistic state preparation based on the flip-flop QRAM construction is now available, named :class:`~.FFQRAM`. Given real amplitudes and a list of bitstring addresses, the template embeds the corresponding sparse computational-basis state, with the desired state obtained by post-selecting on the register qubit.
  `(#9498) <https://github.com/PennyLaneAI/pennylane/pull/9498>`__
  `(#9598) <https://github.com/PennyLaneAI/pennylane/pull/9598>`__

  For example, the following circuit creates the state :math:`\sqrt{0.3}|000\rangle + \sqrt{0.7}|001\rangle` in the first three wires when the last wire is measured to be :math:`|1\rangle`.

  .. code-block:: python

      import pennylane2 as qp

      addrs = ["000", "001"]
      amps = qp.math.array([qp.math.sqrt(0.3), qp.math.sqrt(0.7)])
      wires = qp.registers({"address": 3, "register": 1})
      shots = 1000

      @qp.set_shots(shots)
      @qp.qnode(qp.device("default.qubit", seed=42))
      def circuit():
          qp.FFQRAM(
              amplitudes=amps,
              wires=wires["address"] + wires["register"],
              address=addrs,
          )
          qp.measure(wires["register"], postselect=1)
          return qp.probs(wires=wires["address"])

  .. code-block:: pycon

      >>> print(qp.draw(circuit, level=2)())
      0: ──H──X─╭●─────────X──X─╭●─────────X────┤ ╭Probs
      1: ──H──X─├●─────────X──X─├●─────────X────┤ ├Probs
      2: ──H──X─├●─────────X────├●──────────────┤ ╰Probs
      3: ───────╰RY(1.16)───────╰RY(1.98)──┤↗₁├─┤

* A new template for Fast Fermionic Fourier Transforms called :class:`~.FFFT` has been added.
  This algorithm is based on `Ferris (2013) <https://arxiv.org/abs/1310.7605>`__ and applies to
  efficient simulation of quantum materials and chemistry systems.
  `(#9354) <https://github.com/PennyLaneAI/pennylane/pull/9354>`__

  The :class:`~.FFFT` template is decomposed recursively into two parallel FFFTs over
  :math:`\tfrac{n}{2}` sites in each iteration of the recursion. These parallel Fourier transforms
  are followed by a series of two-site linear gates.

  .. code-block:: python

      import pennylane2 as qp

      dev = qp.device("default.qubit")

      @qp.qnode(dev)
      def circuit():
          qp.FFFT(wires=(0, 1, 2, 3))
          return qp.state()

  .. code-block:: pycon

      >>> print(qp.draw(circuit, level="device")())
      0: ─╭TwoWireFFT────────────────────╭TwoWireFFT──────────────┤ ╭State
      1: ─╰TwoWireFFT───────╭FSWAP(3.14)─╰TwoWireFFT─╭FSWAP(3.14)─┤ ├State
      2: ─╭TwoWireFFT──Z⁰⋅⁰─╰FSWAP(3.14)─╭TwoWireFFT─╰FSWAP(3.14)─┤ ├State
      3: ─╰TwoWireFFT──Z⁰⋅⁵──────────────╰TwoWireFFT──────────────┤ ╰State

  Alongside the addition of :class:`~.FFFT`, a new operation called :class:`~.TwoWireFFT`
  has been added to enable its implementation: the :class:`~.FFFT` operation is
  decomposed recursively into :class:`~.FermionicSWAP` and :class:`~.TwoWireFFT` operations
  (two-site Fermionic Fourier transforms).

* The ability for a compiled program to call a runtime entry point directly via its C symbol name has been added. A symbol's signature is declared once with ``qp.runtime_declare`` and called with ``qp.runtime_call`` from inside a ``qjit`` program.
  `(#9970) <https://github.com/PennyLaneAI/pennylane/pull/9970>`__
  `(#10182) <https://github.com/PennyLaneAI/pennylane/pull/10182>`__

  .. code-block:: python

      import pennylane2 as qp

      qp.runtime_declare("example_local_rounds", "(ptr, u32) -> u64", library="/path/librounds.so")

      def program(session):
          return qp.runtime_call("example_local_rounds", session, 100000)

  Passing ``address="host:port"`` dispatches the call to the executor on the remote side, which invokes the symbol on the machine the runtime lives on. Without it the call lowers directly to a native
  ``llvm.call``: scalar values are passed by value and ``ptr``/``str`` use native pointers.
  Local ``buf``/``out`` values are bufferized only to obtain their data pointers.
  Meanwhile, ``qp.backline.runtime.CType`` lists what can cross each boundary.

  A symbol that fills a buffer declares it as an ``out`` parameter: the caller asks for ``out_bytes=``
  and gets the filled buffer back alongside the result.

  .. code-block:: python

      qp.runtime_declare("example_collect", "(ptr, out, u64) -> i32")

      def collect(session):
          status, reply = qp.runtime_call(
              "example_collect", session, 64, out_bytes=64, address="board:9000"
          )
          return reply

* A new ``qp.backline.decode`` function is added, which offloads one syndrome to a coprocessor from inside a captured QNode and returns its correction, driving a single transport round: stage the syndrome, post it, collect the reply.
  `(#9970) <https://github.com/PennyLaneAI/pennylane/pull/9970>`__

  The nodes are taken from the placement of the device being traced, so a round on a built backline is just ``correction = qp.backline.decode(syndrome)``:

  .. code-block:: python

      import pennylane2 as qp

      address_controller = "192.168.3.15"  # the host the controller runs on
      address_coproc = "192.168.1.3"  # the host the coprocessor listens on

      con = qp.Controller(
          device=qp.device("null.qubit", wires=2),
          remote=True,
          executor_options={"host": address_controller, "port": 7810},
      )
      coproc = qp.Coprocessor(
          coprocessor_fn=qp.CoprocessorFunction("decoder", bitpack=True),
          hardware="gpu",
          endpoint=qp.Endpoint(address_coproc, 18590),
      )
      dev = qp.Backline(controller=con, coprocessors=[coproc], transport="rdma")

      @qp.qjit
      @qp.qnode(dev)
      def circuit(syndrome):
          correction = qp.backline.decode(syndrome)
          qp.cond(correction[0] == 1, qp.X)(0)
          return qp.expval(qp.Z(0))

  The round is resolved from the device being traced, so the program has to be captured (``qp.qjit``). The controller's ``in_bytes`` and ``out_bytes`` capacities both default to 8 bytes. The coprocessor function's ``bitpack`` sets the round's message format. With ``bitpack=True``, as above, the syndrome bits are packed into one 8-byte word, and the correction comes back as a 64-entry bit vector. Otherwise the syndrome's bytes are sent as they are, and the correction comes back as an ``out_bytes``-sized ``uint8`` buffer. Pass ``controller=`` / ``coprocessor=`` to choose the nodes explicitly, ``out_bytes=`` to override the reply size of an unpacked round, and ``decoder_id=`` to select which coprocessor-side decoder handles the round.

* Added :class:`~.AliasSampling`, which prepares a state with real, positive amplitudes to a chosen
  number of bits of precision using coherent alias sampling, the standard ``PREPARE`` subroutine for
  qubitization-based algorithms. Use :func:`~.alias_sampling_wires` to get the required register sizes.
  Also added :class:`~.UniformPrep`, preparing a uniform superposition over an arbitrary number of
  basis states.
  `(#9913) <https://github.com/PennyLaneAI/pennylane/pull/9913>`__
  `(#10145) <https://github.com/PennyLaneAI/pennylane/pull/10145>`__
  `(#10146) <https://github.com/PennyLaneAI/pennylane/pull/10146>`__

* Added :class:`~.QubitizationTHC`, the qubitization walk operator of a tensor hypercontracted
  Hamiltonian. It composes the (also newly added) :class:`~.SuperpositionTHC` and
  :class:`~.AliasSamplingTHC` into ``PREPARE``, applies :class:`~.SelectTHC`, and reflects about
  :math:`|\vec 0\rangle` on the ``PREPARE`` wires that end up in superposition. Use
  :func:`~.qubitization_thc_wires` to determine the register sizes, as well as
  :func:`~.alias_sampling_thc_wires` and :func:`~.select_thc_wires` to determine the register
  sizes of the respective component.
  `(#9554) <https://github.com/PennyLaneAI/pennylane/pull/9554>`__
  `(#9940) <https://github.com/PennyLaneAI/pennylane/pull/9940>`__
  `(#10119) <https://github.com/PennyLaneAI/pennylane/pull/10119>`__
  `(#10146) <https://github.com/PennyLaneAI/pennylane/pull/10146>`__
  `(#10158) <https://github.com/PennyLaneAI/pennylane/pull/10158>`__
  `(#10163) <https://github.com/PennyLaneAI/pennylane/pull/10163>`__
  `(#10184) <https://github.com/PennyLaneAI/pennylane/pull/10184>`__
  `(#10588) <https://github.com/PennyLaneAI/pennylane/pull/10588>`__
  `(#10726) <https://github.com/PennyLaneAI/pennylane/pull/10726>`__
  `(#10826) <https://github.com/PennyLaneAI/pennylane/pull/10826>`__
  `(#10827) <https://github.com/PennyLaneAI/pennylane/pull/10827>`__

* Added :class:`~.OneBodyBlockEncoding`, a block-encoding of a real symmetric one-body operator
  :math:`\hat O`, normalized as :math:`\hat O / \lambda` with :math:`\lambda = \sum_p |\mu_p|`,
  where :math:`\mu_p` are the eigenvalues of the one-body matrix. Composing it with a reflection
  about :math:`|\vec 0\rangle` on the PREP register gives the corresponding qubitization walk
  operator. Use :func:`~.one_body_block_encoding_wires` to get the required sizes of the PREP and
  system registers, and the minimum size of the work register.
  `(#9991) <https://github.com/PennyLaneAI/pennylane/pull/9991>`__
  `(#10153) <https://github.com/PennyLaneAI/pennylane/pull/10153>`__

  .. code-block:: python

      import numpy as np
      import pennylane2 as qp

      op_matrix = ((1.0, 2.0), (2.0, 1.0))
      req = qp.one_body_block_encoding_wires(len(op_matrix), alias_sampling_nbits=2)
      all_wires = qp.registers(req)

      @qp.qnode(qp.device("default.qubit", wires=sum(req.values())))
      def circuit():
          qp.OneBodyBlockEncoding(op_matrix, 2, **all_wires)
          return qp.probs(wires=all_wires["prep_wires"])

  The probability of finding the PREP register back in :math:`|\vec 0\rangle` is the squared norm
  of the encoded block acting on the system state. It is equal to
  :math:`\big(\sum_p \mu_p / \lambda\big)^2 = (2/4)^2`.

  .. code-block:: pycon

      >>> print(np.round(circuit()[0], 3))
      0.25

* Added :class:`~.LeftQuantumComparator` for inequality tests between two quantum registers.
  It supports mixed concrete and abstract wire arguments, with nonempty input registers of equal
  size ordered from most-significant to least-significant bit. Apply its adjoint after using the
  result to clean up the work wires.
  `(#9277) <https://github.com/PennyLaneAI/pennylane/pull/9277>`__
  `(#9544) <https://github.com/PennyLaneAI/pennylane/pull/9544>`__
  `(#10145) <https://github.com/PennyLaneAI/pennylane/pull/10145>`__
  `(#10702) <https://github.com/PennyLaneAI/pennylane/pull/10702>`__

  .. code-block:: python

      import pennylane2 as qp

      dev = qp.device("lightning.qubit")

      @qp.set_shots(shots=1)
      @qp.qnode(dev)
      def circuit(a, comparator, b):
          x_wires = [0, 3, 6, 9]
          y_wires = [1, 4, 7, 10]
          work_wires = [2, 5, 8]
          a_bin = qp.math.int_to_binary(a, len(x_wires))
          b_bin = qp.math.int_to_binary(b, len(x_wires))
          qp.BasisState(a_bin, wires=x_wires)
          qp.BasisState(b_bin, wires=y_wires)
          qp.LeftQuantumComparator(x_wires, y_wires, 11, work_wires, comparator)
          qp.CNOT(wires=[11, 12])
          qp.adjoint(qp.LeftQuantumComparator(x_wires, y_wires, 11, work_wires, comparator))
          return qp.sample(wires=[12])

  .. code-block:: pycon

      >>> output = circuit(3, ">=", 2)
      >>> print(bool(output))
      True

* Added :class:`~.LeftClassicalComparator` for inequality tests between a quantum register and an integer.
  For an :math:`n`-wire input register and ``value == 2**n``, the ``<`` comparison is always true
  and the ``>=`` comparison is always false.
  `(#9308) <https://github.com/PennyLaneAI/pennylane/pull/9308>`__
  `(#9554) <https://github.com/PennyLaneAI/pennylane/pull/9554>`__
  `(#10145) <https://github.com/PennyLaneAI/pennylane/pull/10145>`__
  `(#10377) <https://github.com/PennyLaneAI/pennylane/pull/10377>`__
  `(#10702) <https://github.com/PennyLaneAI/pennylane/pull/10702>`__

  .. code-block:: python

      import pennylane2 as qp

      dev = qp.device("lightning.qubit", wires=6)

      @qp.set_shots(shots=1)
      @qp.qnode(dev)
      def circuit(x_val, value):
          x_val_bin = qp.math.int_to_binary(x_val, 3)
          qp.BasisState(x_val_bin, wires=[0, 1, 2])
          qp.LeftClassicalComparator(
              x_wires=[0, 1, 2],
              value=value,
              target_wire=3,
              work_wires=[4, 5],
              comparator=">=",
          )
          return qp.sample(wires=3)

  .. code-block:: pycon

      >>> output = circuit(3, 2)
      >>> print(bool(output))  # 3 >= 2
      True

* Plugins can register aggregation callbacks and display names for compiler resource
  extensions with :func:`~pennylane2.resource.register_resource_extension`.
  Extension values remain in ``SpecsResources.extra`` and appear in resource reports.
  `(#10438) <https://github.com/PennyLaneAI/pennylane/pull/10438>`__

Improvements 🛠
~~~~~~~~~~~~~~

* The new :func:`~.decomposition_rules.make_aqft_to_phase_gradient_decomp` creates a decomposition
  rule for :class:`~.AQFT` that exploits the static angles of its controlled phases. Following
  `Nam, Su and Maslov <https://arxiv.org/abs/1803.04933>`__, it realizes them with Clifford+T
  gates, :class:`~.TemporaryAND` elbows and one addition onto a phase gradient register per layer,
  instead of three full rotations per :class:`~.ControlledPhaseShift`.
  `(#10807) <https://github.com/PennyLaneAI/pennylane/pull/10807>`__

* :func:`~pennylane2.draw` and :func:`~pennylane2.draw_mpl` now show the adjoint of a controlled
  gate with a dot on each control wire and a dagger (†) on the target gate.
  `(#10711) <https://github.com/PennyLaneAI/pennylane/pull/10711>`__

* Resource reports from :func:`~.analyze` now show the total number of Pauli product
  measurements of different weights as a ``PPM`` row, with the ``PPM-w<n>`` counts listed under
  it, sorted by weight.
  `(#10689) <https://github.com/PennyLaneAI/pennylane/pull/10689>`__

* The ``"measurement"`` decomposition of :class:`~.QROM` no longer pads the bitstrings with zeros
  up to the next power of two. It now uses as many :class:`~.TemporaryAND` gates as the
  ``"unary_iteration"`` decomposition, e.g., 9 instead of 13 for 9 bitstrings.
  `(#10688) <https://github.com/PennyLaneAI/pennylane/pull/10688>`__

* Added a decomposition rule for :class:`Adjoint(SemiAdder) <~.SemiAdder>` that sandwiches a
  :class:`~.SemiAdder` with :class:`~.MultiX` on the ``y`` register, realizing
  :math:`y - x = \overline{(\overline{y}+x)}`. This lets adjoint addition reuse forward
  decompositions such as the PPM rule.
  `(#10635) <https://github.com/PennyLaneAI/pennylane/pull/10635>`__

* :func:`~.from_qasm3` will now map wires to integers in the order they occur by default when
  no manual ``wire_map`` is provided. This prepares for the removal of support for string wires.
  `(#10628) <https://github.com/PennyLaneAI/pennylane/pull/10628>`__

* Generic decomposition rules for controlled operators are now registered under ``"ControlledOp"``.
  Rules added to ``"ControlledOp"`` via :func:`~.decomposition.add_decomps` apply to every controlled operator.
  `(#10627) <https://github.com/PennyLaneAI/pennylane/pull/10627>`__

* :func:`~.grad` and :func:`~.jacobian` now use JAX to differentiate functions of JAX arrays
  outside of :func:`~.qjit`. For example, ``qp.grad(lambda x: x**2)(jax.numpy.array(2.0))``
  returns a JAX gradient. As within :func:`~.qjit`, JAX inputs follow JAX's ``argnums``
  convention: by default, only the first positional argument is differentiated.
  ``GradientDescentOptimizer`` and its subclasses raise an error for JAX parameters
  and point to native JAX optimizers such as Optax.
  `(#10560) <https://github.com/PennyLaneAI/pennylane/pull/10560>`__

* Gradient transforms now respect PyTorch arguments marked with ``requires_grad=False``.
  `(#10551) <https://github.com/PennyLaneAI/pennylane/pull/10551>`__

* The new :func:`~.qchem.molecular_integrals` computes molecular integrals with PySCF
  for Hamiltonian construction and factorization.
  `(#10581) <https://github.com/PennyLaneAI/pennylane/pull/10581>`__

* :class:`~.ControlledSequence` now has two registered decomposition variants: one uses
  powers that can simplify eagerly for faster execution, while the other uses nested
  loops to keep the captured intermediate representation compact. Both variants include
  resource counts.
  `(#10529) <https://github.com/PennyLaneAI/pennylane/pull/10529>`__

* Controlled :class:`~.SWAP` and :class:`~.PauliZ` operators now use their work wires when
  decomposed. The decompositions into :class:`~.CSWAP` (one control wire) and :class:`~.CCZ`
  (two control wires) are now separate decomposition rules, and the decompositions via
  :class:`~.MultiControlledX` apply to any number of control wires.

  A controlled :class:`~.PhaseShift` with any number of control wires has a new decomposition into
  a single :class:`~.PhaseShift` on one of the provided zeroed work wires, computed with a
  :class:`~.TemporaryAND` ladder, that requires one zeroed work wire per control wire.
  `(#10455) <https://github.com/PennyLaneAI/pennylane/pull/10455>`__

* :func:`~pennylane2.list_decomps` now includes generic decomposition rules for controlled
  operators, adjoints, and powers when queried by name, such as ``"C(RX)"``, ``"Adjoint(RX)"``,
  or ``"Pow(RX)"``. Each rule's registered conditions determine when it applies to an operator.
  `(#10502) <https://github.com/PennyLaneAI/pennylane/pull/10502>`__
  `(#10705) <https://github.com/PennyLaneAI/pennylane/pull/10705>`__

* Callable :func:`~.ctrl` now captures work-wire labels as operands, supporting
  traced work wires.
  `(#10418) <https://github.com/PennyLaneAI/pennylane/pull/10418>`__
  `(#10491) <https://github.com/PennyLaneAI/pennylane/pull/10491>`__

* Efficient decomposition rules for :class:`~.ControlledPhaseShift`, :class:`~.OutMultiplier`, and :class:`Adjoint(Incrementer) <~.Incrementer>` have been added.
  `(#10409) <https://github.com/PennyLaneAI/pennylane/pull/10409>`__

  - :class:`~.ControlledPhaseShift`: using one clean work wire and a single
  :class:`~.PhaseShift` gate.
  - :class:`~.OutMultiplier`: with longer ``x_wires`` input than ``y_wires`` as
  input, it decomposes into an ``OutMultiplier`` instance with swapped input registers. This is computationally
  equivalent but makes the multiplication cheaper.
  - :class:`Adjoint(Incrementer) <~.Incrementer>`: sandwiching an :class:`~.Incrementer` with
  :class:`~.MultiX` gates, realizing the identity :math:`x-1 = \overline{(\overline{x}+1)}`.

* :class:`~.TrotterVibronic` has a new ``branch_probs`` argument, a dictionary with the
  probabilities for the Hamiltonian terms to be applied rather than skipped for vanishing
  coefficients. The decomposition uses them as resource hints.
  If ``branch_probs`` is not provided, it is computed from the ``hamiltonian``
  data and the ``evolution_time`` at construction, as long as both are concrete.
  `(#10401) <https://github.com/PennyLaneAI/pennylane/pull/10401>`__
  `(#10445) <https://github.com/PennyLaneAI/pennylane/pull/10445>`__

* Added ``pennylane2.core.get_op_class_by_name``
  to retrieve built-in and user-defined ``Operator2`` classes by name. Operator classes are
  automatically registered when they are defined.
  `(#10430) <https://github.com/PennyLaneAI/pennylane/pull/10430>`__
  `(#10749) <https://github.com/PennyLaneAI/pennylane/pull/10749>`__

* Refined the warnings raised by :class:`~.AQFT`:

  - No warning for ``order=0``, as it is a valid approximation.
  - Instead of rounding non-integer ``order`` values, an error is raised.
  - No warning for ``order=len(wires)-1``, as it is an equivalent realization of :class:`~.QFT`.
  - The warning for ``order>=len(wires)`` now recommends reducing the ``order`` to the equivalent
    ``len(wires)-1``, instead of switching to :class:`~.QFT`.

  `(#10415) <https://github.com/PennyLaneAI/pennylane/pull/10415>`__

* Added optional ``work_wires`` to :class:`~.TrotterCDF` to combine the four equal-angle
  ``IsingZZ`` gates between each pair of distinct spatial orbitals. With one work
  wire initialized to :math:`|0\rangle`, each uncontrolled two-body layer uses
  :math:`N(N-1)/2` ``CRZ`` and :math:`N` ``RZ`` gates instead of
  :math:`N(2N-1)` ``IsingZZ`` gates, where :math:`N` is the number of spatial orbitals.
  The double-phase decomposition also needs one work wire and shares control CNOTs
  across orbital pairs; standard single-qubit control needs two work wires and shares
  one ``TemporaryAND`` computation across pairs with the same first orbital.
  For :math:`m>1` standard controls, a registered decomposition reuses the single-control
  implementation through the generic AND reduction when :math:`m-1` additional clean
  work wires are supplied to :func:`~.ctrl` with ``work_wire_type="zeroed"``.
  The reduction in rotations comes at the cost of additional ``TemporaryAND`` and CNOT gates.
  The original decomposition is used when fewer work wires are supplied.
  The decompositions apply the rotations of both spin channels together, as
  :class:`~.BasisRotationPair` and :class:`~.RZLayer` operations, which receive the work wires.
  `(#10380) <https://github.com/PennyLaneAI/pennylane/pull/10380>`__
  `(#10580) <https://github.com/PennyLaneAI/pennylane/pull/10580>`__

* Added a new decomposition rule, ``_single_excitation_to_ppr_crz``, to :class:`~.SingleExcitation`, that
  realizes the Givens rotation with a single arbitrary-angle ``CRZ`` gate and four Clifford operations.
  `(#10358) <https://github.com/PennyLaneAI/pennylane/pull/10358>`__

* The phase gradient decomposition rule factories :func:`~.make_rz_to_phase_gradient_decomp`,
  :func:`~.make_crz_to_phase_gradient_decomp` and
  :func:`~.make_selectpaulirot_to_phase_gradient_decomp` accept an optional ``precision_stats``
  argument. If provided, the data loading and the :class:`~.SemiAdder` are truncated to the
  number of bits required by the angle(s), dispatching with hinted :func:`~.cond` branches.
  The new function :func:`~.decomposition_rules.phase_gradient_precision_stats` computes
  ``precision_stats`` from the rotation angles.
  `(#10312) <https://github.com/PennyLaneAI/pennylane/pull/10312>`__

* ``qp.gate_sets.ALL_QUBIT_OPS`` now includes the in-build controlled gates like :class:`~.CNOT`,
  :class:`~.CRZ`, and others.
  `(#10396) <https://github.com/PennyLaneAI/pennylane/pull/10396/>`__

* :class:`~.BasisRotation` with a real-valued matrix now applies its determinant correction as a
  :class:`~.PauliZ` instead of a :class:`~.PhaseShift` with angle :math:`\pi`, so its
  decomposition contains no rotations beyond the Givens rotations. This also stops static resource
  estimates under :func:`~.qjit` or program capture, where the determinant is only known at
  runtime, from counting a rotation per call.
  `(#10442) <https://github.com/PennyLaneAI/pennylane/pull/10442>`__

* :func:`~pennylane2.estimate` and :func:`~.analyze` are now faster on qjit-compiled workflows. They use
  Catalyst's new ``user-transform-stage`` pipeline, which stops compiling right after the user
  transforms are applied.
  `(#10343) <https://github.com/PennyLaneAI/pennylane/pull/10343>`__

* Terminal measurements now accept fixed-size ``qp.typing.Wire[n]`` registers during
  program capture.
  `(#10364) <https://github.com/PennyLaneAI/pennylane/pull/10364>`__

* A Backline placement accepts any transport that a backend in Catalyst's transport backend
  registry implements, so a backend package can add a transport without a PennyLane change. A
  :class:`~.Controller` or :class:`~.Coprocessor` names the backend to run on with ``backend=``.
  `(#10353) <https://github.com/PennyLaneAI/pennylane/pull/10353>`__

* A Backline placement over ``transport="rdma"`` no longer limits messages to 8 bytes. Which sizes
  are supported depends on the transport backend Catalyst selects, and Catalyst reports a size no
  backend carries when the program is compiled.
  `(#10369) <https://github.com/PennyLaneAI/pennylane/pull/10369>`__

* Backline Triton decoders write their replies in Catalyst's frame layout, carrying the request's
  decoder id, and find each ring slot from the slot size Catalyst passes. They need a Catalyst whose
  GPU coprocessors use that layout, and ``triton_decoder`` and ``css_bp_decoder`` say so when the
  installed Catalyst is older.
  `(#10369) <https://github.com/PennyLaneAI/pennylane/pull/10369>`__

* The documentation of :attr:`~.Node.init_args` now describes the frame keys of a node's
  ``config``: ``frame=`` chooses the layout Backline's messages travel in, where ``frame=cuqr``
  selects cudaq-realtime's format to talk to a cudaq-realtime peer over RDMA, and ``frame_slots=``
  sets each ring's slot count.
  `(#10379) <https://github.com/PennyLaneAI/pennylane/pull/10379>`__

* The ``_mcx_no_work_wires`` decomposition rule for :class:`~.MultiControlledX` now only
  applies when no work wires are provided, matching ``MultiControlledX.compute_decomposition``.
  This removes controlled ``GlobalPhase`` and ``PhaseShift`` rules from the decomposition graph and
  greatly reduces compile time under program capture for multi-controlled X gates with work wires.
  `(#10338) <https://github.com/PennyLaneAI/pennylane/pull/10338>`__

* The decompositions of :class:`~.QROM` (unary iteration), :class:`~.QFT`, :class:`~.AQFT` and
  :class:`~.FFFT` now provide ``num-iters`` hints for loops with dynamic bounds, avoiding symbolic
  resource counts when compiling them with Catalyst.
  `(#10241) <https://github.com/PennyLaneAI/pennylane/pull/10241>`__

* The decompositions of :class:`~.QROM` (unary iteration), :class:`~.Incrementer`,
  :class:`~.PartialUnaryStatePreparation`, :class:`~.SumOfSlatersPrep` and
  :class:`~.TrotterVibronic` now provide ``branch-prob`` hints for conditionals whose trigger
  frequency is known from the surrounding loops, replacing the worst-case resource counts of
  unhinted conditionals by the exact average counts when compiling them with Catalyst.
  `(#10311) <https://github.com/PennyLaneAI/pennylane/pull/10311>`__

* The Select-SWAP decomposition previously attributed to :class:`~.QROM`
  (``qp.list_decomps(qp.QROM)["_qrom_decomposition"]``) is now attributed to :class:`~.QROMLoad`
  (``qp.list_decomps(qp.QROMLoad)["select_swap"]``), and its ``clean=False`` variant has been
  split off into the operator :class:`~.SelectSwap`.
  Additionally, this decomposition rule no longer uses :class:`~.Select`, but
  a :class:`~.QROM` with fewer controls and more target qubits instead. This allows for
  scalable compilation of this decomposition rule.
  `(#10207) <https://github.com/PennyLaneAI/pennylane/pull/10207>`__
  `(#10443) <https://github.com/PennyLaneAI/pennylane/pull/10443>`__

* A :class:`~.Controller` now takes the size of its messages in each direction, with the
  ``in_bytes`` and ``out_bytes`` keyword arguments. Left unset, they take the sizes its
  coprocessors' functions declare, or else 8 bytes. The ``"memcpy"`` transport carries messages of
  any size to a CPU coprocessor, and to a GPU coprocessor running a per-message function. A GPU
  coprocessor running a persistent kernel, and every coprocessor over the ``"rdma"`` transport,
  carry up to 8 bytes.
  `(#10224) <https://github.com/PennyLaneAI/pennylane/pull/10224>`__
  `(#10225) <https://github.com/PennyLaneAI/pennylane/pull/10225>`__

  .. code-block:: python

      ctrl = qp.Controller(in_bytes=120, out_bytes=121)

* :class:`~.CoprocessorFunction` now accepts ``config``, ``per_message`` and ``message_bytes``.
  `(#10225) <https://github.com/PennyLaneAI/pennylane/pull/10225>`__

* Computing and differentiating the matrix of a :class:`~.SpecialUnitary` acting on more than
  five wires is now significantly faster.
  `(#10253) <https://github.com/PennyLaneAI/pennylane/pull/10253>`__

* :func:`~.math.binary_is_independent` now also accepts multiple vectors, stacked as the columns
  of a two-dimensional array, and returns a boolean array with one entry per vector.
  `(#10055) <https://github.com/PennyLaneAI/pennylane/pull/10055>`__
  `(#10727) <https://github.com/PennyLaneAI/pennylane/pull/10727>`__

* :func:`~.iterative_qpe` is now captured as a single :func:`~.capture.subroutine` instead of
  falling back to an unrolled ``qp.for_loop``.
  `(#10220) <https://github.com/PennyLaneAI/pennylane/pull/10220>`__

* Multi-controlled operators can now reuse a single :class:`~.TemporaryAND` ladder when enough
  zeroed work wires are available, reducing their decomposition gate counts.
  `(#10161) <https://github.com/PennyLaneAI/pennylane/pull/10161>`__

* Adds a ``qp.decomposition.all_decomps`` functions for finding all decompositions that might be hit by
  decomposing a gate to any gateset.
  `(#10187) <https://github.com/PennyLaneAI/pennylane/pull/10187>`__

* Added ``work_wires`` and ``work_wire_type`` arguments to :class:`~.GQSP` that are passed
  through to the controlled walk operator in its decomposition.
  `(#10184) <https://github.com/PennyLaneAI/pennylane/pull/10184>`__

* Added a decomposition of :class:`~.TemporaryAND` directly to four :math:`\pm\pi/8` PPRs and a
  decomposition of :class:`~.SingleExcitation` to two :math:`\pm\pi/4` and two arbitrary-angle PPRs.
  `(#10108) <https://github.com/PennyLaneAI/pennylane/pull/10108>`__

* Added decompositions of :class:`~.PauliX`, :class:`~.PauliY` and :class:`~.PauliZ` to
  :class:`~.PPR_2`, of :class:`~.S` to :class:`~.PPR_4`, of :class:`~.T` to :class:`~.PPR_8`
  (each with a global phase), and of :class:`~.MultiRZ` to :class:`~.PauliRot`.
  `(#10350) <https://github.com/PennyLaneAI/pennylane/pull/10350>`__

* :class:`~.FlipSign` now accepts ``work_wires``, which are forwarded to the multi-controlled
  :class:`~.Z` gate in its decomposition. Providing work wires substantially reduces the gate count.
  `(#10159) <https://github.com/PennyLaneAI/pennylane/pull/10159>`__

* Added a scalable unary iterator decomposition to ``QROM``. While this decomposition produces the
  same quantum circuit as the Select-SWAP decomposition with ``depth=1``, once ``Select`` is decomposed,
  the new rule uses a flat ``for_loop`` structure to represent the unary iteration, instead of
  recursion, making it scalable. Select-SWAP has been deactivated
  if ``depth==1 and len(work_wires)>=len(control_wires)-1``.
  Also replaced the usage of ``BasisState`` by the new ``MultiX`` template, because the intended
  bitflips are not applied to unconditionally zeroed qubits, which ``BasisState`` assumes.
  `(#10067) <https://github.com/PennyLaneAI/pennylane/pull/10067>`__

* Added ``Multiplexer`` and ``Multiplexor`` as aliases for :class:`~.Select`, and
  ``MultiplexedRotation`` and ``UniformlyControlledRotation`` as aliases for
  :class:`~.SelectPauliRot`.
  `(#9639) <https://github.com/PennyLaneAI/pennylane/pull/9639>`__

* Register a dispatch for ``np.delete`` to handle Numpy/JAX signature divergence.
  `(#10137) <https://github.com/PennyLaneAI/pennylane/pull/10137>`__

* ``DecompositionRule`` now wraps the target qfunc, preserving it's signature and docstring.
  `(#10144) <https://github.com/PennyLaneAI/pennylane/pull/10144>`__

* Reduced shot counts in ``default.clifford`` measurement tests to improve CI runtime.
  `(#10127) <https://github.com/PennyLaneAI/pennylane/pull/10127>`__

* :func:`~.SumOfSlatersPrep.required_register_sizes` now works with abstract ``indices`` as input,
  for which it returns an upper bound for the register sizes, across any set of indices of the
  provided length.
  `(#10084) <https://github.com/PennyLaneAI/pennylane/pull/10084>`__

  .. code-block:: pycon

      >>> num_wires = 8
      >>> num_entries = 16
      >>> indices = qp.typing.Int[num_entries]
      >>> qp.SumOfSlatersPrep.required_register_sizes(indices, num_wires)
      {'wires': 8, 'enumeration_wires': 4, 'identification_wires': 7, 'qrom_work_wires': 3, 'mcx_cache_wires': 6}

* ``SumOfSlaterPrep`` can now accept ``indicies=None`` for the purposes of resource estimation later on.
  `(#10143) <https://github.com/PennyLaneAI/pennylane/pull/10143>`__

* :class:`~.SumOfSlatersPrep` now caches the classical selection of bits from the input ``indices``,
  so that it is computed only once while the operator is constructed, its resources and work wires
  are computed, and its decomposition is traced during compilation.
  `(#10623) <https://github.com/PennyLaneAI/pennylane/pull/10623>`__

* :class:`~.IsingZZ`'s decomposition is now expressed as a :func:`~.change_op_basis` (``CNOT``
  compute/uncompute around the ``RZ``) instead of three bare gates. This lets PennyLane's generic
  ``C(ChangeOpBasis)`` rule automatically control only the ``RZ`` for any number of control wires,
  using fewer gates than the previous default of naively controlling every gate.
  `(#10059) <https://github.com/PennyLaneAI/pennylane/pull/10059>`__
  `(#10059) <https://github.com/PennyLaneAI/pennylane/pull/10015>`__

* Updated :class:`~.IsingXX`, :class:`~.IsingYY`,
  :class:`~.IsingXY`, :class:`~.MultiRZ`, :class:`~.PauliRot` and
  :class:`~.SingleExcitation` to use :func:`~.change_op_basis`, which enables more
  efficient controlled decompositions.
  `(#10118) <https://github.com/PennyLaneAI/pennylane/pull/10118>`__

* The decomposition of the adjoint of a :func:`~.change_op_basis` operator built from ``Operator2``
  operands now produces another basis-change operator with an inverted target, instead of three
  separate operators. This lets a controlled adjoint under program capture control only the target,
  rather than every gate of the compute and uncompute operators.
  `(#10568) <https://github.com/PennyLaneAI/pennylane/pull/10568>`__

* Coprocessor connection addresses are grouped on :class:`~pennylane2.Endpoint` as ``endpoint=qp.Endpoint(host, port)``, replacing the separate ``comm_host`` and ``oob_port`` fields.
  `(#10017) <https://github.com/PennyLaneAI/pennylane/pull/10017>`__

* Added decompositions of ``CNOT``, ``CZ``, ``CY``, and ``Hadamard`` directly to PPMs.
  `(#9865) <https://github.com/PennyLaneAI/pennylane/pull/9865>`__

* Added decompositions of :class:`~.SemiAdder` and its controlled versions using Pauli
  product rotations and measurements, available with capture or an active compiler.
  `(#10099) <https://github.com/PennyLaneAI/pennylane/pull/10099>`__

* Sorts the gate counts in the display of resources produced from decompositions.
  `(#9916) <https://github.com/PennyLaneAI/pennylane/pull/9916>`__

* Reduced the :class:`~.CNOT` overhead of :class:`~.SemiAdder` if the size of the first addend
  register, ``x_wires``, is smaller than the size of the second addend register, ``y_wires``.
  `(#9807) <https://github.com/PennyLaneAI/pennylane/pull/9807>`__

* Updated the decomposition of a controlled :class:`~.SemiAdder` to use one controlled :class:`~.CNOT`
  fewer if the first addend register ``x_wires`` is at least as large as the second addend register
  ``y_wires``. The same improvement is applied to the decomposition of :class:`~.OutSquare`.
  `(#10599) <https://github.com/PennyLaneAI/pennylane/pull/10599>`__

* Type aliases ``Int``, ``Float``, ``Complex``, ``Bool``, and ``Wire`` have been introduced to allow for intuitive
  abstract type notation.
  `(#9701) <https://github.com/PennyLaneAI/pennylane/pull/9701>`__
  `(#9724) <https://github.com/PennyLaneAI/pennylane/pull/9724>`__
  `(#10056) <https://github.com/PennyLaneAI/pennylane/pull/10056>`__

  .. code-block:: python

      from pennylane2.typing import Int, Float, Complex, Bool, Wire
      Int[2, 3]       # Abstract int array with shape (2, 3)
      Float           # Float scalar
      Complex[...]    # Abstract complex array with any shape
      Bool[-1, 3, 4]  # Abstract bool array with dynamic size for the first axis
      Wire[1]         # Single abstract wire
      Wire[4]         # Four abstract wires
      Wire[-1]        # Wire sequence with dynamic size

  For example, these abstract types can be used to do type-checking on concrete values:

  .. code-block:: pycon

      >>> isinstance(np.array(False), qp.typing.Bool)
      True
      >>> qp.typing.Bool[4]
      AbstractArray((4,), bool, weak_type=True)
      >>> isinstance(np.array(0+1.2j), qp.typing.Complex)
      True
      >>> qp.typing.Complex[-1, 2]
      AbstractArray((-1, 2), complex128, weak_type=True)
      >>> isinstance(qp.wires.Wires([0, 1]), qp.typing.Wire[2])
      True
      >>> qp.typing.Wire[2]
      AbstractWires(2)

* ``qp.draw`` now has improved drawing for dynamic wire allocation with ``qp.allocate``.
  `(#9545) <https://github.com/PennyLaneAI/pennylane/pull/9545>`__

* Data from :func:`~.analyze`, :func:`~pennylane.estimate`, and :func:`~.track` now have markdown formatting for IPython, improving their readability;
  particularly :class:`~.resource.CircuitSpecs` and :class:`~.resource.SpecsResources`.
  `(#9679) <https://github.com/PennyLaneAI/pennylane/pull/9679>`__
  `(#9585) <https://github.com/PennyLaneAI/pennylane/pull/9585>`__

* Added a decomposition of ``DiagonalQubitUnitary`` into a single ``RZ`` multiplexer, i.e.
  ``SelectPauliRot(..., rot_axis="Z")``, onto an auxiliary qubit. This is a particularly favourable
  decomposition when using phase-gradient based decompositions of multiplexers.
  `(#9593) <https://github.com/PennyLaneAI/pennylane/pull/9593>`__

* :func:`~pennylane2.draw` now renders :class:`~.SelectPauliRot` and :class:`~.QROM` with
  multiplexer selector symbols on the control wires and a Pauli rotation and a "QROM" label,
  respectively, on the target wire(s).
  `(#9604) <https://github.com/PennyLaneAI/pennylane/pull/9604>`__
  `(#9692) <https://github.com/PennyLaneAI/pennylane/pull/9692>`__

* ``AbstractArray`` and ``AbstractWires`` have been added to ``pennylane2.typing``. These will support
  a new method of having compressed operators for resource estimation and decomposition.
  `(#9385) <https://github.com/PennyLaneAI/pennylane/pull/9385>`__
  `(#9712) <https://github.com/PennyLaneAI/pennylane/pull/9712>`__
  `(#10032) <https://github.com/PennyLaneAI/pennylane/pull/10032>`__
  `(#10385) <https://github.com/PennyLaneAI/pennylane/pull/10385>`__
  `(#10744) <https://github.com/PennyLaneAI/pennylane/pull/10744>`__
  `(#10721) <https://github.com/PennyLaneAI/pennylane/pull/10721>`__

* ``Tracker`` now has a readable ``__repr__`` that displays all relevant internals
  (``active``, ``totals``, ``history``, ``latest``, ``persistent``, ``callback``).
  `(#9575) <https://github.com/PennyLaneAI/pennylane/pull/9575>`__

  .. code-block:: pycon

      >>> tracker = qp.Tracker()
      >>> tracker.update(a=2, b="b2", c=1)
      >>> print(tracker)
      Tracker(active=False, totals={'a': 2, 'c': 1}, history={'a': [2], 'b': ['b2'], 'c': [1]}, latest={'a': 2, 'b': 'b2', 'c': 1}, persistent=False, callback=None)

* :func:`~pennylane2.draw`, :func:`~pennylane2.draw_mpl`, and ``qp.specs`` now support
  ``functools.partial`` wrappers around supported circuit callables.
  `(#9595) <https://github.com/PennyLaneAI/pennylane/pull/9595>`__

* Updated the preprocessing of target state vectors for ``MottonenStatePreparation`` and
  ``MultiplexerStatePreparation`` to produce only ``RY`` rotation angles for real target state vectors
  that contain negative signs. This allows the preparation circuits to skip phase gates when the
  phases are purely real, i.e. :math:`\pm 1`.
  `(#9561) <https://github.com/PennyLaneAI/pennylane/pull/9561>`__

* :class:`~.MultiplexerStatePreparation` now has separate decomposition rules for real-valued and
  complex-valued state vectors, so that the resources of the real-valued rule do not include a
  :class:`~.DiagonalQubitUnitary`. :class:`~.SumOfSlatersPrep` and
  :class:`~.PartialUnaryStatePreparation` now pass real-valued coefficients on as a real-valued
  state vector to :class:`~.MultiplexerStatePreparation`, so that they benefit from this cheaper
  decomposition, also when the coefficients are traced. The new
  ``qp.math.is_complex_dtype`` and ``qp.math.get_abstract_and_cast_dtype`` functions support
  checking complex data types and selecting matching abstract and Python cast data types.
  `(#10288) <https://github.com/PennyLaneAI/pennylane/pull/10288>`__

* Instances of ``C(Prod)`` now have a significantly more efficient decomposition in terms of ``TemporaryAND`` operators when work wires are provided.

  For example, a controlled multi-target-``X`` operation previously decomposed as

  .. code-block:: text

      0: ──────────╭X─┤ ╭State
      1: ───────╭X─│──┤ ├State
      2: ────╭X─│──│──┤ ├State
      3: ─╭X─│──│──│──┤ ├State
      4: ─├●─├●─├●─├●─┤ ├State
      5: ─├●─├●─├●─├●─┤ ├State
      6: ─╰●─╰●─╰●─╰●─┤ ╰State

  With this upgrade, it decomposes into a ``TemporaryAND`` ladder and individual ``CNOT`` gates when work wires are available:

  .. code-block:: python

      @qp.transforms._tape_decompose(
          gate_set={"TemporaryAND":4, "Adjoint(TemporaryAND)":1, "MultiControlledX":7, "CNOT":1}
      )
      @qp.qnode(qp.device("default.qubit"))
      def qnode():
          qp.ctrl(qp.X(0) @ qp.X(1) @ qp.X(2) @ qp.X(3), control=[4, 5, 6], work_wires=[7, 8], work_wire_type="zeroed")
          return qp.state()

      print(qp.draw(qnode)())

  .. code-block:: text

      0: ────────────────╭X─────────┤ ╭State
      1: ─────────────╭X─│──────────┤ ├State
      2: ──────────╭X─│──│──────────┤ ├State
      3: ───────╭X─│──│──│──────────┤ ├State
      4: ─╭●────│──│──│──│───────●╮─┤ ├State
      5: ─├●────│──│──│──│───────●┤─┤ ├State
      6: ─│──╭●─│──│──│──│───●╮───│─┤ ├State
      7: ─╰⊕─├●─│──│──│──│───●┤──⊕╯─┤ ├State
      8: ────╰⊕─╰●─╰●─╰●─╰●──⊕╯─────┤ ╰State

  `(#9368) <https://github.com/PennyLaneAI/pennylane/pull/9368>`__

* Updated ``qp.registers`` to accept empty registers (e.g., `qp.registers({"algo_wires": 5, "work_wires": 0})).
  `(#9543) <https://github.com/PennyLaneAI/pennylane/pull/9543>`__
  `(#10756) <https://github.com/PennyLaneAI/pennylane/pull/10756>`__

* Removed instances of using the deprecated way to set shots on a device ``device(..., shots=...)``.
  `(#9495) <https://github.com/PennyLaneAI/pennylane/pull/9495>`__

* Added three decompositions of :class:`~.OutMultiplier` that use significantly fewer costly gates
  than the existing QFT-based decomposition, at the cost of more auxiliary wires.
  In addition added a new argument ``output_wires_zeroed`` to ``OutMultiplier`` that can be
  used to indicate ``output_wires`` to be in the :math:`|0\rangle` state, leading to cheaper
  decompositions.
  `(#8900) <https://github.com/PennyLaneAI/pennylane/pull/8900>`__

* Added a dispatcher for ``qp.pauli_measure`` to call ``catalyst.pauli_measure`` when qjit is enabled
  while using the non-capture workflow. This also added an alias for ``MidCircuitPauliMeasure`` for
  decomposition.
  `(#9506) <https://github.com/PennyLaneAI/pennylane/pull/9506>`__

* Added a decomposition of :class:`~.QROM` using ``qp.pauli_measure`` operators. This decomposition reduces
  the PPM count in the compilation pipeline.
  `(#9531) <https://github.com/PennyLaneAI/pennylane/pull/9531>`__
  `(#9853) <https://github.com/PennyLaneAI/pennylane/pull/9853>`__

* A more informative error message is raised when quantum functions without registered resource
  estimates are passed to the ``fixed_decomps`` and ``alt_decomps`` arguments of the :func:`~.transforms.decompose` transform.
  `(#9528) <https://github.com/PennyLaneAI/pennylane/pull/9528>`__

* The output of :func:`~.decomposition.inspect_decomps` and :func:`~.transforms.decomp_inspector` is
  now formatted for clearer visual inspection when used in a Jupyter notebook environment.
  `(#9518) <https://github.com/PennyLaneAI/pennylane/pull/9518>`__

* The Ross-Selinger decomposition method :func:`~.ops.rs_decomposition` when used with Catalyst
  no longer queues a Catalyst conditional operator, if the conditional predicate for whether a
  leading T gate exists is statically known, and the ``compile_without_static_conditionals`` flag
  in Catalyst is set. Instead, the static conditional will be evaluated at trace time, and only
  the correct branch will be queued.
  `(#9630) <https://github.com/PennyLaneAI/pennylane/pull/9630>`__
  `(#9648) <https://github.com/PennyLaneAI/pennylane/pull/9648>`__

* The ``DecompositionGraph`` now skips applying ``adjoint`` or ``ctrl`` to decomposition rules that
  contain mid-circuit measurements, also skips applying ``adjoint`` to decomposition rules that
  contain dynamic wire allocations.
  `(#9629) <https://github.com/PennyLaneAI/pennylane/pull/9629>`__

* :class:`~.Adder` now registers an additional QFT-free, carry-ripple decomposition rule that avoids
  the arbitrarily precise rotations of the existing QFT-based decomposition and supports an arbitrary
  modulus. Its multi-controlled gates reuse the remaining register wires as borrowed work wires for a
  cheaper decomposition, and the graph-based decomposition system automatically selects the cheaper rule.
  `(#9698) <https://github.com/PennyLaneAI/pennylane/pull/9698>`__

* :func:`~pennylane2.apply` is now compatible with program capture.
  `(#9831) <https://github.com/PennyLaneAI/pennylane/pull/9831>`__
  `(#10103) <https://github.com/PennyLaneAI/pennylane/pull/10103>`__

* Implemented the ``__str__`` of ``Wires`` to display the wire labels as a list.
  `(#9860) <https://github.com/PennyLaneAI/pennylane/pull/9860>`__

* :func:`~pennylane2.pauli_decompose` is significantly faster for SciPy sparse inputs. Nonzero entries are
  grouped by their ``row ^ col`` XOR-difference and each group is resolved with a single fast
  Walsh-Hadamard transform, following `Georges et al. <https://doi.org/10.1088/1367-2630/adb44d>`__,
  giving order-of-magnitude speedups for sparse and structured operators.
  `(#9728) <https://github.com/PennyLaneAI/pennylane/pull/9728>`__

* :class:`~.PartialUnaryStatePreparation` now uses a Clifford-only isometry for affine binary supports and avoids oversized PUI batch estimates.
  `(#9947) <https://github.com/PennyLaneAI/pennylane/pull/9947>`__

* Added the ``MultiX`` template which conditionally applies ``PauliX`` gates across target wires according
  to a bitstring array.
  `(#10033) <https://github.com/PennyLaneAI/pennylane/pull/10033>`__
  `(#10073) <https://github.com/PennyLaneAI/pennylane/pull/10073>`__
  `(#10079) <https://github.com/PennyLaneAI/pennylane/pull/10079>`__
  `(#10098) <https://github.com/PennyLaneAI/pennylane/pull/10098>`__
  `(#10154) <https://github.com/PennyLaneAI/pennylane/pull/10154>`__

* ``Wires.all_wires`` can now handle a list with mixed ``Wires`` and ``AbstractWires`` instances.
  `(#10223) <https://github.com/PennyLaneAI/pennylane/pull/10223>`__

* ``qp.add_decomps`` no longer raises an error when the new decomposition rule is the exact same
  object as an existing one. An error is still raised if the new rule has the same name as an
  existing rule, but is a different object to the rule with that name.
  `(#10282) <https://github.com/PennyLaneAI/pennylane/pull/10282>`__

* :class:`~.GQSP` now accepts a ``shift`` argument that multiplies the encoded polynomial by
  :math:`U^{\text{shift}}`. A negative shift (e.g. to encode Laurent polynomials) is absorbed into the
  controlled unitaries at no extra cost, by replacing ``ctrl(U, control_values=[0])`` with
  ``ctrl(adjoint(U), control_values=[1])``.
  `(#10305) <https://github.com/PennyLaneAI/pennylane/pull/10305>`__

* A new :mod:`pennylane2.testing` module collects utilities for testing code built with PennyLane.

  - :func:`qp.testing.assert_valid <pennylane2.testing.assert_valid>` replaces ``qp.ops.functions.assert_valid``.
  - :func:`qp.testing.assert_valid_decomp_rule <pennylane2.testing.assert_valid_decomp_rule>` replaces the private ``_test_decomposition_rule``.
  - A new :func:`qp.testing.assert_decomposable <pennylane2.testing.assert_decomposable>` is added.
  - A new :func:`qp.testing.decomp_rule_to_tape <pennylane2.testing.decomp_rule_to_tape>` records the
    operations produced by a decomposition rule as a tape.
  - :func:`qp.testing.plxpr_to_tape <pennylane2.testing.plxpr_to_tape>` replaces ``qp.tape.plxpr_to_tape``.
  - New :func:`qp.testing.assert_eqn_matches_op <pennylane2.testing.assert_eqn_matches_op>`,
    :func:`qp.testing.extract_all_primitives <pennylane2.testing.extract_all_primitives>`, and
    :func:`qp.testing.find_eqns <pennylane2.testing.find_eqns>` help inspect captured programs.

  `(#10293) <https://github.com/PennyLaneAI/pennylane/pull/10293>`__
  `(#10306) <https://github.com/PennyLaneAI/pennylane/pull/10306>`__
  `(#10335) <https://github.com/PennyLaneAI/pennylane/pull/10335>`__
  `(#10342) <https://github.com/PennyLaneAI/pennylane/pull/10342>`__
  `(#10360) <https://github.com/PennyLaneAI/pennylane/pull/10360>`__

* :func:`~.workflow.get_compile_pipeline` now supports ``level="device"``, ``"all-user"``,
  ``"all"``, and a ``Sequence`` of levels for :func:`~.qjit`'d QNodes. The
  ``level`` argument of :func:`~.analyze` accepts the same values, including ``slice``.
  :func:`~pennylane2.estimate` starts at ``level="top"`` and uses ``target`` to select a
  single compilation stage or gate set. :func:`~.track` runs at ``level="device"``.
  See :func:`~.workflow.get_compile_pipeline` for the shared level semantics.
  `(#10452) <https://github.com/PennyLaneAI/pennylane/pull/10452>`__

* The levels printed by :func:`~.analyze` are now labelled ``After <pass name>`` (e.g.,
  ``Level: After merge-rotations``), since they describe the circuit after that pass has been
  applied. The keys of ``CircuitSpecs.resources`` are unchanged.
  `(#10493) <https://github.com/PennyLaneAI/pennylane/pull/10493>`__

Labs: a place for unified and rapid prototyping of research software 🧪
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* The Phox module has been renamed to ``tcdq`` (Train Classical, Deploy Quantum) and now supports qudit systems of arbitrary dimension.
  `(#9745) <https://github.com/PennyLaneAI/pennylane/pull/9745>`__

* Added a factory :func:`~.labs.transforms.make_crz_to_phase_gradient_decomp` for phase gradient
  decompositions of :class:`~.CRZ`, as described
  `in the compilation hub <https://pennylane.ai/compilation/phase-gradient/c-control-rotations>`__.
  `(#9750) <https://github.com/PennyLaneAI/pennylane/pull/9750>`__

* Added resource templates for arithmetic operators which include :class:`~.labs.estimator_beta.templates.LabsAdder`, :class:`~.labs.estimator_beta.templates.LabsPhaseAdder`,
  :class:`~.labs.estimator_beta.templates.LabsOutAdder`, :class:`~.labs.estimator_beta.templates.ClassicalMultiplier`, :class:`~.labs.estimator_beta.templates.LabsMultiplier`,
  :class:`~.labs.estimator_beta.templates.LabsModExp`.
  `(#9390) <https://github.com/PennyLaneAI/pennylane/pull/9390>`__

* Updated the ``make_selectpaulirot_to_phase_gradient_decomp`` decomposition rule factory to have
  the decomposition rule validate the number of available work wires against the needed work wires
  to use unary iteration in the decomposition of the used ``QROM`` operation for the specified
  number of control wires/angles.
  `(#9655) <https://github.com/PennyLaneAI/pennylane/pull/9655>`__

* Updated the ``make_selectpaulirot_to_phase_gradient_decomp`` and ``make_rz_to_phase_gradient_decomp``
  decomposition rule factories to be compatible with program capture.
  `(#9537) <https://github.com/PennyLaneAI/pennylane/pull/9537>`__
  `(#9481) <https://github.com/PennyLaneAI/pennylane/pull/9481>`__

* TCDQ now supports workflows with qudits of non-uniform dimensions.
  `(#9935) <https://github.com/PennyLaneAI/pennylane/pull/9935>`__

* TCDQ qudit MMD loss function now supports phase layers.
  `(#10035) <https://github.com/PennyLaneAI/pennylane/pull/10035>`__

* Update phase gradient transforms to use ``BasisState`` instead of ``BasisEmbedding``.
  This is an improvement as the latter is not consistently dispatched to ``C(BasisState)`` in ``controlled_resource_rep``, which
  led to compilation errors when using the old Catalyst frontend ``catalyst.device.decomposition.catalyst_decompose``.
  `(#9493) <https://github.com/PennyLaneAI/pennylane/pull/9493>`__

* Created a new ``labs.estimator_beta.SelectCopyQROM`` resource operator which uses an optimal
  decomposition to estimate the cost for QROM.
  `(#9500) <https://github.com/PennyLaneAI/pennylane/pull/9500>`__
  `(#9516) <https://github.com/PennyLaneAI/pennylane/pull/9516>`__

  .. code-block:: pycon

      >>> import pennylane2.labs.estimator_beta as qre
      >>>
      >>> qrom_op = qre.SelectCopyQROM(
      ...     num_bitstrings = 10**8,
      ...     size_bitstring = 8,
      ...     available_dirty_aux = 300,
      ... )
      >>>
      >>> print(qre.estimate(qrom_op))
      --- Resources: ---
      Total wires: 308
        algorithmic wires: 35
        allocated wires: 273
          zero state: 273
          any state: 0
      Total gates : 4.781E+8
        'Toffoli': 3.520E+6,
        'CNOT': 4.570E+8,
        'X': 7.036E+6,
        'Hadamard': 1.055E+7

* Added the :mod:`pennylane2.labs.profiler` which allows users to profile the quantum resources required for
  their quantum workflows. This contains core functions and classes such as
  :class:`~.pennylane2.labs.profiler.ProfileNode`, :func:`~.pennylane2.labs.profiler.profile`, and
  :func:`~.pennylane2.labs.profiler.export_flame_graph_data`.
  `(#9546) <https://github.com/PennyLaneAI/pennylane/pull/9546>`__

  .. code-block:: pycon

      >>> import pennylane2.labs.estimator_beta as qre
      >>> from pennylane2.labs.profiler import profile, export_flame_graph_data
      >>> def circuit():
      ...     for w in range(5):
      ...         qre.Hadamard()
      ...         qre.RZ(1e-9)
      ...
      ...     qre.QPE(qre.RX(precision=1e-3), 4)
      ...     qre.QFT(4)
      >>>
      >>> gate_set = {"T", "Hadamard", "CNOT"}
      >>> res_profile, resources = profile(circuit, gate_set)()
      >>> print(resources)
      --- Resources: ---
       Total wires: 5
         algorithmic wires: 5
         allocated wires: 0
           zero state: 0
           any state: 0
       Total gates : 2.041E+3
         'T': 1.972E+3,
         'CNOT': 44,
         'Hadamard': 25
      >>> extracted_info = export_flame_graph_data(res_profile)
      >>> ids, names, values, parents = extracted_info
      >>> print(names[:5])  # just the first 5 entries
      ['circuit', 'Hadamard [x5]', 'RZ [x5]', 'T [x220]', 'QPE(RX, 4, adj_qft=None)']

* Performance of the Trotter error module is improved by introducing a novel algorithm for
  computing the Baker-Campbell-Hausdorff formula.
  `(#9608) <https://github.com/PennyLaneAI/pennylane/pull/9608>`__

* Added an optional parameter ``phase_fn`` to ``QuditCircuitConfig`` which enables the inclusion of
  a phase layer with trainable weights to a qudit IQP circuit.
  `(#9826) <https://github.com/PennyLaneAI/pennylane/pull/9826>`__

* Added a new fragmentation scheme for the vibronic Hamiltonian Trotter error workflow.
  `(#9813) <https://github.com/PennyLaneAI/pennylane/pull/9813>`__

* Added a class :class:`~.pennylane2.labs.estimator_beta.ResourceQfunc` and a function
  :func:`~.pennylane2.labs.estimator_beta.mark_subroutine` which allow users to easily define their own
  resource operators from their quantum functions.
  `(#9764) <https://github.com/PennyLaneAI/pennylane/pull/9764>`__

* Performance gains for qubit workflows in the TCDQ module. The new
  ``CircuitConfig.max_memory_gb`` option bounds the temporary memory (in GB) used by the
  phase computation; gates are processed in blocks sized from this budget.
  `(#10246) <https://github.com/PennyLaneAI/pennylane/pull/10246>`__

* TCDQ qudit workflows now accept gates in a sparse representation.
  `(#10317) <https://github.com/PennyLaneAI/pennylane/pull/10317>`__

* Added optional parameter ``max_memory`` to ``QuditCircuitConfig`` which allows users to control
  the peak memory usage during the phase difference computation.
  `(#10337) <https://github.com/PennyLaneAI/pennylane/pull/10337>`__

Breaking changes 💔
~~~~~~~~~~~~~~~~~~~

* ``qp.math.grad`` and ``qp.math.jacobian`` have been removed. For JAX inputs, use
  :class:`~pennylane2.grad` and :class:`~pennylane2.jacobian`. For PyTorch inputs, use
  ``torch.autograd``.
  `(#10877) <https://github.com/PennyLaneAI/pennylane/pull/10877>`__

  .. code-block:: pycon

      >>> import jax.numpy as jnp
      >>> float(qp.grad(lambda value: value**2)(jnp.array(2.0)))
      4.0
      >>> float(qp.jacobian(lambda value: value**2)(jnp.array(2.0)))
      4.0

* Wire labels now *must* be non-negative integers. This brings the package in agreement with the restrictions
  of catalyst. Examples of values that are no longer supported as wire labels are ``-1``, ``1.0``, ``"my_wire"``,
  or any custom hashable class.
  `(#10794) <https://github.com/PennyLaneAI/pennylane/pull/10794>`__
  
* Removed the ``final_transform`` argument from ``qp.transform``, the ``is_final_transform``
  property from ``Transform`` and ``BoundTransform``, and ``CompilePipeline.has_final_transform``.
  Unpacking a ``BoundTransform`` now yields four values
  ``(tape_transform, args, kwargs, is_informative)``.
  `(#10812) <https://github.com/PennyLaneAI/pennylane/pull/10812>`__

* The ``pennylane2.numpy`` module (``qp.numpy``) has been removed, including the ``autograd`` package dependency; its Autograd-backed
  ``tensor`` class with the ``requires_grad`` attribute and its ``fft``, ``linalg`` and ``random``
  wrappers have been removed. Use standard NumPy for non-differentiable data, and :func:`~.grad` or :func:`~.jacobian` for differentiable data. Additionally, ``qp.math.unwrap`` no longer accepts ``max_depth`` and ``qp.exceptions.NonDifferentiableError`` has been removed.
  `(#10633) <https://github.com/PennyLaneAI/pennylane/pull/10633>`__

* Legacy devices no longer support ``diff_method="backprop"``. The ``LegacyDeviceFacade`` no longer
  reads the ``passthru_interface`` and ``passthru_devices`` capabilities, and ``diff_method="best"``
  on a legacy device now resolves to ``"device"`` or ``"parameter-shift"``.
  `(#10759) <https://github.com/PennyLaneAI/pennylane/pull/10759>`__

* Applying ``qp.gradients.param_shift`` or ``qp.gradients.finite_diff`` directly to a QNode now
  raises a ``TransformError``. Set ``diff_method="parameter-shift"`` or ``diff_method="finite-diff"``
  on the QNode and differentiate it with your autodifferentiation framework. The
  ``classical_cotransform`` and ``use_argnum_in_expand`` options for custom transforms have been removed.
  `(#10792) <https://github.com/PennyLaneAI/pennylane/pull/10792>`__

* Removed ``qp.metric_tensor``, ``qp.adjoint_metric_tensor`` and their aliases in ``qp.gradients``,
  along with ``qp.gradients.classical_fisher``, ``qp.gradients.quantum_fisher``,
  ``qp.gradients.param_shift_hessian``, ``qp.gradients.spsa_grad`` and ``qp.gradients.hadamard_grad``.
  QNodes no longer accept ``"spsa"``, ``"hadamard"``, ``"reversed-hadamard"``, ``"direct-hadamard"``
  or ``"reversed-direct-hadamard"`` as a ``diff_method``.
  `(#10772) <https://github.com/PennyLaneAI/pennylane/pull/10772>`__

* ``qp.specs`` has been removed. Use :func:`~.track` to execute a ``qjit``-compiled QNode and obtain
  its device-level resources, or :func:`~.analyze` to estimate its resources at any ``level``
  without executing it. The ``compute_depth`` option has no replacement; :func:`~.track` always
  computes the circuit depth.
  `(#10640) <https://github.com/PennyLaneAI/pennylane/pull/10640>`__

  .. code-block:: pycon

      # before
      >>> qp.specs(circuit)(x)  # doctest: +SKIP
      >>> qp.specs(circuit, level=1)(x)  # doctest: +SKIP

      # after
      >>> _, circuit_specs = qp.track(circuit)(x)  # doctest: +SKIP
      >>> qp.analyze(circuit, level=1)(x)  # doctest: +SKIP


* The ``"tree-traversal"`` mid-circuit measurement method (``MCM_METHOD.TREE_TRAVERSAL``) has been
  removed, along with ``mcm_method="device"`` support on ``default.qubit``. Use
  ``mcm_method="deferred"`` or ``mcm_method="one-shot"`` instead.
  `(#10643) <https://github.com/PennyLaneAI/pennylane/pull/10643>`__

* Removed ``qp.CircuitGraph``, the ``pennylane2.circuit_graph`` module, and
  ``QuantumScript.graph``. Metric tensors, gradient transforms, and resource depth
  calculations remain available.
  `(#10602) <https://github.com/PennyLaneAI/pennylane/pull/10602>`__

* Catalyst (``pennylane-catalyst``) is now a required dependency of PennyLane on supported
  platforms (Linux ``x86_64``/``aarch64`` and macOS ``arm64``). Installing PennyLane on these
  platforms automatically installs Catalyst and its dependencies.
  `(#10547) <https://github.com/PennyLaneAI/pennylane/pull/10547>`__

* The development distribution and Python module are now ``pennylane2``,
  starting at version ``2.0.0-dev0``. Update imports to ``import pennylane2 as qp``.
  Plugins must register under the ``pennylane2`` entry-point groups.
  The device test command is now ``pl2-device-test``.
  Serialized objects containing Classic module paths are not migrated automatically.
  Importing PennyLane2 after Classic raises an error; use separate virtual environments, processes, or kernels.

* :class:`~.QuantumTape` has now been removed. :class:`pennylane2.core.QuantumScript` use is now fully
  required.
  `(#10573) <https://github.com/PennyLaneAI/pennylane/pull/10573/>`__

  .. code-block:: pycon

      # before
      >>> with qp.tape.QuantumTape() as tape:  # doctest: +SKIP
      ...     qp.X(0)
      ...     qp.probs()

  .. code-block:: python

      # after
      qp.core.QuantumScript([qp.X(0)], [qp.probs()])

      with qp.core.queuing.AnnotatedQueue() as queue:
          qp.X(0)
          qp.probs()
      qp.core.QuantumScript.from_queue(queue)

* The public decomposition functions ``one_qubit_decomposition``,
  ``two_qubit_decomposition``, ``multi_qubit_decomposition``, ``ctrl_decomp_bisect``,
  and ``ctrl_decomp_zyz`` have moved from ``pennylane2.ops`` to
  ``pennylane2.decomposition_rules``.
  `(#10596) <https://github.com/PennyLaneAI/pennylane/pull/10596>`__
  `(#10610) <https://github.com/PennyLaneAI/pennylane/pull/10610>`__
  `(#10627) <https://github.com/PennyLaneAI/pennylane/pull/10627>`__

* :func:`~.sign_expand` now requires `controls` wires instead of defaulting to ``("Hadamard", "Target")``
  as string wires will no longer be supported.
  `(#10592) <https://github.com/PennyLaneAI/pennylane/pull/10592>`__

* The ``pennylane2.noise`` module has been removed, including ``NoiseModel``,
  ``add_noise``, ``insert``, noise mitigation transforms (``mitigate_with_zne``,
  ``fold_global``, ``poly_extrapolate``, ``richardson_extrapolate``,
  ``exponential_extrapolate``), and ``from_qiskit_noise``. Noise channels such as
  :class:`~.AmplitudeDamping` are unaffected.
  `(#10593) <https://github.com/PennyLaneAI/pennylane/pull/10593>`__

* Removed the ``pennylane2.queuing`` shim. Import directly from
  ``pennylane2.core.queuing``; ``qp.queuing`` now refers to that module.
  Use ``qp.apply`` instead of ``qp.queuing.apply``.
  `(#10582) <https://github.com/PennyLaneAI/pennylane/pull/10582>`__

* :class:`~.QROM` no longer takes a ``clean`` argument and no longer has a Select-SWAP
  decomposition, which is available for :class:`~.QROMLoad` and :class:`~.SelectSwap` instead.
  See the corresponding entry under "New features" for when to use which of the three operators.
  `(#10443) <https://github.com/PennyLaneAI/pennylane/pull/10443>`__

* Decomposition rules can be named using the optional ``name`` argument of
  :func:`~pennylane2.register_resources`. Names cannot start with an underscore.
  Built-in decomposition rules use short strategy names, such as
  ``"to_cnot"`` for ``SWAP``, available through
  ``qp.list_decomps(qp.SWAP)["to_cnot"]`` and ``fixed_decomps={qp.SWAP: "to_cnot"}``.
  `(#10492) <https://github.com/PennyLaneAI/pennylane/pull/10492>`__
  `(#10566) <https://github.com/PennyLaneAI/pennylane/pull/10566>`__

* Removes :class:`pennylane2.tape.OperationRecorder`. Use :class:`~.AnnotatedQueue` instead.
  [(#10574)](https://github.com/PennyLaneAI/pennylane/pull/10574)

* :func:`~.workflow.get_compile_pipeline` now returns the compile pipeline(s) directly: use
  ``get_compile_pipeline(qnode, level)`` instead of
  ``get_compile_pipeline(qnode, level)(*args, **kwargs)``. The device preprocessing transforms
  are shown as a single ``Device Preprocessing`` level, and ``level="gradient"`` is no longer
  supported. Printed :class:`~.CompilePipeline` transforms are numbered from ``[0]``,
  and ``"all-user"`` can no longer be used as a marker label. :func:`~.analyze`,
  :func:`~pennylane2.estimate`, and :func:`~.track` use the same level validation as
  :func:`~.workflow.get_compile_pipeline`. A negative or out-of-range ``int`` level, a ``set``
  of levels, or a generator of levels raises a ``ValueError``. A marker at the end of the
  selected transforms is kept. :func:`~.workflow.get_compile_pipeline` now only accepts
  :func:`~.qjit`'d QNodes. For an uncompiled QNode, use ``qnode.compile_pipeline`` for the user
  transforms or :func:`~.workflow.construct_batch` to inspect the tapes at the gradient or
  device level.
  `(#10452) <https://github.com/PennyLaneAI/pennylane/pull/10452>`__

* Pauli data and arithmetic are being separated from operator construction to remove
  the circular dependency between ``pennylane2.ops`` and ``pennylane2.pauli``.
  This involves the following breaking changes:

  - ``PauliWord.operation()`` and ``PauliSentence.operation()`` have been replaced by
    :func:`~pennylane2.pauli.to_operator`.
    `(#10483) <https://github.com/PennyLaneAI/pennylane/pull/10483>`__

    .. code-block:: pycon

        >>> from pennylane2.core.operator import Operator
        >>> word = qp.pauli.PauliWord({0: "X", 1: "Z"})
        >>> word_op = qp.pauli.to_operator(word)
        >>> isinstance(word_op, Operator)
        True
        >>> word_op
        X(0) @ Z(1)
        >>> sentence = qp.pauli.PauliSentence({word: 2.0})
        >>> sentence_op = qp.pauli.to_operator(sentence)
        >>> isinstance(sentence_op, Operator)
        True
        >>> sentence_op
        2.0 * (X(0) @ Z(1))

    The ``identity_wires`` argument replaces ``wire_order`` and assigns wires to
    identity terms, including the identity used to represent zero.

  - ``PauliWord`` and ``PauliSentence`` now live in ``pennylane2.core.pauli``; their
    existing imports from ``pennylane2.pauli`` remain available. Their ``commutator``
    methods now accept only Pauli words and sentences. For mixed operator inputs,
    use ``qp.commutator(pauli_value, operator, pauli=True)``.
    `(#10484) <https://github.com/PennyLaneAI/pennylane/pull/10484>`__

* ``qp.ops.MidMeasure(...).name`` and resource names now use ``"MidMeasure"`` instead of
  ``"MidMeasureMP"``. Update raw device operation names and comparisons; the deprecated
  Python import and ``GateSet`` alias remain supported.
  `(#10457) <https://github.com/PennyLaneAI/pennylane/pull/10457>`__

* ``qp.ctrl`` now constructs symbolic controlled operators without dispatching to specialized
  gates such as ``CNOT`` or ``CRX``. Decomposition rules have been updated accordingly.
  `(#10395) <https://github.com/PennyLaneAI/pennylane/pull/10395>`__

* The ``pennylane2.kernels`` module has been removed. This includes ``kernel_matrix``,
  ``square_kernel_matrix``, ``polarity``, ``target_alignment``, ``threshold_matrix``,
  ``displace_matrix``, ``flip_matrix``, ``closest_psd_matrix`` and
  ``mitigate_depolarizing_noise``. The ``kernels`` installation extra has also been removed.
  `(#10402) <https://github.com/PennyLaneAI/pennylane/pull/10402>`__

* The ``pennylane2.qnn`` module has been removed, including ``TorchLayer``.
  ``pennylane2.qnn.iqp_expval`` has been moved to :mod:`pennylane2.math` and is
  available as :func:`pennylane2.math.iqp_expval`.
  `(#10247) <https://github.com/PennyLaneAI/pennylane/pull/10247>`__

* Renamed ``qp.math.is_abstract`` to ``qp.math.is_tracer`` to distinguish traced tensors
  from PennyLane abstract input descriptors. The function's behavior is unchanged.
  Downstream callers must use ``qp.math.is_tracer``; the old name is no longer available.
  `(#10374) <https://github.com/PennyLaneAI/pennylane/pull/10374>`__
  `(#10376) <https://github.com/PennyLaneAI/pennylane/pull/10376>`__

* ``qp.ops.functions.assert_valid`` has been removed. Use :func:`~.testing.assert_valid` instead.
  The private ``_test_decomposition_rule`` has been removed; use :func:`~.testing.assert_valid_decomp_rule`.
  `(#10342) <https://github.com/PennyLaneAI/pennylane/pull/10342>`__

* The ``lazy`` argument has been removed from ``qp.adjoint``. Adjoint construction is
  always symbolic. Remove ``lazy=True``; replace ``lazy=False`` with a direct known
  inverse (for example, ``qp.RX(-theta, wires=0)``) or explicitly simplify with
  ``qp.simplify(qp.adjoint(op))``.
  `(#10371) <https://github.com/PennyLaneAI/pennylane/pull/10371>`__
  `(#10394) <https://github.com/PennyLaneAI/pennylane/pull/10394>`__

* ``qp.tape.plxpr_to_tape`` and ``qp.tape.plxpr_conversion.plxpr_to_tape`` have been removed.
  Use :func:`~.testing.plxpr_to_tape` instead.
  `(#10360) <https://github.com/PennyLaneAI/pennylane/pull/10360>`__

* The ``qp.Backline.backline`` alias of ``qp.Backline.placement`` has been removed. Use ``placement``.
  `(#10353) <https://github.com/PennyLaneAI/pennylane/pull/10353>`__

* :func:`~.transforms.decompose` is now a pass-only transform that always dispatches to Catalyst's
  ``graph_decomposition`` under :func:`~.qjit`. The previous tape-based implementation is
  available as :func:`~.transforms._tape_decompose`.
  `(#10304) <https://github.com/PennyLaneAI/pennylane/pull/10304>`__

* Tensorflow and tensorflow-autograph interfaces are removed.
  `(#10229) <https://github.com/PennyLaneAI/pennylane/pull/10229>`__

* The ``pennylane2.pulse`` module has been removed. This includes ``ParametrizedHamiltonian`` and
  ``ParametrizedEvolution``, as well as the ``stoch_pulse_grad`` and ``pulse_odegen``
  pulse-level gradient transforms.
  `(#10238) <https://github.com/PennyLaneAI/pennylane/pull/10238>`__

* :class:`~.IQPEmbedding`'s ``pattern`` argument now lists pairs of *indices into* ``wires``,
  rather than wire labels. This matches the ``pattern`` argument of :class:`~.IQP`.
  It is a dynamic ``(K, 2)`` integer
  tensor. The default all-pairs pattern is unchanged.
  To entangle the first and third of ``wires=["z", "a", "k"]``, pass ``pattern=[[0, 2]]``
  (previously ``pattern=[["z", "k"]]``).
  `(#10221) <https://github.com/PennyLaneAI/pennylane/pull/10221>`__

* :class:`~.QuantumPhaseEstimation` now only accepts an :class:`~.Operator` as the ``unitary``, and the
  ``target_wires`` argument has been removed. The target wires are the wires of ``unitary``.
  To use a unitary matrix, wrap it in a :class:`~.QubitUnitary`:

  .. code-block:: python3

      # Before (no longer supported):
      # qp.QuantumPhaseEstimation(matrix, target_wires=[0], estimation_wires=[1, 2])

      # After:
      qp.QuantumPhaseEstimation(qp.QubitUnitary(matrix, wires=[0]), estimation_wires=[1, 2])

  `(#10209) <https://github.com/PennyLaneAI/pennylane/pull/10209>`__

* The ``pennylane2.qaoa`` module has been removed. This includes the mixer Hamiltonians
  (``x_mixer``, ``xy_mixer``, ``bit_flip_mixer``), the cost Hamiltonians (``maxcut``,
  ``max_independent_set``, ``min_vertex_cover``, ``max_clique``, ``max_weight_cycle``,
  ``bit_driver``, ``edge_driver``), the ansatz layers (``cost_layer``, ``mixer_layer``) and the
  ``pennylane2.qaoa.cycle`` helpers. :class:`~.QAOAEmbedding` is unaffected.
  `(#10249) <https://github.com/PennyLaneAI/pennylane/pull/10249>`__

* Removed the ``qp.fourier`` module. This includes ``circuit_spectrum``, ``coefficients``,
  ``qnode_spectrum``, ``mark``, ``get_spectrum``, ``join_spectra`` and the
  ``qp.fourier.visualize`` plotting functions. Also, ``qp.fourier.reconstruct`` has moved to
  ``pennylane2.optimize.reconstruct``.
  `(#10212) <https://github.com/PennyLaneAI/pennylane/pull/10212>`__

* ZX transforms now require ``pyzx>=0.10``. Upgrade with ``pip install 'pyzx>=0.10'``.
  `(#10121) <https://github.com/PennyLaneAI/pennylane/pull/10121>`__

* The ``__repr__`` of :class:`~.MultiControlledX` now also reports ``work_wires`` and
  ``work_wire_type`` when work wires are provided, instead of only ``wires`` and non-trivial
  ``control_values``.
  `(#10190) <https://github.com/PennyLaneAI/pennylane/pull/10190>`__

* Jax 0.7.1 is now a hard requirement for PennyLane.
  `(#10192) <https://github.com/PennyLaneAI/pennylane/pull/10192>`__

* :class:`~.GlobalPhase` no longer accepts the ``wires`` argument in order to mirror its MLIR lowered operation.
  `(#9992) <https://github.com/PennyLaneAI/pennylane/pull/9992>`__

* :class:`~.BasisState` no longer allows integers as input. Instead, ``~.math.int_to_binary`` should be used to preprocess
  the input in order to convert it to a binary array.
  `(#9933) <https://github.com/PennyLaneAI/pennylane/pull/9933>`__
  `(#10038) <https://github.com/PennyLaneAI/pennylane/pull/10038>`__

* Renamed the ``data`` argument of :class:`~pennylane2.QROM`, :class:`~pennylane2.BBQRAM`, :class:`~pennylane2.HybridQRAM`,
  and :class:`~pennylane2.SelectOnlyQRAM` to ``bitstrings``.
  `(#10010) <https://github.com/PennyLaneAI/pennylane/pull/10010>`__

* :class:`~.BasisEmbedding` is now a direct alias of :class:`~.BasisState`.
  `(#9980) <https://github.com/PennyLaneAI/pennylane/pull/9980>`__

* Moved phase gradient decomposition rules for ``RZ``, ``CRZ`` and ``SelectPauliRot`` from ``labs`` to ``pennylane2/transforms/decompositions``.
  `(#9928) <https://github.com/PennyLaneAI/pennylane/pull/9928>`__
  `(#10351) <https://github.com/PennyLaneAI/pennylane/pull/10351>`__

* All functionality related to qutrits/qudits has been removed. Qudit functionality in :mod:`pennylane2.labs`
  still remains.
  `(#9867) <https://github.com/PennyLaneAI/pennylane/pull/9867>`__

* The ``pennylane2.qcut`` module has been removed, including ``cut_circuit``,
  ``cut_circuit_mc``, and the ``WireCut`` operator.
  `(#10235) <https://github.com/PennyLaneAI/pennylane/pull/10235>`__

* Removes ``qp.Configuration`` and the ability to pass a ``config`` to ``pennylane2.device``.
  `(#9879) <https://github.com/PennyLaneAI/pennylane/pull/9879>`__
  `(#9931) <https://github.com/PennyLaneAI/pennylane/pull/9931>`__

* Removes all Continuous Variable (CV) code. This includes ``CV``, ``CVOperation``, ``CVObservable``,
  ``DefaultGaussian``, ``qp.gradients.param_shift_cv``, ``qp.Rotation``, ``qp.Squeezing``, ``qp.Displacement``,
  ``qp.Beamsplitter``, ``qp.TwoModeSqueezing``, ``qp.QuadraticPhase``, ``qp.ControlledAddition``, ``qp.ControlledPhase``,
  ``qp.Kerr``, ``qp.CrossKerr``, ``qp.CubicPhase``, ``qp.InterferometerUnitary``, ``qp.CoherentState``,
  ``qp.SqueezedState``, ``qp.DisplacedSqueezedState``, ``qp.ThermalState``, ``qp.GaussianState``, ``qp.FockState``,
  ``qp.FockStateVector``, ``qp.FockDensityMatrix``, ``qp.CatState``, ``qp.NumberOperator``, ``qp.TensorN``,
  ``qp.QuadX``, ``qp.QuadP``, ``qp.QuadOperator``, ``qp.PolyXP``, ``qp.FockStateProjector``,
  ``qp.DisplacementEmbedding``, ``qp.SqueezingEmbedding``, ``qp.CVNeuralNetLayers``, and ``qp.Interferometer``.
  `(#9869) <https://github.com/PennyLaneAI/pennylane/pull/9869>`__
  `(#10236) <https://github.com/PennyLaneAI/pennylane/pull/10236>`__

* Support for Python 3.11 has been dropped. PennyLane now requires Python 3.12 or later.
  `(#9700) <https://github.com/PennyLaneAI/pennylane/pull/9700>`__

* Leftover Python 3.9 support branch has been removed.
  `(#9716) <https://github.com/PennyLaneAI/pennylane/pull/9716>`__

* The :attr:`~.Operator.data` property is now read-only. Assigning trainable parameters via
  ``op.data = new_data`` is no longer supported. To create an operator with updated parameters,
  use :func:`~.ops.functions.bind_new_parameters`, which returns a new operator and leaves the
  original unchanged:

  .. code-block:: python

      op = qp.RX(0.1, wires=0)

      # Before (no longer supported):
      # op.data = (0.2,)  # AttributeError: property 'data' of 'RX' object has no setter

      # After:
      op_new = qp.ops.functions.bind_new_parameters(op, (0.2,))

  `(#9836) <https://github.com/PennyLaneAI/pennylane/pull/9836>`__

* Support for compiling PennyLane workflows with CUDA Quantum through :func:`~.qjit` has been
  removed following the removal of the CUDA Quantum integration from Catalyst.
  `(Catalyst #2984) <https://github.com/PennyLaneAI/catalyst/pull/2984>`__
  `(#9817) <https://github.com/PennyLaneAI/pennylane/pull/9817>`__

* The :class:`pennylane2.resource.Resources`, :class:`~.ResourceOperator`, and :class:`~.ErrorOperator` classes as well as the entire :mod:`pennylane2.resource.error` module have been removed.
  `(#9786) <https://github.com/PennyLaneAI/pennylane/pull/9786>`__

* Support for tapes and tape transforms has been removed from ``qp.specs``.
  This means that the options ``level="gradient"`` and ``level="all-mlir"`` are no longer supported.
  To continue collecting resources from non-``qjit``'d qnodes, please see the :func:`~.resource.resources_from_tape` function.
  The :meth:`QuantumScript.specs` function has also been removed.
  `(#9988) <https://github.com/PennyLaneAI/pennylane/pull/9988>`__

* Plxpr transforms and associated infrastructure have been removed.
  `(#9637) <https://github.com/PennyLaneAI/pennylane/pull/9637>`__
  `(#9797) <https://github.com/PennyLaneAI/pennylane/pull/9797>`__

* Support for executing PLxPR without qjit has been removed.
  `(#9678) <https://github.com/PennyLaneAI/pennylane/pull/9678>`__
  `(#9682) <https://github.com/PennyLaneAI/pennylane/pull/9682>`__
  `(#9686) <https://github.com/PennyLaneAI/pennylane/pull/9686>`__

* :class:`~.IQP` no longer accepts ``num_wires``. Instead, ``wires`` should be passed
  explicitly, to match the behaviour of all other ``Operator`` classes.
  `(#9419) <https://github.com/PennyLaneAI/pennylane/pull/9419>`__

  Instead of the following call: ``qp.IQP(weights=[0.85, 0.21], num_wires=2, pattern=[[[0]], [[1]]], spin_sym=True)``,
  we would now need to provide the wire labels themselves i.e.

  .. code-block:: python

      qp.IQP(weights=[0.85, 0.21], wires=[0, 1], pattern=[[[0]], [[1]]], spin_sym=True)

* ``qp.queuing.process_queue`` has been moved to ``qp.tape.qscript.process_queue``.
  `(#9542) <https://github.com/PennyLaneAI/pennylane/pull/9542>`__

* The ability to specify shots as a keyword argument on call to a ``QNode`` is removed. Specifying the
  shots on creation of the ``QNode`` or using :func:`pennylane2.set_shots` should be used instead.
  `(#9469) <https://github.com/PennyLaneAI/pennylane/pull/9469>`__

* ``BoundTransform.transform`` has been removed in favor of ``BoundTransform.tape_transform``.
  `(#9471) <https://github.com/PennyLaneAI/pennylane/pull/9471/>`__

* :meth:`QuantumScript.expand`, :func:`~pennylane2.tape.qscript.expand` and the related functions :func:`~pennylane2.tape.expand_tape`,
  :func:`~pennylane2.tape.expand_tape_state_prep`, and :func:`~pennylane2.tape.create_expand_trainable_multipar`
  are removed. Instead, please use the
  :func:`qp.transforms.decompose <.transforms.decompose>` function for decomposing circuits.
  `(#9473) <https://github.com/PennyLaneAI/pennylane/pull/9473>`__

* The ``id`` keyword argument to :class:`~.ops.MidMeasure` has been renamed to ``meas_uid``.
  `(#9467) <https://github.com/PennyLaneAI/pennylane/pull/9467>`__

* The ``id`` keyword argument to :class:`~.measurements.MeasurementProcess` has been removed.
  `(#9467) <https://github.com/PennyLaneAI/pennylane/pull/9467>`__

* The ``id`` keyword argument to :class:`~.Operator` has been removed.
  `(#9467) <https://github.com/PennyLaneAI/pennylane/pull/9467>`__

* The :func:`~pennylane2.workflow.get_transform_program` function has been removed.
  Instead, please use the improved :func:`~pennylane2.workflow.get_compile_pipeline` to retrieve the execution pipeline
  of a QNode.
  `(#9466) <https://github.com/PennyLaneAI/pennylane/pull/9466>`__

* The ``transform_program`` property of ``QNode`` has been renamed to ``compile_pipeline``.
  The deprecated access through ``transform_program`` has been removed.
  `(#9465) <https://github.com/PennyLaneAI/pennylane/pull/9465>`__

* ``Operation.basis`` is deprecated. :func:`~pennylane2.is_commuting` instead should be used to determine whether or not
  two operators commute. For example, ``qp.is_commuting(my_op, qp.X(my_op.wires[0]))`` can be used to determine
  if ``my_op`` is in the ``X`` basis.
  `(#9476) <https://github.com/PennyLaneAI/pennylane/pull/9476>`__

* Providing a value of ``None`` to ``aux_wire`` of ``qp.gradients.hadamard_grad`` with ``mode="reversed"`` or ``mode="standard"``
  is no longer supported as of 0.46. An ``aux_wire`` will no longer be automatically assigned.
  `(#9468) <https://github.com/PennyLaneAI/pennylane/pull/9468>`__

* Setting ``Operator._queue_category=None`` and ``MeasurementProcess._queue_category=None``
  to avoid processing the operator into the circuit is now removed.
  Instead, ``Operator.queue`` can be overwritten if needed.
  `(#9470) <https://github.com/PennyLaneAI/pennylane/pull/9470>`__

* Implementing ``Operator.generator`` as a property is no longer supported. Instead, define a ``generator()`` method for your operator that returns an ``Operator`` instance.
  `(#9662) <https://github.com/PennyLaneAI/pennylane/pull/9662>`__

* The ``return_global_phase`` keyword argument has been removed from the following helper methods in ``qp.math``:

  - :func:`~.math.decomposition.zyz_rotation_angles`
  - :func:`~.math.decomposition.xyx_rotation_angles`
  - :func:`~.math.decomposition.xzx_rotation_angles`
  - :func:`~.math.decomposition.zxz_rotation_angles`
  - :func:`~.math.convert_to_su2`
  - :func:`~.math.convert_to_su4`

  These methods will now always return the additional global phase.
  `(#9496) <https://github.com/PennyLaneAI/pennylane/pull/9496>`__

  .. code-block:: pycon

      >>> # You can always discard the last return value if the global phase is not needed.
      >>> U = qp.Hadamard(0).matrix()
      >>> phi, theta, omega, _ = qp.math.decomposition.zyz_rotation_angles(U)

* The ``qp.decomposition.reconstruct`` function and all infrastructure built around it has been removed.
  `(#9711) <https://github.com/PennyLaneAI/pennylane/pull/9711>`__

* :func:`~pennylane2.apply` has moved from :mod:`pennylane2.core.queuing` to the standalone
  :mod:`pennylane2.core.apply` module, and is no longer importable from
  ``pennylane2.core.queuing``. The ``qp.apply`` path is unchanged.
  `(#10114) <https://github.com/PennyLaneAI/pennylane/pull/10114>`__

* The ``default.mixed`` device, ``pennylane2.devices.DefaultMixed``, and the internal
  ``pennylane2.devices.qubit_mixed`` simulation tools have been removed. PennyLane no longer
  includes a device that can apply noise channels or :class:`~.QubitDensityMatrix`.
  ``default.qubit`` can still return reduced density matrices of pure-state circuits.
  `(#10504) <https://github.com/PennyLaneAI/pennylane/pull/10504>`__

  .. code-block:: python

      dev = qp.device("default.qubit", wires=2)

      @qp.qnode(dev)
      def reduced_state():
          qp.Hadamard(0)
          qp.CNOT([0, 1])
          return qp.density_matrix([0])

  .. code-block:: pycon

      >>> reduced_state()
      array([[0.5+0.j, 0. +0.j],
             [0. +0.j, 0.5+0.j]])

* :func:`~.change_op_basis` now preserves the basis-change operator during program capture.
  With program capture enabled, inputs must be operator instances; callables remain supported
  when capture is disabled. For capture, convert quantum functions into operators
  with :func:`~.subcircuit`
  and instantiate the resulting operator class before passing it to ``change_op_basis``.
  `(#10511) <https://github.com/PennyLaneAI/pennylane/pull/10511>`__

  .. code-block:: python

      @qp.subcircuit(dynamic_argnames=("angle",))
      @qp.register_resources({qp.H: 1, qp.RX: 1})
      def Compute(angle, wires):
          qp.H(wires)
          qp.RX(angle, wires)

      def circuit(angle):
          qp.change_op_basis(Compute(angle, wires=0), qp.RZ(0.3, 0))

* Graph-based decomposition is now always enabled, and the ``qp.decomposition.enable_graph``,
  ``disable_graph``, ``enabled_graph``, and ``toggle_graph_ctx`` functions have been removed.

  As a result:

  * :func:`~pennylane2.transforms.decompose` and :func:`~pennylane2.transforms._tape_decompose`
    now require a ``gate_set`` argument.
  * The ``compute_decomposition`` methods of :class:`~.AmplitudeAmplification`,
    :class:`~.Multiplier`, :class:`~.OutAdder`, and :class:`~.QAOAEmbedding` have been removed.
    ``op.decomposition()`` now uses their registered decomposition rules.

  `(#10510) <https://github.com/PennyLaneAI/pennylane/pull/10510>`__

* PyQuil and Qualtran interoperability has been removed from ``qp.io`` and the top-level
  PennyLane namespace. The removed APIs are ``from_pyquil``, ``from_quil``, ``from_quil_file``,
  ``FromBloq``, ``ToBloq``, ``to_bloq``, and ``bloq_registers``.
  `(#10498) <https://github.com/PennyLaneAI/pennylane/pull/10498>`__

* :class:`~.Barrier` no longer accepts ``only_visual``. Barriers are preserved by
  simplification and separate compilation into blocks.
  `(#10413) <https://github.com/PennyLaneAI/pennylane/pull/10413>`__

* The Autograd interface has been removed. QNodes support NumPy, JAX, and PyTorch;
  the NumPy interface does not support automatic differentiation. For forward execution,
  use standard NumPy arrays. A QNode using NumPy data can also use
  :func:`~.transforms.convert_to_numpy_parameters` to convert its circuit parameters.
  Quantum optimization workflows can use native JAX or PyTorch optimizers. :func:`~.grad` and
  :func:`~.jacobian` differentiate JAX inputs natively; for PyTorch, use ``torch.autograd``.
  `(#10551) <https://github.com/PennyLaneAI/pennylane/pull/10551>`__

  .. code-block:: python

      import numpy as np
      import pennylane2 as qp

      @qp.qnode(qp.device("default.qubit"), interface="numpy")
      def circuit(theta):
          qp.RX(theta, 0)
          return qp.expval(qp.Z(0))

      theta = np.array(0.2)

  .. code-block:: pycon

      >>> round(float(circuit(theta)), 8)
      0.98006658

* ``qp.BooleanFn``, the ``pennylane2.boolean_fn`` module, and ``qp.operation.is_trainable``
  have been removed. Legacy device stopping conditions are now ordinary callables.
  `(#10601) <https://github.com/PennyLaneAI/pennylane/pull/10601>`__

* The differentiable Hartree-Fock solver and ``method="dhf"`` have been removed.
  :func:`~.qchem.molecular_hamiltonian` now defaults to ``method="pyscf"`` (requires ``pyscf``),
  and :func:`~.qchem.molecular_dipole` to ``method="openfermion"`` (requires ``openfermionpyscf``).
  :class:`~.qchem.Molecule` stores only metadata. Use :func:`~.qchem.molecular_integrals`
  for molecular integrals; automatic differentiation of molecular parameters is unsupported.
  `(#10581) <https://github.com/PennyLaneAI/pennylane/pull/10581>`__

* The ``pennylane2.optimize`` module has been removed, together with all PennyLane optimizers
  exported at the top level (``GradientDescentOptimizer``, ``AdamOptimizer``,
  ``AdagradOptimizer``, ``MomentumOptimizer``, ``NesterovMomentumOptimizer``,
  ``RMSPropOptimizer``, ``AdaptiveOptimizer``, ``QNGOptimizer``, ``MomentumQNGOptimizer``,
  ``QNSPSAOptimizer``, ``RiemannianGradientOptimizer``, ``RotosolveOptimizer``,
  ``RotoselectOptimizer``, ``ShotAdaptiveOptimizer``, ``SPSAOptimizer``,
  ``QNGOptimizerQJIT`` and ``MomentumQNGOptimizerQJIT``) and ``qp.reconstruct``.
  Use the native optimizers of your interface instead, such as
  `Optax <https://optax.readthedocs.io>`__ with JAX and :func:`~.qjit`, or
  `torch.optim <https://pytorch.org/docs/stable/optim.html>`__ with PyTorch.
  `(#10626) <https://github.com/PennyLaneAI/pennylane/pull/10626>`__

* ``Operation.basis`` has been removed.
  `(#10671) <https://github.com/PennyLaneAI/pennylane/pull/10671>`__

* The phase-gradient decomposition rule factories ``make_rz_to_phase_gradient_decomp``,
  ``make_crz_to_phase_gradient_decomp``, ``make_selectpaulirot_to_phase_gradient_decomp``,
  ``make_phase_gradient_distillation_decomp``, ``make_rzlayer_to_phase_gradient_decomp``, and the
  helpers ``validate_phase_gradient_wires`` and ``phase_gradient_precision_stats``
  have moved from ``pennylane2.transforms.decompositions`` to ``pennylane2.decomposition_rules``.
  `(#10634) <https://github.com/PennyLaneAI/pennylane/pull/10634>`__

* The ``qp.transforms.rz_phase_gradient`` tape transform has been removed. Instead, use
  :func:`~.decomposition_rules.make_rz_to_phase_gradient_decomp` with the graph-based
  decomposition system.
  `(#10634) <https://github.com/PennyLaneAI/pennylane/pull/10634>`__

Deprecations 👋
~~~~~~~~~~~~~~~

* The ``simplify`` method in ``PauliSentence``, ``FermiSentence``, and ``BoseSentence`` are deprecated in favour of ``prune``, and will be removed in v0.47.
  `(#9487) <https://github.com/PennyLaneAI/pennylane/pull/9487>`__

* The ``Operator.hash`` and ``MeasurementProcess.hash`` properties have been deprecated and will be removed
  in v0.47. Please use the Python builtin ``hash(obj)`` function instead.
  `(#9488) <https://github.com/PennyLaneAI/pennylane/pull/9488>`__

* Using :func:`qp.templates.layer <.templates.layer>` is deprecated and will be removed in v0.47. Instead, please apply
  your unitary in a for loop.
  `(#9484) <https://github.com/PennyLaneAI/pennylane/pull/9484>`__

* The ``QuantumScript.adjoint`` (and ``QuantumTape.adjoint``) methods have been deprecated in v0.46. Instead, please use
  ``QuantumScript([adjoint(op) for op in reversed(tape.operations)])``.
  `(#9483) <https://github.com/PennyLaneAI/pennylane/pull/9483>`__

* The ``Operation.single_qubit_rot_angles()`` method is deprecated in favour of the new ``qp.single_qubit_zyz_angles(op)`` function, and will be removed in v0.47.
  `(#9502) <https://github.com/PennyLaneAI/pennylane/pull/9502>`__

* :class:`~.MultiplexerStatePreparation` no longer validates the norm of the input
  state vector automatically. Validation is now opt-in via the ``check`` keyword
  argument, which defaults to ``False``. Pass ``check=True`` to raise a ``ValueError``
  when the input state vector does not have norm 1.0.
  `(#9925) <https://github.com/PennyLaneAI/pennylane/pull/9925>`__

Internal changes ⚙️
~~~~~~~~~~~~~~~~~~~

* Consolidated the decomposition transform tests into one module with separate coverage for
  the Catalyst frontend :func:`~.transforms.decompose` and the tape transform ``_tape_decompose``.
  `(#10838) <https://github.com/PennyLaneAI/pennylane/pull/10838>`__

* A ``qp.analyze`` test that uses ``autograph=True`` now forces program capture on with
  ``capture=True``, because Catalyst no longer supports AutoGraph without program capture.
  `(#10847) <https://github.com/PennyLaneAI/pennylane/pull/10847>`__

* The documentation tests now install their dependencies with ``uv``, run the ``pennylane2``
  examples in parallel with ``pytest-xdist``, keeping each file on one worker, and report the
  slowest examples.
  `(#10774) <https://github.com/PennyLaneAI/pennylane/pull/10774>`__

* Removed the runtime Catalyst minimum-version check. The minimum version is now enforced
  by the dependency constraint in ``pyproject.toml``.
  `(#10790) <https://github.com/PennyLaneAI/pennylane/pull/10790>`__
  
* Unit-test, GPU-test, documentation-test, and Read the Docs check jobs report the final
  PennyLane, Catalyst, and Lightning package versions in a dedicated log step.
  `(#10810) <https://github.com/PennyLaneAI/pennylane/pull/10810>`__

* Breaks up `decomposition_rule.py` to maintain reasonable file lenths.
  `(#10758) <https://github.com/PennyLaneAI/pennylane/pull/10758>`__

* Operator consumers now use ``Operator2.has_tracer`` when program capture is enabled to check
  whether an operator's  ``tracer`` is valid.
  `(#10590) <https://github.com/PennyLaneAI/pennylane/pull/10590>`__

* Tach now checks ``pennylane2.templates`` and ``pennylane2.pauli`` in the auxiliary layer
  and ``pennylane2.ftqc`` in the tertiary layer.
  `(#10672) <https://github.com/PennyLaneAI/pennylane/pull/10672>`__
  `(#10679) <https://github.com/PennyLaneAI/pennylane/pull/10679>`__

* Widen the ``autoray`` dependency to ``>=0.8.4,<=0.8.10`` so ``pennylane2`` can co-install with
  Classic PennyLane (``autoray==0.8.4``).
  `(#10666) <https://github.com/PennyLaneAI/pennylane/pull/10666>`__

* CI selects Catalyst and Lightning through the ``ci-ecosystem`` dependency group and retains
  them when installing the PennyLane branch under test. The editable-install metadata test now
  isolates its PennyLane mock.
  `(#10547) <https://github.com/PennyLaneAI/pennylane/pull/10547>`__

* Removed ``tomli`` from the ``docs`` dependency group. It was only needed for Python 3.10, and
  PennyLane now uses the standard library ``tomllib``.
  `(#10637) <https://github.com/PennyLaneAI/pennylane/pull/10637>`__

* The workflow that triggers the benchmarks of ``!benchmark`` comments runs on the static IP runners,
  since the IP allow list of the organization blocks the GitHub-hosted ones.
  `(#10636) <https://github.com/PennyLaneAI/pennylane/pull/10636>`__

* Decomposition rules have been migrated to the new ``pennylane2.decomposition_rules`` module.
  `(#10596) <https://github.com/PennyLaneAI/pennylane/pull/10596>`__
  `(#10610) <https://github.com/PennyLaneAI/pennylane/pull/10610>`__
  `(#10627) <https://github.com/PennyLaneAI/pennylane/pull/10627>`__
  `(#10634) <https://github.com/PennyLaneAI/pennylane/pull/10634>`__

* The helper that inserts the resource analysis passes for :func:`~.analyze` and
  :func:`~pennylane2.estimate` now inserts the requested analysis pass at every level, instead of
  ``resource-analysis`` at every level other than 0.
  `(#10541) <https://github.com/PennyLaneAI/pennylane/pull/10541>`__

* :func:`~.testing.assert_valid_decomp_rule` now checks that decomposition rules accept
  positional arguments for compatibility with Catalyst.
  `(#10589) <https://github.com/PennyLaneAI/pennylane/pull/10589>`__

* Added pinned local ``ty`` tooling and a diagnostic baseline for the package. Performs fixes
  to improve ty compatibility.
  `(#10537) <https://github.com/PennyLaneAI/pennylane/pull/10537>`__
  `(#10540) <https://github.com/PennyLaneAI/pennylane/pull/10540>`__

* Adding trusted publishing PyPI uploads.
  `(#10513) <https://github.com/PennyLaneAI/pennylane/pull/10513>`__

* Removed leftover array-interface selection from QSVT iterative angle solvers now that
  JAX is always available.
  `(#10216) <https://github.com/PennyLaneAI/pennylane/pull/10216>`__

* Added pinned local ``ty`` tooling and a diagnostic baseline for the package.
  `(#10537) <https://github.com/PennyLaneAI/pennylane/pull/10537>`__

* :class:`~.Barrier` now uses a dedicated program-capture primitive while retaining
  the ``Operator2`` argument format and operator reconstruction behavior.
  `(#10413) <https://github.com/PennyLaneAI/pennylane/pull/10413>`__

* Updated Pylint to 4.1.3, cleaned up suppression scope and formatting, and made unnecessary
  suppressions fail lint. Labs tests now consistently use the test lint configuration.
  `(#10462) <https://github.com/PennyLaneAI/pennylane/pull/10462>`__

* ``qp.specs``, :func:`~.analyze` and :func:`~pennylane2.estimate` now compile QJIT-compiled
  QNodes up to the MLIR passes with Catalyst's ``target="mlir_opt"``, instead of reproducing part
  of ``QJIT.jit_compile``.
  `(#10389) <https://github.com/PennyLaneAI/pennylane/pull/10389>`__

* Moved ``pop_op_eqns`` into ``pennylane2.capture``.
  `(#10345) <https://github.com/PennyLaneAI/pennylane/pull/10345>`__

* Added an autouse fixture that undoes any changes a test makes to the registry of decomposition
  rules, and removed the ``qp.decomposition.local_decomps`` blocks that only served as cleanup.
  `(#10333) <https://github.com/PennyLaneAI/pennylane/pull/10333>`__

* Updated the ``cond`` branch-probability tests of ``qp.specs`` and ``qp.analyze``, since Catalyst now
  reports fractional resource counts that are rounded up once at the end.
  `(#10313) <https://github.com/PennyLaneAI/pennylane/pull/10313>`__

* Set ``qp.decompose``'s ``pass_name`` to ``"graph-decomposition"`` to match Catalyst's decomposition system.
  `(#10242) <https://github.com/PennyLaneAI/pennylane/pull/10242>`__

* Updated the decomposition of :class:`~.SumOfSlatersPrep` to replace a recursive by an iterative
  helper function to enable tracing it.
  `(#10055) <https://github.com/PennyLaneAI/pennylane/pull/10055>`__

* Removes indirection and deferred imports now that jax is always available.
  `(#10198) <https://github.com/PennyLaneAI/pennylane/pull/10198>`__
  `(#10200) <https://github.com/PennyLaneAI/pennylane/pull/10200>`__

* An operator can now be reconstructed from operator_p with abstract wires in the form of
  AbstractQubit, jax.core.ShapedArray, AbstractWires, and AbstractArray.
  `(#10165) <https://github.com/PennyLaneAI/pennylane/pull/10165>`__

* Update ``tach`` to ``0.35.1``.
  `(#10147 ) <https://github.com/PennyLaneAI/pennylane/pull/10147>`__

* The ``_prepselprep_standard`` decomposition rule of :class:`~.PrepSelPrep` now applies the linear-combination
  unitaries and their global phases as two separate :class:`~.Select` operators instead of a single ``Select``
  of products.
  `(#10020) <https://github.com/PennyLaneAI/pennylane/pull/10020>`__

* The ``_qrom_decomposition`` decomposition rule of :class:`~.QROM` now loads each column of bitstrings with
  a single :class:`~.MultiX` instead of a product of smaller :class:`~.BasisState` and ``Identity`` operators.
  `(#10020) <https://github.com/PennyLaneAI/pennylane/pull/10020>`__

* The resource module JSON parser can now handle floating point values received from the Catalyst backend.
  `(#10044) <https://github.com/PennyLaneAI/pennylane/pull/10044>`__

* Removes ``pennylane2.transforms.decompose.DecomposeInterpreter``. Decompositions are no longer supported for the capture-without-qjit workflow.
  `(#9915) <https://github.com/PennyLaneAI/pennylane/pull/9915>`__

* Updated :mod:`pennylane2.pytrees` to consider ``None`` a Pytree. This makes PennyLane Pytrees more consistent with JAX Pytrees.
  `(#10045) <https://github.com/PennyLaneAI/pennylane/pull/10045>`__

* The resource module JSON parser used by ``qp.specs`` to read Catalyst data has been revamped to match the new JSON structure produced by Catalyst.
  `(#9942) <https://github.com/PennyLaneAI/pennylane/pull/9942>`__
  `(#9969) <https://github.com/PennyLaneAI/pennylane/pull/9969>`__
  `(#10011) <https://github.com/PennyLaneAI/pennylane/pull/10011>`__

* Adds an ``AGENTS.md`` file providing guidelines and repository conventions for AI coding agents.
  `(#9929) <https://github.com/PennyLaneAI/pennylane/pull/9929>`__

* Adds a CI runner for catalyst tests and removes the catalyst tests from the ``external`` tests. Now, catalyst
  tests should only be marked ``catalyst`` and *not* marked ``external``.
  `(#9873) <https://github.com/PennyLaneAI/pennylane/pull/9873>`__

* Established a new dataclass hierarchy for resource information in the :mod:`~.resource` module.
  This enables easier development of resource estimation features, and simplifies the creation of new resource classes.
  The :class:`~.resource.Resources` class serves as the new base class,
  and the :class:`~.resource.SpecsResources` and :class:`~.resource.PBCSpecsResources` inherit from it.
  `(#9841) <https://github.com/PennyLaneAI/pennylane/pull/9841>`__

* The following legacy operators are now ported to the new ``~.Operator2`` base class.

  - Non-parametric operators are ported:

    - :class:`~.S`, :class:`~.T`, :class:`~.SX`, :class:`~.Y`, :class:`~.CY`, :class:`~.SISWAP`, :class:`~.ISWAP`, :class:`~.ECR`,
      :class:`~.SWAP`, :class:`~.CSWAP`, :class:`~.H`, :class:`~.CH`, :class:`~.Z`, :class:`~.CZ`, :class:`~.CCZ`, :class:`~.X`,
      :class:`~.CNOT`, :class:`~.Toffoli`, :class:`~.MultiControlledX`, :class:`~.Identity`.

    `(#9818) <https://github.com/PennyLaneAI/pennylane/pull/9818>`__
    `(#9859) <https://github.com/PennyLaneAI/pennylane/pull/9859>`__
    `(#9819) <https://github.com/PennyLaneAI/pennylane/pull/9819>`__
    `(#9871) <https://github.com/PennyLaneAI/pennylane/pull/9871>`__
    `(#9850) <https://github.com/PennyLaneAI/pennylane/pull/9850>`__
    `(#9784) <https://github.com/PennyLaneAI/pennylane/pull/9784>`__
    `(#9844) <https://github.com/PennyLaneAI/pennylane/pull/9844>`__
    `(#9814) <https://github.com/PennyLaneAI/pennylane/pull/9814>`__
    `(#9854) <https://github.com/PennyLaneAI/pennylane/pull/9854>`__
    `(#9858) <https://github.com/PennyLaneAI/pennylane/pull/9858>`__
    `(#9960) <https://github.com/PennyLaneAI/pennylane/pull/9960>`__
    `(#10004) <https://github.com/PennyLaneAI/pennylane/pull/10004>`__
    `(#10129) <https://github.com/PennyLaneAI/pennylane/pull/10129>`__
    `(#10148) <https://github.com/PennyLaneAI/pennylane/pull/10148>`__

  - Parametric operators are ported:

    - :class:`~.RZ`, :class:`~.CRZ`, :class:`~.DiagonalQubitUnitary`, :class:`~.PauliRot`, :class:`~.MultiRZ`, :class:`~.PhaseShift`,
      :class:`~.ControlledPhaseShift`, :class:`~.Rot`, :class:`~.CRot`, :class:`~.U1`, :class:`~.U2`, :class:`~.U3`, :class:`~.PCPhase`,
      :class:`~.GlobalPhase`, :class:`~.IsingXX`, :class:`~.IsingYY`, :class:`~.IsingZZ`, :class:`~.IsingXY`, :class:`~.RX`, :class:`~.CRX`,
      :class:`~.RY`, :class:`~.CRY`, :class:`~.QubitUnitary`, :class:`~.ControlledQubitUnitary`,
      :class:`~.CPhaseShift00`, :class:`~.CPhaseShift01`, :class:`~.CPhaseShift10`

    `(#9998) <https://github.com/PennyLaneAI/pennylane/pull/9998>`__
    `(#9857) <https://github.com/PennyLaneAI/pennylane/pull/9857>`__
    `(#9941) <https://github.com/PennyLaneAI/pennylane/pull/9941>`__
    `(#9897) <https://github.com/PennyLaneAI/pennylane/pull/9897>`__
    `(#9936) <https://github.com/PennyLaneAI/pennylane/pull/9936>`__
    `(#9964) <https://github.com/PennyLaneAI/pennylane/pull/9964>`__
    `(#10006) <https://github.com/PennyLaneAI/pennylane/pull/10006>`__
    `(#9977) <https://github.com/PennyLaneAI/pennylane/pull/9977>`__
    `(#9984) <https://github.com/PennyLaneAI/pennylane/pull/9984>`__
    `(#9951) <https://github.com/PennyLaneAI/pennylane/pull/9951>`__
    `(#9923) <https://github.com/PennyLaneAI/pennylane/pull/9923>`__
    `(#9952) <https://github.com/PennyLaneAI/pennylane/pull/9952>`__
    `(#9978) <https://github.com/PennyLaneAI/pennylane/pull/9978>`__
    `(#9981) <https://github.com/PennyLaneAI/pennylane/pull/9981>`__
    `(#10026) <https://github.com/PennyLaneAI/pennylane/pull/10026>`__
    `(#9990) <https://github.com/PennyLaneAI/pennylane/pull/9990>`__
    `(#10041) <https://github.com/PennyLaneAI/pennylane/pull/10041>`__
    `(#10072) <https://github.com/PennyLaneAI/pennylane/pull/10072>`__
    `(#10149) <https://github.com/PennyLaneAI/pennylane/pull/10149>`__
    `(#10494) <https://github.com/PennyLaneAI/pennylane/pull/10494>`__

  - Templates are ported:

    - :class:`~.BasisRotation`, :class:`~.MultiplexerStatePreparation`, :class:`~.QROM`, :class:`~.QFT`, :class:`~.FlipSign`,
      :class:`~.TemporaryAND`, :class:`~.SelectPauliRot`, :class:`~.GQSP`, :class:`~.AQFT`, :class:`~.SumOfSlatersPrep`,
      :class:`~.SemiAdder`, :class:`~.OutMultiplier`, :class:`~.SignedOutMultiplier`, :class:`~.BasisState`, :class:`~.TrotterCDF`,
      :class:`~.TrotterCGF`, :class:`~.OutSquare`, :class:`~.SignedOutSquare`, :class:`~.Incrementer`, :class:`~.TrotterVibronic`,
      :class:`~.PartialUnaryStatePreparation`, :class:`~.Select`, :class:`~.QuantumPhaseEstimation`, :class:`~.IQP`,
      :class:`~.QSVT`, :class:`~.BlockEncode`, :class:`~.MPSPrep`, :class:`~.IQPEmbedding`, :class:`~.ControlledSequence`,
      :class:`~.PhaseAdder`, :class:`~.Adder`, :class:`~.FFQRAM`,
      :class:`~.FermionicSingleExcitation`, :class:`~.FermionicDoubleExcitation`

    `(#9896) <https://github.com/PennyLaneAI/pennylane/pull/9896>`__
    `(#10164) <https://github.com/PennyLaneAI/pennylane/pull/10164>`__
    `(#10178) <https://github.com/PennyLaneAI/pennylane/pull/10178>`__
    `(#9925) <https://github.com/PennyLaneAI/pennylane/pull/9925>`__
    `(#9918) <https://github.com/PennyLaneAI/pennylane/pull/9918>`__
    `(#10189) <https://github.com/PennyLaneAI/pennylane/pull/10189>`__
    `(#9932) <https://github.com/PennyLaneAI/pennylane/pull/9932>`__
    `(#9924) <https://github.com/PennyLaneAI/pennylane/pull/9924>`__
    `(#9910) <https://github.com/PennyLaneAI/pennylane/pull/9910>`__
    `(#9965) <https://github.com/PennyLaneAI/pennylane/pull/9965>`__
    `(#10166) <https://github.com/PennyLaneAI/pennylane/pull/10166>`__
    `(#9943) <https://github.com/PennyLaneAI/pennylane/pull/9943>`__
    `(#9950) <https://github.com/PennyLaneAI/pennylane/pull/9950>`__
    `(#9987) <https://github.com/PennyLaneAI/pennylane/pull/9987>`__
    `(#9900) <https://github.com/PennyLaneAI/pennylane/pull/9900>`__
    `(#9994) <https://github.com/PennyLaneAI/pennylane/pull/9994>`__
    `(#9997) <https://github.com/PennyLaneAI/pennylane/pull/9997>`__
    `(#9995) <https://github.com/PennyLaneAI/pennylane/pull/9995>`__
    `(#10015) <https://github.com/PennyLaneAI/pennylane/pull/10015>`__
    `(#10018) <https://github.com/PennyLaneAI/pennylane/pull/10018>`__
    `(#9933) <https://github.com/PennyLaneAI/pennylane/pull/9933>`__
    `(#10053) <https://github.com/PennyLaneAI/pennylane/pull/10053>`__
    `(#10042) <https://github.com/PennyLaneAI/pennylane/pull/10042>`__
    `(#10052) <https://github.com/PennyLaneAI/pennylane/pull/10052>`__
    `(#10054) <https://github.com/PennyLaneAI/pennylane/pull/10054>`__
    `(#10029) <https://github.com/PennyLaneAI/pennylane/pull/10029>`__
    `(#10062) <https://github.com/PennyLaneAI/pennylane/pull/10062>`__
    `(#10073) <https://github.com/PennyLaneAI/pennylane/pull/10073>`__
    `(#10078) <https://github.com/PennyLaneAI/pennylane/pull/10078>`__
    `(#10069) <https://github.com/PennyLaneAI/pennylane/pull/10069>`__
    `(#10085) <https://github.com/PennyLaneAI/pennylane/pull/10085>`__
    `(#10020) <https://github.com/PennyLaneAI/pennylane/pull/10020>`__
    `(#10221) <https://github.com/PennyLaneAI/pennylane/pull/10221>`__
    `(#10223) <https://github.com/PennyLaneAI/pennylane/pull/10223>`__
    `(#10209) <https://github.com/PennyLaneAI/pennylane/pull/10209>`__
    `(#10226) <https://github.com/PennyLaneAI/pennylane/pull/10226>`__
    `(#10267) <https://github.com/PennyLaneAI/pennylane/pull/10267>`__
    `(#10449) <https://github.com/PennyLaneAI/pennylane/pull/10449>`__
    `(#10495) <https://github.com/PennyLaneAI/pennylane/pull/10495>`__
    `(#10459) <https://github.com/PennyLaneAI/pennylane/pull/10459>`__
    `(#10240) <https://github.com/PennyLaneAI/pennylane/pull/10240>`__
    `(#10587) <https://github.com/PennyLaneAI/pennylane/pull/10587>`__
    `(#10701) <https://github.com/PennyLaneAI/pennylane/pull/10701>`__
    `(#10887) <https://github.com/PennyLaneAI/pennylane/pull/10887>`__

  - Quantum chemistry operators are ported:

    - :class:`~.SingleExcitation`, :class:`~.FermionicSWAP`, :class:`~.OrbitalRotation`, :class:`~.DoubleExcitation`

    `(#9944) <https://github.com/PennyLaneAI/pennylane/pull/9944>`__
    `(#10458) <https://github.com/PennyLaneAI/pennylane/pull/10458>`__
    `(#10482) <https://github.com/PennyLaneAI/pennylane/pull/10482>`__
    `(#10463) <https://github.com/PennyLaneAI/pennylane/pull/10463>`__
    `(#10503) <https://github.com/PennyLaneAI/pennylane/pull/10503>`__

  - Miscelleneous operators are ported:

    - :class:`~.PauliMeasure`, :class:`~.ops.MidMeasure`, :class:`~.Barrier`

    `(#10005) <https://github.com/PennyLaneAI/pennylane/pull/10005>`__
    `(#10115) <https://github.com/PennyLaneAI/pennylane/pull/10115>`__
    `(#10328) <https://github.com/PennyLaneAI/pennylane/pull/10328>`__

* The ``cond`` primitive no longer adds an artificial ``True`` Literal for the predicate of the default
  else branch.
  `(#9815) <https://github.com/PennyLaneAI/pennylane/pull/9815>`__

* PennyLane primitives are now explicitly called with a turned-off JAX compile time constant evaluation context
  ``jax._src.config.eager_constant_folding(False)``. This enables JAX's compile time constant evaluation
  to only evaluate classical constants, and ignore all quantum primitives.
  `(#9755) <https://github.com/PennyLaneAI/pennylane/pull/9755>`__

* Adds ``qp.capture.symbolic_array`` for producing tracers with the correct shape and dtype but no known values.
  Could be used for dry-runs and resource calculations with program capture.
  `(#9763) <https://github.com/PennyLaneAI/pennylane/pull/9763>`__

* Various internal helper functions within ``pennylane2.resource`` have been migrated to a new ``utils`` module.
  `(#9733) <https://github.com/PennyLaneAI/pennylane/pull/9733>`__

* Fixed some more randomness seeds in the test suite.
  `(#9722) <https://github.com/PennyLaneAI/pennylane/pull/9722>`__

* Unblock the decomposition of :class:`~.SumOfSlaterPrep` in the old decomposition system.
  `(#9656) <https://github.com/PennyLaneAI/pennylane/pull/9656>`__

* CI workflows dropped all Python 3.11 test jobs and started to use 3.12 instead.
  `(#9700) <https://github.com/PennyLaneAI/pennylane/pull/9700>`__

* Upgrade Sphinx to version 9.0.
  `(#9663) <https://github.com/PennyLaneAI/pennylane/pull/9663>`__

* The CI workflow ``Documentation Tests`` has been renamed to ``Test Documentation Code Examples``.
  `(#9710) <https://github.com/PennyLaneAI/pennylane/pull/9710>`__

* The ``/benchmark`` GitHub comment trigger can now accept additional arguments and has been renamed to ``!benchmark``.
  `(#9676) <https://github.com/PennyLaneAI/pennylane/pull/9676>`__

* The core and JAX CI test suites now use the ``least_duration`` test-splitting algorithm,
  producing more balanced test groups across parallel CI jobs.
  `(#9519) <https://github.com/PennyLaneAI/pennylane/pull/9519>`__

* Improve language server support for ``qp.capture``.
  `(#9657) <https://github.com/PennyLaneAI/pennylane/pull/9657>`__

* Bump ``codecov-action`` to ``v7``.
  `(#9615) <https://github.com/PennyLaneAI/pennylane/pull/9615>`__

* :func:`~.parameter_frequencies` added that allows a user to retrieve ``parameter_frequencies`` from an
  :class:`~.Operation` or calculate them for an :class:`~.Operator2`.
  `(#9569) <https://github.com/PennyLaneAI/pennylane/pull/9569>`__

* Adds a new test fixture ``preserve_jax_x64`` to help automatically restore the ``jax.config.jax_enable_x64`` to prevent
  accidental context contamination.
  `(#9590) <https://github.com/PennyLaneAI/pennylane/pull/9590>`__

* New, experimental abstractions for creating PennyLane operators have been added, built around a new
  base class, :class:`~.Operator2`.
  `(#9525) <https://github.com/PennyLaneAI/pennylane/pull/9525>`__
  `(#9526) <https://github.com/PennyLaneAI/pennylane/pull/9526>`__
  `(#9527) <https://github.com/PennyLaneAI/pennylane/pull/9527>`__
  `(#9649) <https://github.com/PennyLaneAI/pennylane/pull/9649>`__
  `(#9658) <https://github.com/PennyLaneAI/pennylane/pull/9658>`__
  `(#9675) <https://github.com/PennyLaneAI/pennylane/pull/9675>`__
  `(#9746) <https://github.com/PennyLaneAI/pennylane/pull/9746>`__
  `(#9783) <https://github.com/PennyLaneAI/pennylane/pull/9783>`__
  `(#9851) <https://github.com/PennyLaneAI/pennylane/pull/9851>`__
  `(#9860) <https://github.com/PennyLaneAI/pennylane/pull/9860>`__
  `(#9927) <https://github.com/PennyLaneAI/pennylane/pull/9927>`__
  `(#9920) <https://github.com/PennyLaneAI/pennylane/pull/9920>`__
  `(#9937) <https://github.com/PennyLaneAI/pennylane/pull/9937>`__
  `(#9950) <https://github.com/PennyLaneAI/pennylane/pull/9950>`__
  `(#9926) <https://github.com/PennyLaneAI/pennylane/pull/9926>`__
  `(#10077) <https://github.com/PennyLaneAI/pennylane/pull/10077>`__
  `(#10150) <https://github.com/PennyLaneAI/pennylane/pull/10150>`__
  `(#10298) <https://github.com/PennyLaneAI/pennylane/pull/10298>`__
  `(#10531) <https://github.com/PennyLaneAI/pennylane/pull/10531>`__
  `(#10692) <https://github.com/PennyLaneAI/pennylane/pull/10692>`__
  `(#10691) <https://github.com/PennyLaneAI/pennylane/pull/10691>`__

  This is an internal, work-in-progress effort that is being incrementally integrated into the PennyLane
  ecosystem. Supported functionality so far:

  - Create instances of :class:`~.Operator2` with abstract data.
    `(#9740) <https://github.com/PennyLaneAI/pennylane/pull/9740>`__
    `(#9646) <https://github.com/PennyLaneAI/pennylane/pull/9646>`__
    `(#9694) <https://github.com/PennyLaneAI/pennylane/pull/9694>`__
    `(#9744) <https://github.com/PennyLaneAI/pennylane/pull/9744>`__
    `(#9788) <https://github.com/PennyLaneAI/pennylane/pull/9788>`__

  - Some backwards compatibility with the legacy operator interface.
    `(#9596) <https://github.com/PennyLaneAI/pennylane/pull/9596>`__
    `(#9674) <https://github.com/PennyLaneAI/pennylane/pull/9674>`__
    `(#9820) <https://github.com/PennyLaneAI/pennylane/pull/9820>`__
    `(#9756) <https://github.com/PennyLaneAI/pennylane/pull/9756>`__
    `(#9976) <https://github.com/PennyLaneAI/pennylane/pull/9976>`__

  - Compatibility with the ``drawer`` module.
    `(#9849) <https://github.com/PennyLaneAI/pennylane/pull/9849>`__

  - :func:`qp.equal` can check equality between two :class:`~.Operator2` instances.
    `(#9529) <https://github.com/PennyLaneAI/pennylane/pull/9529>`__
    `(#9702) <https://github.com/PennyLaneAI/pennylane/pull/9702>`__

  - :func:`qp.testing.assert_valid <pennylane2.testing.assert_valid>` can verify that an :class:`~.Operator2` is defined properly.
    `(#9659) <https://github.com/PennyLaneAI/pennylane/pull/9659>`__
    `(#9842) <https://github.com/PennyLaneAI/pennylane/pull/9842>`__
    `(#9898) <https://github.com/PennyLaneAI/pennylane/pull/9898>`__
    `(#10058) <https://github.com/PennyLaneAI/pennylane/pull/10058>`__

  - :class:`~.StatePrepBase2`, based on :class:`~.Operator2`, is added.
    `(#9562) <https://github.com/PennyLaneAI/pennylane/pull/9562>`__

  - :meth:`~.Operator2.decomposition` falls back to registered graph decomposition rules when ``compute_decomposition`` is not overridden.
    `(#9683) <https://github.com/PennyLaneAI/pennylane/pull/9683>`__

  - Arithmetic can be performed with :class:`~.Operator2` instances.
    `(#9693) <https://github.com/PennyLaneAI/pennylane/pull/9693>`__

  - Symbolic operators with :class:`~.Operator2` instances as the base.
    `(#9597) <https://github.com/PennyLaneAI/pennylane/pull/9597>`__
    `(#9647) <https://github.com/PennyLaneAI/pennylane/pull/9647>`__
    `(#9737) <https://github.com/PennyLaneAI/pennylane/pull/9737>`__
    `(#9766) <https://github.com/PennyLaneAI/pennylane/pull/9766>`__
    `(#9758) <https://github.com/PennyLaneAI/pennylane/pull/9758>`__
    `(#9762) <https://github.com/PennyLaneAI/pennylane/pull/9762>`__
    `(#9793) <https://github.com/PennyLaneAI/pennylane/pull/9793>`__
    `(#9778) <https://github.com/PennyLaneAI/pennylane/pull/9778>`__
    `(#9805) <https://github.com/PennyLaneAI/pennylane/pull/9805>`__
    `(#9856) <https://github.com/PennyLaneAI/pennylane/pull/9856>`__
    `(#9876) <https://github.com/PennyLaneAI/pennylane/pull/9876>`__
    `(#9871) <https://github.com/PennyLaneAI/pennylane/pull/9871>`__
    `(#9966) <https://github.com/PennyLaneAI/pennylane/pull/9966>`__
    `(#10710) <https://github.com/PennyLaneAI/pennylane/pull/10710>`__
    `(#10693) <https://github.com/PennyLaneAI/pennylane/pull/10693>`__
    `(#10712) <https://github.com/PennyLaneAI/pennylane/pull/10712>`__

  - Composite operators with :class:`~.Operator2` instances as the base.
    `(#10027) <https://github.com/PennyLaneAI/pennylane/pull/10027>`__
    `(#10047) <https://github.com/PennyLaneAI/pennylane/pull/10047>`__
    `(#10113) <https://github.com/PennyLaneAI/pennylane/pull/10113>`__
    `(#10156) <https://github.com/PennyLaneAI/pennylane/pull/10156>`__
    `(#9999) <https://github.com/PennyLaneAI/pennylane/pull/9999>`__
    `(#10125) <https://github.com/PennyLaneAI/pennylane/pull/10125>`__
    `(#10124) <https://github.com/PennyLaneAI/pennylane/pull/10124>`__

  - Integration with :mod:`pennylane2.capture`.
    `(#9556) <https://github.com/PennyLaneAI/pennylane/pull/9556>`__
    `(#9729) <https://github.com/PennyLaneAI/pennylane/pull/9729>`__
    `(#9730) <https://github.com/PennyLaneAI/pennylane/pull/9730>`__
    `(#9754) <https://github.com/PennyLaneAI/pennylane/pull/9754>`__
    `(#9808) <https://github.com/PennyLaneAI/pennylane/pull/9808>`__
    `(#9834) <https://github.com/PennyLaneAI/pennylane/pull/9834>`__
    `(#9908) <https://github.com/PennyLaneAI/pennylane/pull/9908>`__
    `(#10066) <https://github.com/PennyLaneAI/pennylane/pull/10066>`__

  - Integration with measurements.
    `(#9753) <https://github.com/PennyLaneAI/pennylane/pull/9753>`__

  - Integration with :func:`pennylane2.apply`.
    `(#9738) <https://github.com/PennyLaneAI/pennylane/pull/9738>`__

  - Integration with the graph-based decomposition system.
    `(#9723) <https://github.com/PennyLaneAI/pennylane/pull/9723>`__
    `(#9727) <https://github.com/PennyLaneAI/pennylane/pull/9727>`__
    `(#9760) <https://github.com/PennyLaneAI/pennylane/pull/9760>`__
    `(#9770) <https://github.com/PennyLaneAI/pennylane/pull/9770>`__
    `(#9825) <https://github.com/PennyLaneAI/pennylane/pull/9825>`__
    `(#9839) <https://github.com/PennyLaneAI/pennylane/pull/9839>`__
    `(#9838) <https://github.com/PennyLaneAI/pennylane/pull/9838>`__
    `(#9843) <https://github.com/PennyLaneAI/pennylane/pull/9843>`__
    `(#9866) <https://github.com/PennyLaneAI/pennylane/pull/9866>`__
    `(#9897) <https://github.com/PennyLaneAI/pennylane/pull/9897>`__
    `(#9973) <https://github.com/PennyLaneAI/pennylane/pull/9973>`__
    `(#10152) <https://github.com/PennyLaneAI/pennylane/pull/10152>`__
    `(#10167) <https://github.com/PennyLaneAI/pennylane/pull/10167>`__
    `(#10709) <https://github.com/PennyLaneAI/pennylane/pull/10709>`__

  - The way that :class:`~.Wires` arguments in pytree leaves are read out of HDF5 was changed to be compatible with :class:`~.Operator2` in the data module.
    `(#10012) <https://github.com/PennyLaneAI/pennylane/pull/10012>`__

* Adds a new ``pennylane2/core`` module.
  Moves the abstractions from ``pennylane2/operation`` into ``pennylane2/core/operator``.
  Moves ``MeasurementProcess``, ``StateMeasurement``, ``SampleMeasurement``, ``MeasurementTransform``,
  ``Shots``, ``ShotCopies``, and ``ShotsLike`` to ``pennylane2.core``.
  Moves ``QuantumScript``, ``QuantumScriptBatch``, ``QuantumScriptOrBatch``, ``make_qscript``, and ``process_queue``
  to ``pennylane2.core.qscript``.
  Moves the ``pennylane2.queuing`` to ``pennylane2.core.queuing``.
  Moves ``pennylane2.transforms.core`` to ``pennylane2.core.transforms``.
  `(#9739) <https://github.com/PennyLaneAI/pennylane/pull/9739>`__
  `(#9719) <https://github.com/PennyLaneAI/pennylane/pull/9719>`__
  `(#9717) <https://github.com/PennyLaneAI/pennylane/pull/9717>`__
  `(#9508) <https://github.com/PennyLaneAI/pennylane/pull/9508>`__
  `(#9586) <https://github.com/PennyLaneAI/pennylane/pull/9586>`__
  `(#9583) <https://github.com/PennyLaneAI/pennylane/pull/9583>`__
  `(#9607) <https://github.com/PennyLaneAI/pennylane/pull/9607>`__
  `(#9627) <https://github.com/PennyLaneAI/pennylane/pull/9627>`__
  `(#10731) <https://github.com/PennyLaneAI/pennylane/pull/10731>`__

* ``assert_valid`` will now correctly raise an ``ImportError`` if ``skip_capture=False`` and JAX is not installed.
  `(#9567) <https://github.com/PennyLaneAI/pennylane/pull/9567>`__

* CI workflows now install CPU-only PyTorch (``--index-url https://download.pytorch.org/whl/cpu``)
  instead of the default GPU-enabled build. This eliminates transitive NVIDIA package downloads
  and reduces CI install times. The GPU test workflow (``tests-gpu.yml``) is excluded from this change.
  `(#9551) <https://github.com/PennyLaneAI/pennylane/pull/9551>`__
  `(#9559) <https://github.com/PennyLaneAI/pennylane/pull/9559>`__

* ``Operator._queue_category`` and ``MeasurementProcess._queue_category`` have been removed in favor of ``isinstance`` checks
  when processing an ``AnnotatedQueue`` into a ``QuantumScript``.
  `(#9530) <https://github.com/PennyLaneAI/pennylane/pull/9530>`__

* Bump ``autoray`` package pin to ``v0.8.10``.
  `(#9535) <https://github.com/PennyLaneAI/pennylane/pull/9535>`__

* Fixes imports of exceptions from ``pennylane2.operation`` instead of ``pennylane2.exceptions``.
  `(#9512) <https://github.com/PennyLaneAI/pennylane/pull/9512>`__

* Documentation testing workflow now raises ``PennyLaneDeprecationWarning`` as errors.
  `(#9475) <https://github.com/PennyLaneAI/pennylane/pull/9475>`__

* Added support for JAX arrays as control wires during JAXpr evaluation.
  `(#9480) <https://github.com/PennyLaneAI/pennylane/pull/9480>`__

* Replaces arbitrary magic numbers across multiple modules with named, documented constants.
  Raw numeric literals in ``pennylane2/math``, ``pennylane2/ops``, ``pennylane2/devices``,
  ``pennylane2/gradients``, ``pennylane2/pauli``, ``pennylane2/qchem``, ``pennylane2/liealg``,
  ``pennylane2/fourier``, and ``pennylane2/templates`` are now module-level constants with
  ``#:`` doc-comments explaining their purpose and origin. Unused constant ``eps`` in
  :mod:`pennylane2.math` is removed.
  `(#9374) <https://github.com/PennyLaneAI/pennylane/pull/9374>`__

* Added usage of the ``strict`` keyword argument for ``zip`` throughout the codebase.
  `(#9393) <https://github.com/PennyLaneAI/pennylane/pull/9393>`__
  `(#9406) <https://github.com/PennyLaneAI/pennylane/pull/9406>`__
  `(#9413) <https://github.com/PennyLaneAI/pennylane/pull/9413>`__

* The ``cond`` PLxPR primitive no longer returns an ``AbstractOperator`` when the branch functions
  are gate-like operators.
  `(#9494) <https://github.com/PennyLaneAI/pennylane/pull/9494>`__

* The ``allocate`` PLxPR primitive now returns a list of ``AbstractQubit`` abstract values instead of a
  list of abstract integer values. This is to better define the set of operations allowed on
  allocated qubits.
  `(#9400) <https://github.com/PennyLaneAI/pennylane/pull/9400>`__
  `(#9541) <https://github.com/PennyLaneAI/pennylane/pull/9541>`__

* ``capture.enable()``, ``capture.disable()`` are updated to use ``ContextVar`` for thread safety. A ``capture.toggle_ctx``
  context manager that temporarily enables or disables capture is added.
  `(#10016) <https://github.com/PennyLaneAI/pennylane/pull/10016>`__

* Improved coverage of testing operators and their decomposition rules with capture enabled.
  `(#10019) <https://github.com/PennyLaneAI/pennylane/pull/10019>`__

* Added ``post_device_pipeline`` to ``QNode``, representing user passes that are intended to run after
  device specific transformations, if ``qjit``-ed. ``update_pipelines`` updates ``QNode`` with input compile and post-device pipelines.
  `(#10336) <https://github.com/PennyLaneAI/pennylane/pull/10336>`__
  `(#10285) <https://github.com/PennyLaneAI/pennylane/pull/10285>`__

Documentation 📝
~~~~~~~~~~~~~~~~

* Removed ``qp.estimator`` from the public API documentation toctree.
  `(#10644) <https://github.com/PennyLaneAI/pennylane/pull/10644>`__

* The documentation of :attr:`~.Node.init_args` now describes ``peer=``, the ``config`` key with
  which an RDMA :class:`~.Coprocessor` names the kind of controller it answers, and the
  ``backend`` argument of :class:`~.Controller` lists the default and FPGA backends.
  `(#10530) <https://github.com/PennyLaneAI/pennylane/pull/10530>`__

* The ``level`` argument of :func:`~.drawer.draw`, :func:`~.drawer.draw_mpl`, and
  :func:`~.workflow.construct_tape` is now documented in
  :func:`~.workflow.construct_batch`.
  `(#10452) <https://github.com/PennyLaneAI/pennylane/pull/10452>`__

* Updated :class:`~.MPSPrep` documentation to use ``default.qubit`` and explain the
  work wires required for gate-based decomposition, replacing the ``lightning.tensor`` example.
  `(#10505) <https://github.com/PennyLaneAI/pennylane/pull/10505>`__

* The docstring for :class:`~.ControlledPhaseShift` now mentions that :class:`~.CPhase` is an alias.
  `(#10405) <https://github.com/PennyLaneAI/pennylane/pull/10405>`__

* The docstring for :class:`~.LinearCombination` now mentions the :class:`~.Hamiltonian` alias in the first sentence.
  `(#10406) <https://github.com/PennyLaneAI/pennylane/pull/10406>`__

* The dependency versions in the developer installation guide now match ``pyproject.toml``, and a rendering issue in the list of optional dependencies was fixed.
  `(#10232) <https://github.com/PennyLaneAI/pennylane/pull/10232>`__

* Fixed four incorrect links that referred to hardcoded ``blob/master/`` URLs by replacing them with paths in ``blob/main/``.
  `(#10211) <https://github.com/PennyLaneAI/pennylane/pull/10211>`__
  `(#10739) <https://github.com/PennyLaneAI/pennylane/pull/10739>`__

* Removed the TensorFlow section, sidebar entry, and dedicated interface page
  from the Gradients and training docs.
  `(#10193) <https://github.com/PennyLaneAI/pennylane/pull/10193>`__

* Corrected spelling errors in documentation, comments, and internal variable names across the codebase.
  `(#9752) <https://github.com/PennyLaneAI/pennylane/pull/9752>`__

* A rendering issue was fixed in the docstring for :class:`~.TrotterizedQfunc`.
  `(#9697) <https://github.com/PennyLaneAI/pennylane/pull/9697>`__

* Enabled documentation testing for the :mod:`pennylane2.shadows` module by updating its executable examples and
  removing the module from the documentation-test skip list.
  `(#9566) <https://github.com/PennyLaneAI/pennylane/pull/9566>`__

* The ``"default.clifford"`` sampling example now shows the total shot count and explains
  that individual outcome counts can vary across Stim versions and machines.
  `(#9533) <https://github.com/PennyLaneAI/pennylane/pull/9533>`__

* References to TensorFlow integration have been removed from the documentation following the end of maintenance support as of PennyLane v0.44.
  `(#9486) <https://github.com/PennyLaneAI/pennylane/pull/9486>`__

* Functions with ``singledispatch`` stop having its signature duplicated in the documentation for every registered dispatch function.
  `(#9502) <https://github.com/PennyLaneAI/pennylane/pull/9502>`__

* Added examples to the documentation for the :class:`~.CNOT`, :class:`~.Toffoli`, and :class:`~.CCZ` operators.
  `(#9555) <https://github.com/PennyLaneAI/pennylane/pull/9555>`__

* Clarified the documentation for the :class:`~.QNode` to apply to more than just variational circuits.
  `(#9599) <https://github.com/PennyLaneAI/pennylane/pull/9599>`__

* Clarified the documentation of the ``check_hermitian`` argument of :class:`~.TrotterProduct`.
  `(#10326) <https://github.com/PennyLaneAI/pennylane/pull/10326>`__

* The :attr:`~.Node.executor_options` documentation now describes ``"sudo_password_env"``, the name
  of an environment variable holding a remote node's sudo password, in place of the
  ``"sudo_password"`` string, so the password stays out of source, config files and the node's
  repr.
  `(#10284) <https://github.com/PennyLaneAI/pennylane/pull/10284>`__

* Operator documentation now has an "Available decompositions" table showing selected
  decomposition rules, with a circuit diagram and the resources the rule uses.
  This change only applies to operators that are subclasses of ``Operator2``.
  The tables are rendered by a new ``decomposition-table`` Sphinx directive, and their diagrams are
  drawn with :func:`~pennylane2.draw_mpl`. Symbolic decomposition rules for operators (i.e.,
  ``"Adjoint(Operator)"``, ``"Controlled(Operator)"``, and ``"Pow(Operator)"``) are also displayed
  and marked by the region type with `:region: adjoint/controlled/pow`.
  `(#10381) <https://github.com/PennyLaneAI/pennylane/pull/10381>`__
  `(#10382) <https://github.com/PennyLaneAI/pennylane/pull/10382>`__
  `(#10383) <https://github.com/PennyLaneAI/pennylane/pull/10383>`__
  `(#10416) <https://github.com/PennyLaneAI/pennylane/pull/10416>`__
  `(#10419) <https://github.com/PennyLaneAI/pennylane/pull/10419>`__
  `(#10420) <https://github.com/PennyLaneAI/pennylane/pull/10420>`__
  `(#10421) <https://github.com/PennyLaneAI/pennylane/pull/10421>`__
  `(#10433) <https://github.com/PennyLaneAI/pennylane/pull/10433>`__
  `(#10436) <https://github.com/PennyLaneAI/pennylane/pull/10436>`__
  `(#10453) <https://github.com/PennyLaneAI/pennylane/pull/10453>`__
  `(#10435) <https://github.com/PennyLaneAI/pennylane/pull/10435>`__
  `(#10740) <https://github.com/PennyLaneAI/pennylane/pull/10740>`__
  `(#10751) <https://github.com/PennyLaneAI/pennylane/pull/10751>`__

Bug fixes 🐛
~~~~~~~~~~~~
  
* Fixed ``qp.pow`` returning incomplete eigenvalues or raising a broadcasting error for batched exponents.
  `(#10814) <https://github.com/PennyLaneAI/pennylane/pull/10814>`__

* Fixed ``Prod2.simplify`` dropping or mis-merging later factors after same-axis rotations were
  merged, because the merged rotation was stored with the hash of the pre-merge factor.
  `(#10776) <https://github.com/PennyLaneAI/pennylane/pull/10776>`__

* The ZX transforms no longer change NumPy's print options when they import ``pyzx``, which
  calls ``np.set_printoptions(suppress=True)`` on import.
  `(#10774) <https://github.com/PennyLaneAI/pennylane/pull/10774>`__

* Fixed ``num-iters`` hint handling for :func:`~.for_loop` and :func:`~.while_loop`.
  Stacked hints consistently use outer-hint precedence across spelling variants, empty or
  unrelated hints preserve existing estimates, and nonfinite values raise a clear ``ValueError``.
  Updated examples and clarified accepted values, fractional rounding, and dependent inner loops.
  `(#10770) <https://github.com/PennyLaneAI/pennylane/pull/10770>`__

* The device test suite's custom-measurement tests no longer fail when skipping IonQ or Braket
  devices that implement the new :class:`~.devices.Device` API, which has no ``short_name``.
  `(#10769) <https://github.com/PennyLaneAI/pennylane/pull/10769>`__

* Fixed :func:`~.single_qubit_fusion` to preserve single-wire state preparations and channels
  instead of attempting to extract rotation angles from operations without matrices.
  `(#10746) <https://github.com/PennyLaneAI/pennylane/pull/10746>`__

* Fixed :class:`~.SignedOutMultiplier` with zeroed output to compute the product modulo the
  full output-register size, including products with zero and products that overflow the signed range.
  `(#10696) <https://github.com/PennyLaneAI/pennylane/pull/10696>`__

* ``reference.qubit`` now rejects observables that require diagonalizing gates, such as
  ``Hermitian``, during preprocessing with a ``DeviceError`` instead of silently returning
  incorrect expectation values and variances. Observables that do not require diagonalizing
  gates, such as ``PauliZ`` and basis-state ``Projector``, remain supported.
  `(#10728) <https://github.com/PennyLaneAI/pennylane/pull/10728>`__

* With program capture, the static arguments of a QNode (``static_argnums``) are no longer traced
  when transforms are applied to the QNode, so compile-time operator arguments can be passed
  through them, for example with ``qp.qjit(static_argnums=...)`` and :func:`~.transforms.decompose`.
  `(#10674) <https://github.com/PennyLaneAI/pennylane/pull/10674>`__

* Fixed histogram postprocessing for :func:`~.counts`, :func:`~.sample`, and :func:`~.probs`
  when the measurement uses all device wires implicitly.
  `(#10677) <https://github.com/PennyLaneAI/pennylane/pull/10677>`__

* Fixed a bug where :func:`~pennylane.backline.decode` returned a wrong correction, with no error,
  from coprocessor functions that do not take bit-packed syndromes, such as Catalyst's built-in
  Steane decoders. ``decode`` now sends the syndrome's bytes as they are, unless the coprocessor
  function has ``bitpack=True``, a new argument of :class:`~.CoprocessorFunction`.
  :func:`~pennylane.backline.css_bp_decoder` sets it, and :func:`~pennylane.backline.triton_decoder`
  takes it as an argument that defaults to ``True``.
  `(#10497) <https://github.com/PennyLaneAI/pennylane/pull/10497>`__

* Fixed :func:`~.ctrl` to return the original operator or callable when the control wires are empty.
  `(#10595) <https://github.com/PennyLaneAI/pennylane/pull/10595>`__

* Resource analysis of qjit-compiled circuits now reports :func:`~.pauli_measure` operations
  as ``PPM-w<n>`` when Catalyst captures them as generic measurements.
  `(#10598) <https://github.com/PennyLaneAI/pennylane/pull/10598>`__

* Fixed the extra-control-wire test for :class:`~.QROM` to omit work-register sampling
  when no work wires are present, and removed its outdated expected-failure marker.
  `(#10586) <https://github.com/PennyLaneAI/pennylane/pull/10586>`__

* Fixed PySCF active-space truncation when no core orbitals are frozen.
  `(#10581) <https://github.com/PennyLaneAI/pennylane/pull/10581>`__

* Fixed resource callbacks in :class:`~.SingleExcitation` decompositions to accept positional arguments.
  `(#10575) <https://github.com/PennyLaneAI/pennylane/pull/10575>`__

* Fixed the adjoint of a :func:`~.change_op_basis` operator with an explicit ``uncompute_op`` that
  is not the adjoint of ``compute_op``. The adjoint now inverts and swaps the compute and uncompute
  operators instead of keeping them unchanged.
  `(#10568) <https://github.com/PennyLaneAI/pennylane/pull/10568>`__

* Fixed reconstruction of wire pytrees containing mixed Python and JAX scalars, allowing
  nested captured operators to reuse these wires.
  `(#10511) <https://github.com/PennyLaneAI/pennylane/pull/10511>`__

* Fixed the measurement-based decomposition of :class:`~.QROM` to support dynamic
  bitstrings under program capture, including padding for extra control wires.
  Its inner traversal now uses :func:`~.for_loop` instead of recursion.
  `(#10501) <https://github.com/PennyLaneAI/pennylane/pull/10501>`__

* Fixed a precision loss in :func:`~pennylane2.math.decomposition.givens_decomposition` and
  the complex-valued decomposition of :class:`~.BasisRotation` for unitaries close to the identity.
  `(#10518) <https://github.com/PennyLaneAI/pennylane/pull/10518>`__

* Fixed a bug where AutoGraph raised an error for ``for`` loops over static iterables
  that cannot be converted to arrays, such as lists of strings. These loops, including
  ``enumerate`` loops, are now unrolled during capture without a warning.
  `(#10515) <https://github.com/PennyLaneAI/pennylane/pull/10515>`__

* Fixed exponential regular-expression backtracking in :func:`~.qchem.mol_data` when
  validating malformed InChI identifiers.
  `(#10462) <https://github.com/PennyLaneAI/pennylane/pull/10462>`__

* Fixed :func:`~pennylane2.draw_mpl` to show the control values of :class:`~.TemporaryAND`
  and its adjoint. Rounded connectors on the left or right distinguish these
  operations from :class:`~.Toffoli`, consistently with :func:`~pennylane2.draw`.
  `(#10514) <https://github.com/PennyLaneAI/pennylane/pull/10514>`__

* Fixed a bug where :func:`~pennylane2.draw_mpl` replaced the symbols and quantum controls of
  conditionally applied operations with a labelled box. Conditional control/target diagrams
  now have a dashed boundary showing that the classical condition applies to the whole operation.
  Conditional controlled global gates no longer overlap other operations.
  Conditional operations without wires, such as :class:`~.GlobalPhase`, no longer cause an error
  when drawn.
  `(#10496) <https://github.com/PennyLaneAI/pennylane/pull/10496>`__

* Fixed tracer leaks when passing traced work-wire labels to :func:`~.ctrl`
  applied to a callable during program capture. Concrete work-wire labels retain
  their existing behaviour.
  `(#10418) <https://github.com/PennyLaneAI/pennylane/pull/10418>`__
  `(#10491) <https://github.com/PennyLaneAI/pennylane/pull/10491>`__

* Fixed a bug where AutoGraph raised an error for empty ``for`` loops.
  `(#10448) <https://github.com/PennyLaneAI/pennylane/pull/10448>`__

* Fixed a bug where :class:`~.BasisRotation` for real-valued matrices :math:`u` implemented the
  rotation for :math:`S u S` instead of :math:`u`, with :math:`S=\operatorname{diag}((-1)^p)`,
  and handled matrices with determinant :math:`-1` inconsistently. It now implements
  the same operator for real-valued (orthogonal) matrices as for complex-valued ones, matching
  its documentation. Circuits using ``BasisRotation`` with real-valued matrices change due to this.
  `(#10331) <https://github.com/PennyLaneAI/pennylane/pull/10331>`__

* Fixed a bug where :func:`~.math.decomposition.givens_decomposition` and :class:`~.BasisRotation`
  produced ``nan`` values for complex-valued unitaries with exact zeros, such as diagonal matrices.
  `(#10331) <https://github.com/PennyLaneAI/pennylane/pull/10331>`__

* Fixed decomposition graph construction discarding a reachable symbolic adjoint when an
  alternative decomposition revisits its base, which could overestimate required work wires.
  `(#10371) <https://github.com/PennyLaneAI/pennylane/pull/10371>`__

* Fixed infinite recursion in the construction of ``DecompositionGraph`` when a cycle of work-wire
  dependent operators uses additional work wires on every pass through the cycle. Also fixed
  ``DecompositionGraph`` reusing operator nodes that were only partially explored because a cycle
  was cut, which made results depend on exploration order and could mark decompositions as
  unreachable or overestimate their cost.
  `(#10423) <https://github.com/PennyLaneAI/pennylane/pull/10423>`__

* The resource estimate of the measurement-based decomposition of :class:`~.QROM` now declares
  every gate type that the decomposition uses and upper-bounds every count except the split of
  X-type measurements across widths, which is assumed to follow a binomial distribution
  like for uniformly random bitstrings. The total of those measurements is also upper-bounded,
  overestimating by at most the number of target wires. The decomposition also no longer
  introduces a global phase of :math:`-1` for some mid-circuit measurement outcomes.
  `(#10399) <https://github.com/PennyLaneAI/pennylane/pull/10399>`__

* ``qp.adjoint`` now rejects numerical tracers during capture instead of treating
  them as quantum operators.
  `(#10360) <https://github.com/PennyLaneAI/pennylane/pull/10360>`__

* :func:`~.core.abstractify` no longer raises an error for an :class:`~.Operator2` whose dynamic
  argument is a SciPy sparse matrix, such as a :class:`~.QubitUnitary` built from a ``csr_matrix``.
  `(#10360) <https://github.com/PennyLaneAI/pennylane/pull/10360>`__

* :func:`~.ctrl` now supports mixed static and dynamic control values under program capture,
  for both operator instances and callables.
  `(#10356) <https://github.com/PennyLaneAI/pennylane/pull/10356>`__
  `(#10367) <https://github.com/PennyLaneAI/pennylane/pull/10367>`__

* :func:`~.ctrl` of a quantum function now forwards ``work_wire_type`` to each inner operator,
  both with and without program capture.
  `(#10355) <https://github.com/PennyLaneAI/pennylane/pull/10355>`__
  `(#10372) <https://github.com/PennyLaneAI/pennylane/pull/10372>`__

* ``qp.cond`` can now handle ``Operator2`` instances being provided instead of branch functions.
  While this syntax was supported with tape-based PennyLane, it had never been
  properly supported with program capture and Catalyst.
  `(#10324) <https://github.com/PennyLaneAI/pennylane/pull/10324>`__

* Fixed captured transforms dropping keyword arguments to the transformed function,
  including when compiling transformed QNodes with :func:`~.qjit` and program capture enabled.
  `(#10301) <https://github.com/PennyLaneAI/pennylane/pull/10301>`__

* :func:`~.ops.functions.bind_new_parameters` now rebinds :class:`~.Operator2` dynamic
  arguments by name and no longer assumes dynamic arguments to declared positionally.
  `(#10221) <https://github.com/PennyLaneAI/pennylane/pull/10221>`__

* :class:`~.SumOfSlatersPrep` now falls back to identity encoding when the pairwise-difference
  construction required for the compressed encoding would exceed approximately 1 GiB of peak memory.
  This prevents excessive memory use during classical preprocessing of large sparse states.
  Asymptotically, this increases the quantum resources notably, but examples in practice only show
  very minor increases.
  `(#10270) <https://github.com/PennyLaneAI/pennylane/pull/10270>`__

* Fixed a bug in the matrix computation of :class:`~.ops.op_math.Prod` and ``Prod2`` where the
  output matrix was with respect to a wrong wire ordering. The bug occurred in products where
  groups of factors with overlapping wires caused a partial matrix with permuted wires,
  e.g. ``H(1) @ H(0) @ CNOT([2, 1]) @ CNOT([1, 0])``.
  `(#10274) <https://github.com/PennyLaneAI/pennylane/pull/10274>`__

* :class:`~.SpecialUnitary` no longer raises an error when acting on more than five wires with
  broadcasted parameters.
  `(#10253) <https://github.com/PennyLaneAI/pennylane/pull/10253>`__

* Fixed ``qp.math.ceil_log2`` returning results that were off by one
  for inputs with more significant bits than a float can hold, like ``2 ** 53 + 1``.
  ``qp.math.floor_log2`` also handles positive fractions, unsigned JIT inputs, and large
  eager JAX integers correctly.
  `(#10101) <https://github.com/PennyLaneAI/pennylane/pull/10101>`__
  `(#10754) <https://github.com/PennyLaneAI/pennylane/pull/10754>`__

* :func:`~.allocate` with zero wires no longer queues or captures :class:`~.allocation.Allocate`
  and :class:`~.allocation.Deallocate` instructions, including when used as a context manager.
  `(#10219) <https://github.com/PennyLaneAI/pennylane/pull/10219>`__

* ZX optimization transforms now preserve the original wire labels when round-tripping through
  PyZX, preventing circuits on nonconsecutive, noncanonical, or string-valued wires from being
  permuted.
  `(#10121) <https://github.com/PennyLaneAI/pennylane/pull/10121>`__

* Fixed a bug where a fixed decomposition rule assigned to :class:`~.MultiControlledX` via the
  ``fixed_decomps`` keyword argument of :func:`~.transforms.decompose` was being ignored when
  program capture was disabled.
  `(#10183) <https://github.com/PennyLaneAI/pennylane/pull/10183>`__

* :func:`~.decomposition.inspect_decomps` and :func:`~.transforms.decomp_inspector` no longer
  insert a blank line after a decomposition rule that is unreachable but has no missing operators.
  `(#10151) <https://github.com/PennyLaneAI/pennylane/pull/10151>`__

* Fixed a bug in :func:`~pennylane2.draw` with conditionally applied operators that do not have wires,
  such as ``cond(condition, GlobalPhase(0.52))``. Also removed trailing whitespace from text
  drawings.
  `(#10132) <https://github.com/PennyLaneAI/pennylane/pull/10132>`__
  `(#10151) <https://github.com/PennyLaneAI/pennylane/pull/10151>`__

* Fixed a bug where ``qp.eigvals`` returned ``NaN`` for a legal fractional power operator.
  `(#9802) <https://github.com/PennyLaneAI/pennylane/pull/9802>`__
  `(#10139) <https://github.com/PennyLaneAI/pennylane/pull/10139>`__
  `(#10736) <https://github.com/PennyLaneAI/pennylane/pull/10736>`__

* Fixed the decomposition rule of :class:`~.QROM` so that it can be captured and compiled with
  Catalyst. Tracing the ``clean`` branch previously raised a ``TracerIntegerConversionError``
  because :func:`~pennylane2.adjoint` traced the statically known ``depth``, and passing the wires
  as traced arrays raised a ``TracerBoolConversionError``. The NumPy calls in the decomposition
  are also replaced with :mod:`pennylane2.math` so that they work on traced bitstrings.
  `(#10116) <https://github.com/PennyLaneAI/pennylane/pull/10116>`__

* Fixed the Triton persistent decoder kernel so :func:`~pennylane2.backline.css_bp_decoder` and
  the other Triton decoders build on CUDA with Triton 3.8.
  `(#10111) <https://github.com/PennyLaneAI/pennylane/pull/10111>`__

* Fixed :class:`~.Incrementer` returning an incorrect incremented value when not enough
  work wires are provided.
  `(#10062) <https://github.com/PennyLaneAI/pennylane/pull/10062>`__

* Converting an ``AbstractArray`` to a concrete array now raises an informative ``TypeError``
  instead of silently producing an empty array, which previously surfaced as an obscure error
  far from its cause.
  `(#10083) <https://github.com/PennyLaneAI/pennylane/pull/10083>`__

* Fixed the QFT-based decomposition of :class:`~.OutMultiplier` so it can be captured and
  compiled with Catalyst when ``mod = 2 ** len(output_wires)``.
  `(#10057) <https://github.com/PennyLaneAI/pennylane/pull/10057>`__

* Fixed capture compatibility of the decomposition rule of ``SemiAdder``.
  `(#10068) <https://github.com/PennyLaneAI/pennylane/pull/10068>`__

* Fixed :func:`~pennylane2.backline.css_bp_decoder` and the other Triton decoders so they can be
  compiled on a machine with no usable GPU. The ahead-of-time build called
  ``JITFunction.create_binder()``, which asks the local machine for a target through
  ``driver.active.get_current_target()`` and fails with ``0 active drivers`` where there is none.
  `(#10046) <https://github.com/PennyLaneAI/pennylane/pull/10046>`__

* Fixed a bug where the ``flip_zero_control`` decomposition modifier raised a
  ``TracerIntegerConversionError`` under program capture, because the control-value flipping
  loop indexed the control wires with a traced loop variable without first promoting them to a
  JAX array.
  `(#10036) <https://github.com/PennyLaneAI/pennylane/pull/10036>`__

* Fixed a bug where :func:`~.testing.plxpr_to_tape` raised an error when the program contains
  arithmetic operations performed on mid-circuit measurement values.
  `(#10028) <https://github.com/PennyLaneAI/pennylane/pull/10028>`__

* Fixed :func:`~pennylane2.backline.css_bp_decoder` so the X- and Z-specialized Triton decoders
  stay distinct when bundled behind one dispatcher, and, for the same reason, updated
  :func:`~pennylane2.backline.triton_decoder` to own jitting of the raw Triton decoder functions.
  `(#10040) <https://github.com/PennyLaneAI/pennylane/pull/10040>`__

* Fixed a bug where decomposing an :class:`~.Operator2` with graph-based decomposition
  enabled inside a :class:`~.Subroutine` with program capture leaked JAX tracers and
  caused Catalyst compilation to fail.
  operations.
  `(#10023) <https://github.com/PennyLaneAI/pennylane/pull/10023>`__

* Updated :class:`~.Wires` to allow unflattening pytrees with scalar JAX arrays as wire indices.
  `(#9852) <https://github.com/PennyLaneAI/pennylane/pull/9852>`__

* Fixed bugs in :class:`~.Incrementer` and :class:`~.AQFT` where dynamic loop variables and wires
  were not taken into account for ``qjit(capture=False)``, leading to tracer conversion errors.
  Also adjusted the wire validation in :class:`~.OutMultiplier` and :class:`~.SignedOutMultiplier`
  to be compatible with traced wires.
  `(#9721) <https://github.com/PennyLaneAI/pennylane/pull/9721>`__

* Fixed a bug where the work wires passed by a :class:`~.SignedOutMultiplier` decomposition to
  :class:`~.Incrementer` were also included in the target wires.
  `(#9721) <https://github.com/PennyLaneAI/pennylane/pull/9721>`__

* Fixed a bug in :class:`~.OutMultiplier` for small output registers.
  `(#9759) <https://github.com/PennyLaneAI/pennylane/pull/9759>`__

* Fixed a bug in :class:`~.SumOfSlatersPrep` with ``qjit`` compilation and non-identity encoding.
  `(#9747) <https://github.com/PennyLaneAI/pennylane/pull/9747>`__

* Lazily defers checking program capture mode when taking the adjoint and ctrl of a qfunc.
  `(#9626) <https://github.com/PennyLaneAI/pennylane/pull/9626>`__

* Fixed a bug where :func:`~.evolve` / :class:`~.ops.op_math.Evolution` silently produced
  incorrect results and wrong gradients under the default autograd/backprop differentiation path
  when the generator was a linear combination of overlapping Pauli words (e.g. a :class:`~.Sum`
  or :class:`~.Hamiltonian`).
  `(#9636) <https://github.com/PennyLaneAI/pennylane/pull/9636>`__

* Fixed a bug in ``change_op_basis`` where ``TypeError`` raised within the body of callable inputs were
  accidentally being masked by internal try/except logic.
  `(#9552) <https://github.com/PennyLaneAI/pennylane/pull/9552>`__

* Fixed a bug in unary iteration in ``Select`` where work wires were not restored correctly
  if the number of selected operators is notably smaller than the maximal capacity for the given
  number of control wires. This bug only surfaced for ``partial=False``.
  `(#9461) <https://github.com/PennyLaneAI/pennylane/pull/9461>`__

* Fixed a bug where the construction of ``DecompositionGraph`` enters infinite recursion when a decomposition path
  exists from an operator to a controlled/adjoint version of itself.
  `(#9457) <https://github.com/PennyLaneAI/pennylane/pull/9457>`__
  `(#10423) <https://github.com/PennyLaneAI/pennylane/pull/10423>`__

* Fixed a bug in ``MPSPrep`` where passing ``work_wires`` as a NumPy array or an integer caused initialization errors.
  `(#9448) <https://github.com/PennyLaneAI/pennylane/pull/9448>`__

* The ``pl2-device-test`` no longer uses the deprecated syntax that sets the shots on the device.
  `(#9503) <https://github.com/PennyLaneAI/pennylane/pull/9503>`__

* Fixed a sign error in the abstract decomposition of :class:`~.BasisState` that produced an
  incorrect global phase (off by −1 per qubit). The decomposition used
  ``GlobalPhase(basis * π/2)`` instead of ``GlobalPhase(-basis * π/2)``, introduced in
  `(#9406) <https://github.com/PennyLaneAI/pennylane/pull/9406>`__.
  `(#9492) <https://github.com/PennyLaneAI/pennylane/pull/9492>`__

* Fixed a bug where ``qp.qnn.TorchLayer`` produced incorrect output shape ``(n_measurements, batch, 1)``
  instead of ``(batch, n_measurements)`` when the wrapped QNode returns multiple measurements as a tuple
  (e.g., ``return qp.expval(qp.Z(0)), qp.expval(qp.Z(1))``) and receives batched inputs. This previously
  caused shape mismatch errors when feeding the output into downstream ``torch.nn.Linear`` layers.
  `(#9284) <https://github.com/PennyLaneAI/pennylane/pull/9284>`__

* Fixed a bug where :class:`~.BasisEmbedding` was not normalized to :class:`~.BasisState` in
  :func:`~.controlled_resource_rep`, causing mismatches in the decomposition resource graph.
  `(#9460) <https://github.com/PennyLaneAI/pennylane/pull/9460>`__

* Fixed a bug where two ``MeasurementProcess`` objects referring to different mid-circuit
  measurement values sometimes incorrectly had the same hash.
  `(#9488) <https://github.com/PennyLaneAI/pennylane/pull/9488>`__

* Fixed a bug where :func:`~.two_qubit_decomposition` would raise a
  ``TracerArrayConversionError`` when decomposing a :class:`~.QubitUnitary`
  that requires 2 CNOTs under ``qjit``. The guard preventing the 2-CNOT
  decomposition path from being traced with abstract arrays only checked
  ``capture.enabled()``, missing the ``qjit`` context where
  ``compiler.active()`` is ``True``. Both ``two_qubit_decomposition`` and
  ``_qubit_unitary_two_qubit`` are fixed.
  `(#9520) <https://github.com/PennyLaneAI/pennylane/pull/9520>`__

* Fixed a bug in the :mod:`~.pennylane2.qchem.vibrational` submodule to properly account for the number of modes.
  `(#9522) <https://github.com/PennyLaneAI/pennylane/pull/9522>`__

* Fixed a bug where :func:`~pennylane2.draw` dropped the grouping brackets on measurements that
  span all device wires (such as :func:`~.state`, :func:`~.probs`, :func:`~.sample`, or
  :func:`~.counts` without an explicit ``wires`` argument). The brackets now render consistently
  with the multi-wire case, matching the existing behavior of :func:`~pennylane2.draw_mpl`.
  `(#9532) <https://github.com/PennyLaneAI/pennylane/pull/9532>`__

* Fixed a bug where gate types are overwritten in ``qp.specs`` on the MLIR level.
  `(#9574) <https://github.com/PennyLaneAI/pennylane/pull/9574>`__

* ``qp.ctrl`` no longer produces ``Controlled(Allocate)`` when applied to quantum functions that
  contain dynamic wire allocation instructions.
  `(#9625) <https://github.com/PennyLaneAI/pennylane/pull/9625>`__

* Fixed a bug where resource decompositions and parameters were not properly resolved for nested
  symbolic operators.
  `(#9619) <https://github.com/PennyLaneAI/pennylane/pull/9619>`__

* Fixed bugs where string PyTree leaves were incorrectly
  restored as ``bytes``.
  `(#9687) <https://github.com/PennyLaneAI/pennylane/pull/9687>`__

* Fixed :func:`~pennylane2.equal` so that, under the default operator comparison,
  an operator and an instance of its strict subclass compare unequal even when
  their data and wires match. Specialized comparisons for symbolic operators
  still apply.
  `(#9749) <https://github.com/PennyLaneAI/pennylane/pull/9749>`__

* Qubit TCDQ expval function now returns the variance rather than standard deviation
  of the estimator. Qubit and qudit MMD loss functions now have unbiased gradients.
  `(#10025) <https://github.com/PennyLaneAI/pennylane/pull/10025>`__

* Various decomposition rules are updated so that they accept positionally passed arguments.
  `(#10088) <https://github.com/PennyLaneAI/pennylane/pull/10088>`__

* ``build_mmd_loss`` replaced with ``build_mmd_loss_pauli`` and now supports any expectation value function
  using Pauli-type observables.
  `(#10123) <https://github.com/PennyLaneAI/pennylane/pull/10123>`__

* Config option added to qubit MMD loss that bootstraps target data by default to ensure
  unbiasedness of the estimator
  `(#10128) <https://github.com/PennyLaneAI/pennylane/pull/10128>`__

* TCDQ user guide (labs/tcdq/__init__.py) updated
  `(#10134) <https://github.com/PennyLaneAI/pennylane/pull/10134>`__

* Fixed a bug in the TCDQ module that caused incorrect results for states with complex coefficients.
  `(#10215) <https://github.com/PennyLaneAI/pennylane/pull/10215>`__

* With program capture enabled, resource estimates of decomposition rules now recursively unroll
  :class:`~.ChangeOpBasis` operators that are nested in other ``ChangeOpBasis`` operators, matching
  the gates produced by the captured decomposition.
  `(#10351) <https://github.com/PennyLaneAI/pennylane/pull/10351>`__

* The decomposition of a controlled :class:`~.SemiAdder` without dedicated control work wires
  now treats surplus work wires of the ``SemiAdder`` as zeroed, instead of using the
  ``work_wire_type`` of the length-zero control work wires, which defaults to ``"borrowed"``.
  `(#10506) <https://github.com/PennyLaneAI/pennylane/pull/10506>`__

* :class:`~.resource.SpecsResources` and :class:`~.resource.CircuitSpecs` pretty-string and
  markdown reports no longer show ``Total wires``. The ``num_wires`` field is still available
  on the object. This removes the overcount of wires from the resource reports due to lack of handling
  of deallocation when calculating the max number of wires allocated.
  `(#10697) <https://github.com/PennyLaneAI/pennylane/pull/10697>`__

* :func:`~.math.delete` with NumPy inputs once again accepts the array as the ``arr`` keyword
  argument, matching ``numpy.delete``.
  `(#10742) <https://github.com/PennyLaneAI/pennylane/pull/10742>`__

Contributors ✍️
~~~~~~~~~~~~~~~

This release contains contributions from (in alphabetical order):

Runor Agbaire,
Usman Ahmed,
Guillermo Alonso,
Abdullah Al Omar Galib,
Ali Asadi,
Vaibhav Ashoka,
Gabriel Bottrill,
Joseph Bowles,
Astral Cai,
Daniel Casota,
Miguel Cárdenas,
Yushao Chen,
Diksha Dhawan,
Marcus Edwards,
Sümeyye Nur Esin,
Thomas C. Fraser,
Connor Gambla,
Vellala Gowthami,
Pragati Gupta,
Sengthai Heng,
Austin Huang,
Harshal Janjani,
Jacob Kitchen,
Korbinian Kottmann,
Isabel Nha Minh Le,
Christina Lee,
Joseph Lee,
Mehrdad Malekmohammadi,
William Maxwell,
Anton Naim Ibrahim,
Mudit Pandey,
Andrija Paurevic,
Francesco Pernice Botta,
David D.W. Ren,
Jay Soni,
Jaume Villasante,
Paul Haochen Wang,
Dennis Wayo,
David Wierichs,
Ziqi Xu,
Jake Zaia,
Hongsheng Zheng,
Zinan Zhou.
