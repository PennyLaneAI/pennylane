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

"""Phase-gradient decomposition rule and circuit helpers for AQFT."""

from pennylane2 import capture, compiler, math
from pennylane2.control_flow import for_loop
from pennylane2.decomposition import register_condition, register_resources
from pennylane2.decomposition_rules.templates.subroutines.arithmetic.semi_adder import (
    _left_ladder,
    _right_ladder,
)
from pennylane2.ops import CNOT, SWAP, Hadamard, S, T, adjoint
from pennylane2.ops.op_math.adjoint2 import _adjoint_abstract
from pennylane2.templates import TemporaryAND
from pennylane2.wires import Wires


def _aqft_num_phases(n_wires, order, layer):
    """Number of controlled phases in a layer of ``AQFT(order)``, zero for nonexistent layers."""
    return min(n_wires - 1 - layer, order) if layer >= 0 else 0


def _controlled_s(control, target, *, t_on_control=True, t_on_target=True):
    """Controlled-S as exp(i pi/4 (x_c + x_t - x_c XOR x_t)), optionally without its single-qubit
    T gates on the control or the target. See Fig. 5 of https://arxiv.org/abs/1803.04933,
    where it is called a Controlled-P gate."""
    if t_on_control:
        T(control)
    if t_on_target:
        T(target)
    CNOT([control, target])
    adjoint(T(target))
    CNOT([control, target])


def _controlled_t(control, target, work_wire, *, t_dag_on_control=True, t_dag_on_target=True):
    """Controlled-T as controlled-Z^(3/4), from an elbow onto a zeroed work wire, times
        controlled-S^dagger, optionally without the single-qubit T^dagger gates of the latter on the
        control or the target. See Sec. III, second paragraph of https://arxiv.org/abs/1803.04933.

        .. code-block::

            control: ─╭●────╭●─T†──╭●────────●╮─┤
             target: ─╰X──T─╰X─T†──├●────────●┤─┤
               work: ──────────────╰⊕──S──T──⊕╯─┤
                     ╰── C(S†) ──╯╰───C(Z^¾)───╯

    Note that the right elbow gate is written out as its measurement + ``CZ`` decomposition in the paper.
        On a basis state ``|x_c, x_t>``, the two parts contribute the phases, in units of pi / 4,

        * controlled-S^dagger: ``-x_c - x_t`` from the T^dagger gates and ``+(x_c XOR x_t)`` from the
          T between the CNOTs, so ``-2 x_c x_t`` in total, as for the controlled-S in
          ``_controlled_s`` but with the signs flipped,
        * controlled-Z^(3/4): the elbow writes ``x_c x_t`` onto the work wire, where ``S T`` adds
          ``3 x_c x_t``, and the adjoint elbow resets the work wire to ``|0>``.

        Together, they give ``x_c x_t``, i.e. the controlled phase pi / 4. Without the T^dagger gates
        on the control and the target, the circuit is the controlled-T times a T gate on both wires:

        .. code-block::

            control: ─╭●────╭●─╭●────────●╮─┤   control: ─╭●──T─┤
             target: ─╰X──T─╰X─├●────────●┤─┤ =  target: ─╰T──T─┤
               work: ──────────╰⊕──S──T──⊕╯─┤

        These T gates cancel against those that the caller drops from neighbouring controlled-S gates.
    """
    adjoint(_controlled_s)(
        control, target, t_on_control=t_dag_on_control, t_on_target=t_dag_on_target
    )
    TemporaryAND([control, target, work_wire])
    S(work_wire)
    T(work_wire)
    adjoint(TemporaryAND([control, target, work_wire]))


def _add_phases_to_gradient(controls, target, phase_grad_wires, work_wires):
    """Controlled phases 2 pi / 2**k between ``controls[k - 4]`` and ``target``, for
    ``k = 4, ..., len(controls) + 3``, kicked back at once by adding their elbows onto the phase
    gradient wires ``k - 1``.

    Since these wires are only a slice of the phase gradient state, the addition modulo
    ``2**len(controls)`` misses the phase of the carry into wire 2. Hence, the carry ladders of a
    ``SemiAdder`` onto the wires ``2, ..., len(controls) + 2`` are used, with the carry into wire 2
    replaced by its phase, a T, so that wire 2 itself is never acted on.

    This corresponds to Fig. 3 in https://arxiv.org/abs/1803.04933, where the right elbow
    gates (``adjoint(TemporaryAND)``) are written out as their measure + ``CZ`` decomposition
    """
    num_bits = len(controls)
    elbows = list(work_wires[:num_bits])
    carries = list(work_wires[num_bits : 2 * num_bits])
    for control, elbow in zip(controls, elbows):
        TemporaryAND([control, target, elbow])
    x_wires = elbows[::-1]
    y_wires = list(phase_grad_wires[2 : num_bits + 3])[::-1]
    _left_ladder(x_wires, y_wires, carries, skip_input_pos=set())
    T(carries[-1])
    _right_ladder(x_wires, y_wires, carries, skip_input_pos=set())
    for control, elbow in zip(controls[::-1], elbows[::-1]):
        adjoint(TemporaryAND([control, target, elbow]))


def make_aqft_to_phase_gradient_decomp(phase_grad_wires, work_wires):
    r"""Create a custom decomposition rule for :class:`~.AQFT` that exploits the static angles of
    its controlled phases.

    The built-in rule of :class:`~.AQFT` applies its controlled phases as
    :class:`~.ControlledPhaseShift` gates. Each of them decomposes into three :class:`~.RZ`
    rotations, which the rules of :func:`~.make_rz_to_phase_gradient_decomp` turn into three
    full-width phase gradient additions, regardless of the angle. Knowing the angles
    :math:`2\pi/2^k`, the rule created here instead realizes each layer of controlled phases that
    follows a :class:`~.Hadamard` exactly, following
    `Nam, Su and Maslov <https://arxiv.org/abs/1803.04933>`__, as

    * :math:`k=2`: a controlled-S from three T-type rotations,
    * :math:`k=3`: a controlled-:math:`Z^{3/4}` from a :class:`~.TemporaryAND` onto a zeroed work
      wire, times a controlled-:math:`S^\dagger` whose single-qubit T gates cancel against those of
      the neighbouring controlled-S gates,
    * :math:`k\geq 4`: one :class:`~.TemporaryAND` per phase onto zeroed work wires, a single
      addition of these elbows onto the phase gradient wires, which kicks back all phases of the
      layer at once, and the elbow uncomputes. The addition uses the carry ladders of
      :class:`~.SemiAdder`.

    This costs :math:`8b-8` T gates per layer with :math:`b` controlled phases, compared to
    :math:`\mathcal{O}(b^2)` for one controlled increment of the phase gradient register per phase.

    The wires are bound into the created rule, which can then be registered with
    :func:`~pennylane2.decomposition.add_decomps` or passed via ``fixed_decomps``.
    The rule is only applicable to an :class:`~.AQFT` whose layers have at most as many
    controlled phases as the registers support, see below.

    Parameters:
        phase_grad_wires (Wires): wires that carry a phase gradient state, most significant first.
            An :class:`~.AQFT` with :math:`m = \min(n-1, \texttt{order})\geq 3` controlled phases
            per layer requires at least :math:`m+1` of them, of which only those at the
            (zero-based) positions :math:`3,\dots,m` are used.
        work_wires (Wires): zeroed work wires. An :class:`~.AQFT` with :math:`m\geq 3`
            controlled phases per layer requires at least :math:`2(m-2)` of them, and one with
            :math:`m=2` requires one.

    Returns:
        qp.decomposition.DecompositionRule: decomposition rule to be used within
        :func:`~.pennylane2.decompose`.

    .. seealso:: :class:`~.AQFT`, :func:`~.make_rz_to_phase_gradient_decomp`

    **Example**

    We decompose an :class:`~.AQFT` of order :math:`3` on five wires, which requires four phase
    gradient wires and two work wires:

    .. code-block:: python

        import pennylane2 as qp
        from pennylane2.decomposition_rules import make_aqft_to_phase_gradient_decomp

        custom_decomp = make_aqft_to_phase_gradient_decomp(
            phase_grad_wires=[5, 6, 7, 8], work_wires=[9, 10]
        )

        gate_set = {
            "Hadamard", "SWAP", "CNOT", "T", "Adjoint(T)", "S",
            "TemporaryAND", "Adjoint(TemporaryAND)",
        }

        @qp.transforms._tape_decompose(gate_set=gate_set, fixed_decomps={qp.AQFT: custom_decomp})
        @qp.qnode(qp.device("null.qubit"))
        def circuit():
            qp.AQFT(order=3, wires=range(5))
            return qp.state()

    The controlled phases :math:`2\pi/2^4` of the first two layers are kicked back from the
    phase gradient wire ``8``, using both work wires for the elbow and the carry of the addition.
    All other controlled phases use Clifford+T gates and elbows onto the work wire ``9``. Instead of
    nine :class:`~.ControlledPhaseShift` gates, the decomposition contains

    >>> tape = qp.workflow.construct_tape(circuit)()
    >>> dict(sorted(qp.resource.resources_from_tape(tape).quantum_operations.items()))
    {'Adjoint(T)': 4, 'Adjoint(TemporaryAND)': 7, 'CNOT': 16, 'Hadamard': 5, 'S': 3, 'SWAP': 2, 'T': 10, 'TemporaryAND': 7}
    """
    phase_grad_wires = Wires(phase_grad_wires)
    work_wires = Wires(work_wires)

    def _condition(wires, order):
        num_phases = _aqft_num_phases(len(wires), order, 0)
        num_bits = max(num_phases - 2, 0)
        return len(work_wires) >= max(2 * num_bits, int(num_phases >= 2)) and (
            num_bits == 0 or len(phase_grad_wires) >= num_bits + 3
        )

    def _resources(wires, order):
        n_wires = len(wires)
        max_phases = min(n_wires - 1, order)
        # Number of layers with at least 1, 2 or 3 controlled phases, i.e. with a controlled-S,
        # a controlled-T or an adder, and the number of phases 2 pi / 2**k with k >= 4
        n_cs, n_ct, n_add = ((n_wires - j) * (j <= max_phases) for j in (1, 2, 3))
        n_bits = max(max_phases - 2, 0) * (2 * n_wires - 3 - max_phases) // 2
        resources = {
            Hadamard: n_wires,
            SWAP: n_wires // 2,
            CNOT: 2 * n_cs + 6 * n_bits - 5 * n_add,
            _adjoint_abstract(CNOT): 2 * n_ct,
            T: 2 * n_cs + n_add - n_ct,
            _adjoint_abstract(T): n_cs,
            _adjoint_abstract(_adjoint_abstract(T)): n_ct,
            S: n_ct,
            TemporaryAND: n_ct + 2 * n_bits,
            _adjoint_abstract(TemporaryAND): n_ct + 2 * n_bits,
        }
        return {op: count for op, count in resources.items() if count}

    @register_condition(_condition)
    @register_resources(_resources, name="phase_gradient")
    def _aqft_phase_gradient(wires, order):
        n_wires = len(wires)
        max_phases = min(n_wires - 1, order)
        # The layer index is a tracer inside the for_loops whenever we are tracing, so the wires
        # have to be a JAX array to be indexable with it.
        if compiler.active() or capture.enabled():
            wires = math.array(wires, like="jax")

        def layer(i, num_phases, t_on_control):
            target = wires[i]
            Hadamard(target)
            # The single-qubit T^dagger gates of the controlled-T with control i + 2 and target i
            # cancel against the T gates of two controlled-S gates that act on the same wires
            # without a Hadamard in between: the controlled-S with target i in this layer, and the
            # controlled-S with control i + 2 in the next layer. Both helpers skip these gates in
            # pairs, so a controlled-S keeps its T gate on the target (control) only if there is no
            # controlled-T in this (the previous) layer.
            if num_phases >= 1:
                _controlled_s(
                    wires[i + 1], target, t_on_control=t_on_control, t_on_target=num_phases < 2
                )
            if num_phases >= 2:
                _controlled_t(
                    wires[i + 2],
                    target,
                    work_wires[0],
                    t_dag_on_control=False,
                    t_dag_on_target=False,
                )
            if num_phases >= 3:
                _add_phases_to_gradient(
                    [wires[i + j] for j in range(3, num_phases + 1)],
                    target,
                    phase_grad_wires,
                    work_wires,
                )

        # The layers 0, ..., n_wires - max_phases - 1 all have max_phases controlled phases. Only
        # the first one has no controlled-T in the layer before it.
        layer(0, max_phases, t_on_control=True)

        @for_loop(1, n_wires - max_phases)
        def full_layers(i):
            layer(i, max_phases, t_on_control=max_phases < 2)

        full_layers()  # pylint: disable=no-value-for-parameter

        # The last max_phases layers have one controlled phase less each
        for i in range(n_wires - max_phases, n_wires):
            layer(i, n_wires - 1 - i, t_on_control=_aqft_num_phases(n_wires, order, i - 1) < 2)

        @for_loop(n_wires // 2)
        def swaps(i):
            SWAP(wires=[wires[i], wires[n_wires - 1 - i]])

        swaps()  # pylint: disable=no-value-for-parameter

    return _aqft_phase_gradient
