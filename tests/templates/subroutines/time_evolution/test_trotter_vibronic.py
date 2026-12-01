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
"""Tests for the ``TrotterVibronic`` template."""

from collections import Counter
from dataclasses import replace
from functools import partial

import hint_helpers
import jax
import numpy as np
import pytest

import pennylane as qp
from pennylane.allocation import Allocate, Deallocate
from pennylane.templates.subroutines import AQFT, QROM, SemiAdder
from pennylane.templates.subroutines.arithmetic import (
    OutMultiplier,
    SignedOutMultiplier,
    SignedOutSquare,
)
from pennylane.templates.subroutines.time_evolution.trotter_vibronic import (
    _diagonalization_matrix,
    _diagonalize_probs,
    _diagonalize_vibronic_circuit,
    _HalfSignedOutMultiplier,
    _momentum_coefficients,
    _num_applied_terms,
    _position_coefficients,
    _preprocess_data,
    _validate_registers,
    _VibronicKineticFragment,
    _VibronicPositionFragment,
    _wires_are_concrete,
    _XorDiagonalization,
)
from pennylane.transforms.decompositions import make_rz_to_phase_gradient_decomp
from pennylane.typing import AbstractWires

# ---------------------------------------------------------------------------
# --------------------------- Test data helpers -----------------------------
# ---------------------------------------------------------------------------
#
# Dense vibronic Hamiltonians in the "XOR" fragmentation format expected by ``TrotterVibronic``.


def _next_pow_2(k):
    """Return the smallest power of 2 greater than or equal to ``k``."""
    return 2 ** (k - 1).bit_length()


def _zero_fragment(n_states, n_modes):
    """Return a fragment of all-zero dense coefficient tensors."""
    return {
        "constant": np.zeros((n_states, n_states)),
        "linear": np.zeros((n_states, n_states, n_modes)),
        "quadratic": np.zeros((n_states, n_states, n_modes, n_modes)),
        "kinetic": np.zeros((n_states, n_states, n_modes, n_modes)),
    }


def build_hamiltonian(fragments):
    """Build a :class:`~.VibronicHamiltonian` from a list of dense fragments.

    The leading ``fragments[:-1]`` are the position fragments (stacked along a new leading
    fragment axis) and the last entry contributes the single kinetic fragment.
    """
    position, kinetic = fragments[:-1], fragments[-1]
    return qp.VibronicHamiltonian(
        constant=np.stack([f["constant"] for f in position]),
        linear=np.stack([f["linear"] for f in position]),
        quadratic=np.stack([f["quadratic"] for f in position]),
        kinetic=kinetic["kinetic"],
    )


def fragment_list(n_states=2, n_modes=2, seed=42):
    """Create the position + kinetic fragments of a random vibronic Hamiltonian.

    Reproduces the "blocks" fragmentation scheme: the harmonic frequencies and the constant and
    linear Taylor coefficients are drawn from a seeded generator, position fragment ``i`` collects
    the ``(j, i ^ j)`` electronic blocks, and the diagonal blocks additionally carry the harmonic
    ``diag(freqs) / 2`` quadratic term (which also forms the kinetic fragment).
    """
    rng = np.random.default_rng(seed)
    freqs = rng.random(n_modes)
    # A physical (Hermitian, here real-valued) Hamiltonian must be symmetric in the electronic
    # indices, which is what the Clifford diagonalization below relies on.
    constant_coeffs = rng.random((n_states, n_states))
    constant_coeffs = (constant_coeffs + constant_coeffs.T) / 2
    linear_coeffs = rng.random((n_states, n_states, n_modes))
    linear_coeffs = (linear_coeffs + linear_coeffs.transpose(1, 0, 2)) / 2

    num_fragments = _next_pow_2(n_states)
    harmonic = np.diag(freqs) / 2

    fragments = []
    for i in range(num_fragments):
        fragment = _zero_fragment(n_states, n_modes)
        for j in range(num_fragments):
            col = i ^ j
            if j >= n_states or col >= n_states:
                continue
            fragment["constant"][j, col] = constant_coeffs[j, col]
            fragment["linear"][j, col] = linear_coeffs[j, col]
            if j == col:
                fragment["quadratic"][j, j] = harmonic
        fragments.append(fragment)

    kinetic = _zero_fragment(n_states, n_modes)
    for i in range(n_states):
        kinetic["kinetic"][i, i] = harmonic
    fragments.append(kinetic)
    return fragments


def sparse_fragment_list(n_states, n_modes, seed):
    """Create fragments as in ``fragment_list`` in which some of the constant, linear, bilinear
    and kinetic terms vanish, and that contain bilinear terms."""
    fragments = fragment_list(n_states=n_states, n_modes=n_modes, seed=seed)
    position, kinetic = fragments[:-1], fragments[-1]
    for i, fragment in enumerate(position):
        # Bilinear term between the first and last mode, with the XOR structure
        fragment["quadratic"][..., 0, -1] = fragment["linear"][..., 0]
        fragment["linear"][..., i % n_modes] = 0.0
    position[-1]["constant"][:] = 0.0
    kinetic["kinetic"][..., -1, -1] = 0.0
    return fragments


def make_wires(n_states, n_modes, k=3, b=3, num_extra_pg_wires=0):
    """Create the wire registers required by :class:`~.TrotterVibronic`."""
    n = int(qp.math.ceil_log2(n_states))
    sizes = {
        "electronic": n,
        "vib_wires": n_modes * k,
        "cache": 2 * k,
        "coefficients": b,
        "phase_gradient": b + num_extra_pg_wires,
        "work": max(n - 1, b + 1, 2 * k + 2),
    }
    return qp.registers(sizes)


def make_op(
    hamiltonian, wires, evolution_time=0.52, num_trotter_steps=1, aqft_order=None, **kwargs
):
    """Construct a :class:`~.TrotterVibronic` operator from a Hamiltonian and wire registers."""
    if aqft_order is None and getattr(hamiltonian, "num_modes", None):
        k = len(wires["vib_wires"]) // hamiltonian.num_modes
        # ``None`` resolves to ``k - 1`` in the template, which triggers AQFT's QFT-equivalence
        # warning; use a genuine approximate order on the usual ``k >= 3`` test grids.
        if k >= 3:
            aqft_order = 1
    return qp.TrotterVibronic(
        evolution_time=evolution_time,
        num_trotter_steps=num_trotter_steps,
        hamiltonian=hamiltonian,
        electronic_wires=wires["electronic"],
        vib_wires=wires["vib_wires"],
        cache_wires=wires["cache"],
        coefficient_wires=wires["coefficients"],
        phase_gradient_wires=wires["phase_gradient"],
        work_wires=wires["work"],
        aqft_order=aqft_order,
        **kwargs,
    )


def make_fragment_ops(hamiltonian, wires, evolution_time=0.52, branch_probs=None):
    """Construct the operators of the first position fragment and of the kinetic fragment."""
    n_states, n_modes = hamiltonian.num_states, hamiltonian.num_modes
    n_elec = len(wires["electronic"])
    b = len(wires["coefficients"])
    k = len(wires["vib_wires"]) // n_modes
    coeffs = _preprocess_data(evolution_time, hamiltonian, n_elec, n_states, n_modes)
    fragment_wires = {
        "vib_wires": wires["vib_wires"],
        "coefficient_wires": wires["coefficients"],
        "phase_gradient_wires": wires["phase_gradient"][:b],
        "cache_wires": wires["cache"],
        "work_wires": wires["work"],
    }
    position = _VibronicPositionFragment(
        tuple(c[0] for c in coeffs),
        electronic_wires=wires["electronic"],
        branch_probs=branch_probs,
        **fragment_wires,
    )
    kinetic = _VibronicKineticFragment(
        _momentum_coefficients(hamiltonian.kinetic) * evolution_time,
        aqft_order=1 if k >= 3 else k - 1,
        branch_probs=branch_probs,
        **fragment_wires,
    )
    return position, kinetic


def make_fragment_op(name, n_states=4, n_modes=3, seed=42, dense=False):
    """Construct one of the fragment operators by ``name``, from a sparse Hamiltonian or from a
    ``dense`` one in which all terms, including a bilinear term, are non-zero."""
    wires = make_wires(n_states, n_modes)
    if name == "half_signed":
        return _HalfSignedOutMultiplier(
            wires["coefficients"], wires["cache"], wires["phase_gradient"], wires["work"]
        )
    if name == "xor":
        return _XorDiagonalization(
            n_states - 1, wires["electronic"], num_fragments=n_states, inverse=True
        )
    if dense:
        fragments = fragment_list(n_states=n_states, n_modes=n_modes, seed=seed)
        rows, cols = np.triu_indices(n_modes, 1)
        for fragment in fragments[:-1]:
            # Bilinear terms between all mode pairs, keeping the linear terms
            fragment["quadratic"][..., rows, cols] = fragment["linear"][..., rows]
    else:
        fragments = sparse_fragment_list(n_states, n_modes, seed)
    position, kinetic = make_fragment_ops(build_hamiltonian(fragments), wires)
    return position if name == "position" else kinetic


NESTED_OPS = (
    "ChangeOpBasis2",
    "XorDiagonalization",
    "VibronicPositionFragment",
    "VibronicKineticFragment",
    "HalfSignedOutMultiplier",
)
FRAGMENT_OPS = ("XorDiagonalization", "VibronicPositionFragment", "VibronicKineticFragment")


def decomposition_queue(op, expand=NESTED_OPS):
    """Return the queued operations of an operator's decomposition, with the operations of the
    nested operators in ``expand`` expanded recursively."""
    with qp.queuing.AnnotatedQueue() as q:
        op.compute_decomposition(**op.arguments)
    return _expand(q.queue, expand)


def _expand(ops, expand):
    return [
        leaf
        for o in ops
        for leaf in (_expand(o.decomposition(), expand) if o.name in expand else [o])
    ]


def fragment_ops(op):
    """Return the fragment operators nested in the decomposition of ``op``."""
    queue = decomposition_queue(op, expand=("ChangeOpBasis2",))
    return [o for o in queue if o.name in FRAGMENT_OPS]


def resource_names(op):
    """Return the gate counts of the first decomposition rule of ``op``, keyed by name."""
    rule = qp.list_decomps(type(op))[0]
    names = Counter()
    for rep, count in rule.compute_resources(**op.arguments).gate_counts.items():
        names[rep.name] += count
    return names


def assert_resources_match_decomposition(op):
    """Assert that the resource function reproduces the top-level operations of the
    decomposition, and that the resources of the nested fragment operators bound the operations
    of their decompositions.

    The fragment resources are per-visit estimates, rounded up per visit, so only their totals
    over all visits bound the decompositions, and the electronic diagonalization is bounded."""
    assert resource_names(op) == Counter(o.name for o in decomposition_queue(op, expand=()))
    fragments = fragment_ops(op)
    estimated = sum((resource_names(o) for o in fragments), Counter())
    actual = sum((Counter(o.name for o in f.decomposition()) for f in fragments), Counter())
    assert estimated >= actual


def traced_rule_hints(op, argname):
    """Return the ``branch-prob`` hints of the conditionals in the traced decomposition rule of
    ``op``, with the argument ``argname`` as input of the jaxpr."""
    rule = qp.list_decomps(type(op))[0]
    plxpr = jax.make_jaxpr(lambda x: rule(**(op.arguments | {argname: x})))(op.arguments[argname])
    return hint_helpers.cond_hints(plxpr.jaxpr)


def count_ops(queue, *op_types):
    return sum(isinstance(op, op_types) for op in queue)


def count_allocations(op):
    """Return the ``(num_allocate, num_deallocate)`` operations in ``op``'s decomposition.

    ``TrotterVibronic`` allocates its dynamic wires in a single top-level ``with allocate(...)``
    block, so under capture (where a jaxpr containing dynamic qubit allocation cannot be eagerly
    executed) the ``allocate``/``deallocate`` primitives are counted directly in the traced
    jaxpr's top-level equations instead of in the (executed) queue.
    """
    if qp.capture.enabled():
        from pennylane.allocation import allocate_prim, deallocate_prim

        decomposition = qp.list_decomps(qp.TrotterVibronic)[0]
        jaxpr = jax.make_jaxpr(lambda: decomposition(**op.arguments))().jaxpr
        return (
            sum(eqn.primitive == allocate_prim for eqn in jaxpr.eqns),
            sum(eqn.primitive == deallocate_prim for eqn in jaxpr.eqns),
        )
    queue = decomposition_queue(op)
    return count_ops(queue, Allocate), count_ops(queue, Deallocate)


# ---------------------------------------------------------------------------
# --------------------------------- Helpers ---------------------------------
# ---------------------------------------------------------------------------


class TestDiagonalization:
    """Tests for the electronic-diagonalization helpers."""

    @pytest.mark.parametrize(
        "n_states, fragment_idx, support",
        [(2, 1, [0]), (4, 3, [1, 0]), (8, 7, [2, 1, 0])],
    )
    def test_expected_circuit(self, n_states, fragment_idx, support):
        """Test that the correct Clifford circuit is queued for the ``(0, fragment_idx)`` key."""
        wires = list(range(int(qp.math.ceil_log2(n_states))))
        with qp.queuing.AnnotatedQueue() as q:
            _diagonalize_vibronic_circuit(
                fragment_idx=fragment_idx, wires=wires, num_fragments=n_states
            )
        control = wires[support[0]]
        expected = [qp.Hadamard(control)] + [qp.CNOT([control, wires[i]]) for i in support[1:]]
        assert q.queue == expected

    def test_zero_fragment_idx_is_identity(self):
        """Test that fragment index 0 (key ``(0, 0)``) queues no operations and yields identity."""
        with qp.queuing.AnnotatedQueue() as q:
            _diagonalize_vibronic_circuit(fragment_idx=0, wires=[0, 1], num_fragments=4)
        assert q.queue == []
        assert np.allclose(_diagonalization_matrix((0, 0), 2), np.eye(4))

    @pytest.mark.parametrize("adjoint", [False, True])
    @pytest.mark.parametrize("n, fragment_idx", [(1, 0), (1, 1), (2, 3), (3, 7)])
    def test_matrix_matches_circuit(self, n, fragment_idx, adjoint):
        """Test that the dense diagonalization matrix matches the circuit unitary."""
        wires = list(range(n))
        circuit_matrix = qp.matrix(_diagonalize_vibronic_circuit, wires)(
            fragment_idx=fragment_idx, wires=wires, num_fragments=2**n, inverse=adjoint
        )
        expected = _diagonalization_matrix((0, fragment_idx), n)
        assert np.allclose(expected.T if adjoint else expected, circuit_matrix)

    @pytest.mark.capture
    @pytest.mark.parametrize("adjoint", [False, True])
    @pytest.mark.parametrize(
        "n, num_fragments", [(1, 1), (1, 2), (2, 3), (2, 4), (3, 1), (3, 6), (3, 8)]
    )
    def test_branch_prob_hints(self, n, num_fragments, adjoint):
        """Test that the conditionals carry ``branch-prob`` hints that reproduce the number of
        gates applied across all fragments."""
        wires = list(range(n))
        plxpr = jax.make_jaxpr(
            partial(
                _diagonalize_vibronic_circuit,
                wires=wires,
                num_fragments=num_fragments,
                inverse=adjoint,
            )
        )(0)
        hints = hint_helpers.cond_hints(plxpr.jaxpr)
        if num_fragments == 1:
            assert len(hints) == 0
            return

        assert len(hints) == 2

        num_hadamards = num_cnots = 0
        for fragment_idx in range(num_fragments):
            ops = qp.testing.plxpr_to_tape(plxpr.jaxpr, plxpr.consts, fragment_idx).operations
            num_hadamards += sum(isinstance(op, qp.Hadamard) for op in ops)
            num_cnots += sum(isinstance(op, qp.CNOT) for op in ops)

        # Hints for the Hadamard (with nested CNOT loop) and for each CNOT in the loop
        assert hints[0][0] == pytest.approx(num_hadamards / num_fragments)
        assert hints[1][0] == pytest.approx(num_cnots / (num_hadamards * n))

    def test_matrix_is_orthogonal(self):
        """Test that the diagonalization matrix is orthogonal."""
        matrix = _diagonalization_matrix((0, 3), 2)
        assert np.allclose(matrix @ matrix.T, np.eye(4))


class TestCoefficientReadout:
    """Tests for the dense coefficient-extraction helpers."""

    def test_position_coefficients(self, seed):
        """Test position coefficient extraction against a direct reference computation.

        Uses fragment 1 of the blocks scheme, which is genuinely off-diagonal.
        """
        fragments = fragment_list(n_states=4, n_modes=2, seed=seed)
        hamiltonian = build_hamiltonian(fragments)

        n_states, n_modes = 4, 2
        n = int(qp.math.ceil_log2(n_states))
        # Fragment 1 is diagonalized with key ``(0, 1)``.
        matrix = _diagonalization_matrix((0, 1), n)[:n_states, :n_states]
        constant, linear, quadratic, bilinear = _position_coefficients(
            matrix,
            hamiltonian.constant[1],
            hamiltonian.linear[1],
            hamiltonian.quadratic[1],
            n_states,
            n_modes,
        )
        assert constant.shape == (n_states,)
        assert linear.shape == (n_modes, n_states)
        assert quadratic.shape == (n_modes, n_states)
        assert bilinear.shape == (n_modes * (n_modes - 1) // 2, n_states)

        # Check the rotated constant term is diagonal, not just that the diagonal matches itself.
        rotated_constant = matrix.T @ hamiltonian.constant[1] @ matrix
        assert np.allclose(rotated_constant, np.diag(np.diag(rotated_constant)))
        assert np.allclose(constant, np.diag(rotated_constant))

    def test_momentum_coefficients(self, seed):
        """Test momentum coefficient extraction against the injected diagonal values."""
        n_states, n_modes = 2, 3
        rng = np.random.default_rng(seed)
        p_quad = rng.random(n_modes)
        kinetic = np.einsum("ab,cd->abcd", np.eye(n_states), np.diag(p_quad))
        assert np.allclose(_momentum_coefficients(kinetic), p_quad)


@pytest.mark.parametrize(
    "sizes, x, y, z",
    [
        ((3, 3, 6), 3, -3, 5),
        ((3, 3, 6), 2, 3, 1),
        ((3, 3, 6), 4, -1, 0),
        ((3, 3, 6), 7, -4, 9),
        ((3, 1, 4), 5, -1, 2),
        ((3, 1, 4), 5, 0, 2),
        ((2, 4, 3), 3, -6, 1),
        ((3, 5, 4), 6, -16, 3),
    ],
)
def test_half_signed_out_multiplier(sizes, x, y, z):
    """Test that the half-signed multiplier computes ``(z + x*y) mod 2^k`` for a signed ``y``,
    restores the input registers and leaves the work wires clean."""
    num_x, num_y, num_out = sizes
    x_wires, y_wires = list(range(num_x)), list(range(num_x, num_x + num_y))
    output_wires = list(range(num_x + num_y, num_x + num_y + num_out))
    work_wires = list(range(num_x + num_y + num_out, num_x + num_y + 2 * num_out + 1))
    y_unsigned = y % 2**num_y
    expected = (z + x * y) % 2**num_out
    dev = qp.device("default.qubit")

    @qp.qnode(dev)
    def circuit():
        qp.BasisState(qp.math.int_to_binary(x, len(x_wires)), wires=x_wires)
        qp.BasisState(qp.math.int_to_binary(y_unsigned, len(y_wires)), wires=y_wires)
        qp.BasisState(qp.math.int_to_binary(z, len(output_wires)), wires=output_wires)
        _HalfSignedOutMultiplier(x_wires, y_wires, output_wires, work_wires)
        return qp.probs(wires=x_wires + y_wires + output_wires + work_wires)

    # the circuit permutes basis states, so the output is a single basis state
    expected_state = ((x * 2**num_y + y_unsigned) * 2**num_out + expected) * 2 ** len(work_wires)
    assert int(np.argmax(circuit())) == expected_state


# ---------------------------------------------------------------------------
# ------------------------------ Construction -------------------------------
# ---------------------------------------------------------------------------


class TestConstruction:
    """Tests for the construction and validation of ``TrotterVibronic``."""

    def test_basic_construction(self):
        """Test basic construction, argument categorization and wires."""
        fragments = fragment_list()
        hamiltonian = build_hamiltonian(fragments)
        wires = make_wires(2, 2)
        op = make_op(hamiltonian, wires)
        assert op.name == "TrotterVibronic"
        assert op.arguments["num_trotter_steps"] == 1
        assert "hamiltonian" in op.hybrid_args
        assert "evolution_time" in op.dynamic_args
        # ``work_wires`` are auxiliary scratch and excluded from ``op.wires``.
        algorithmic_wires = set()
        for name, reg in wires.items():
            if name != "work":
                algorithmic_wires |= set(reg)
        assert set(op.wires) == algorithmic_wires
        assert set(wires["work"]).isdisjoint(op.wires)

    @pytest.mark.parametrize(
        "hamiltonian",
        [
            "not a Hamiltonian",
            # the dictionary of numeric data this template used to accept
            {
                "constant": np.zeros((1, 2, 2)),
                "linear": np.zeros((1, 2, 2, 2)),
                "quadratic": np.zeros((1, 2, 2, 2, 2)),
                "kinetic": np.zeros((2, 2, 2, 2)),
            },
            # a different numeric-Hamiltonian representation
            qp.CDFHamiltonian(np.zeros((2, 2, 2)), np.zeros((2, 2, 2))),
        ],
    )
    def test_rejects_non_vibronic_hamiltonian(self, hamiltonian):
        """Test that anything but a ``VibronicHamiltonian`` is rejected."""
        with pytest.raises(ValueError, match="expects a VibronicHamiltonian"):
            make_op(hamiltonian, make_wires(2, 2))

    @pytest.mark.parametrize("num_steps", [0, -1, 1.5, True, np.int64(0)])
    def test_rejects_invalid_num_trotter_steps(self, num_steps):
        """Test that invalid ``num_trotter_steps`` values are rejected (including ``bool``)."""
        hamiltonian = build_hamiltonian(fragment_list())
        with pytest.raises(ValueError, match="positive integer"):
            make_op(hamiltonian, make_wires(2, 2), num_trotter_steps=num_steps)

    @pytest.mark.parametrize("num_steps", [np.int64(2), np.int32(3)])
    def test_accepts_numpy_integer_num_trotter_steps(self, num_steps):
        """Test that numpy integers (the natural output of ``len()`` arithmetic) are accepted."""
        hamiltonian = build_hamiltonian(fragment_list())
        op = make_op(hamiltonian, make_wires(2, 2), num_trotter_steps=num_steps)
        assert op.arguments["num_trotter_steps"] == num_steps

    @pytest.mark.parametrize(
        "register, match",
        [
            ("cache", "cache qubits"),
            ("phase_gradient", "phase-gradient"),
            ("work", "work qubits"),
        ],
    )
    def test_rejects_bad_register_sizes(self, register, match):
        """Test that wrongly-sized registers raise an error during decomposition."""
        hamiltonian = build_hamiltonian(fragment_list(n_states=4, n_modes=2))
        wires = make_wires(4, 2)
        wires[register] = wires[register][:-1]
        op = make_op(hamiltonian, wires)
        with pytest.raises(ValueError, match=match):
            op.compute_decomposition(**op.arguments)

    def test_rejects_oversized_cache(self):
        """Test that an over-sized ``cache`` register is rejected (resource fn assumes ``2k``)."""
        hamiltonian = build_hamiltonian(fragment_list(n_states=4, n_modes=2))
        wires = make_wires(4, 2)
        wires["cache"] = list(wires["cache"]) + [max(wires["work"]) + 1]  # 2k + 1 wires
        op = make_op(hamiltonian, wires)
        with pytest.raises(ValueError, match="cache qubits"):
            op.compute_decomposition(**op.arguments)

    def test_accepts_list_hamiltonian(self):
        """Test that nested list/tuple Hamiltonian leaves are coerced to arrays."""
        hamiltonian = build_hamiltonian(fragment_list(n_states=2, n_modes=2))
        hamiltonian = qp.VibronicHamiltonian(*(t.tolist() for t in hamiltonian.tensors))
        op = make_op(hamiltonian, make_wires(2, 2))
        assert all(isinstance(t, np.ndarray) for t in op.arguments["hamiltonian"].tensors)

    def test_rejects_bad_electronic_size_at_construction(self):
        """Test that a wrongly-sized electronic register is rejected at construction time."""
        hamiltonian = build_hamiltonian(fragment_list(n_states=4, n_modes=2))
        wires = make_wires(4, 2)
        wires["electronic"] = wires["electronic"][:-1]
        with pytest.raises(ValueError, match="electronic states"):
            make_op(hamiltonian, wires)

    def test_rejects_non_divisible_vib_wires(self):
        """Test that a vibrational register not divisible by the number of modes is rejected at
        construction time."""
        hamiltonian = build_hamiltonian(fragment_list(n_states=2, n_modes=2))
        wires = make_wires(2, 2)
        wires["vib_wires"] = wires["vib_wires"][:-1]  # 3 wires, 2 modes -> not divisible
        with pytest.raises(ValueError, match="divisible by the number of modes"):
            make_op(hamiltonian, wires)

    def test_rejects_non_power_of_2_n_states(self):
        """Test that a non-power-of-2 number of electronic states is rejected."""
        hamiltonian = build_hamiltonian(fragment_list(n_states=3, n_modes=2))
        wires = make_wires(3, 2)
        with pytest.raises(ValueError, match="power of 2"):
            make_op(hamiltonian, wires)

    def test_rejects_unequal_mode_register_sizes(self):
        """Test that _validate_registers rejects vibrational-mode registers of differing sizes."""
        registers = {
            "electronic": [0],
            "cache": [1, 2, 3, 4],
            "coefficients": [5],
            "phase_gradient": [6],
            "work": [7, 8, 9, 10, 11, 12],
        }
        # The first mode has two wires while the second has one, which is invalid.
        mode_registers = [[13, 14], [15]]
        with pytest.raises(ValueError, match="same size"):
            _validate_registers(registers, mode_registers, n_modes=2, n_states=2)

    def test_wires_are_concrete_rejects_abstract_wires(self):
        """Test that ``_wires_are_concrete`` rejects ``AbstractWires`` placeholders.

        ``Wires(AbstractWires(n))`` would otherwise look concrete.
        """
        assert _wires_are_concrete(AbstractWires(2)) is False
        assert _wires_are_concrete([0, 1, 2]) is True

    def test_validate_registers_rejects_bad_electronic_size(self):
        """Test that ``_validate_registers`` rejects a wrongly-sized electronic register."""
        registers = {
            "electronic": [0],  # 1 wire, but n_states=4 needs 2
            "cache": [1, 2, 3, 4],
            "coefficients": [5],
            "phase_gradient": [6],
            "work": [7, 8, 9, 10, 11, 12],
        }
        mode_registers = [[13, 14], [15, 16]]
        with pytest.raises(ValueError, match="electronic states"):
            _validate_registers(registers, mode_registers, n_modes=2, n_states=4)

    def test_init_skips_validation_with_traced_wire_label(self):
        """Test that register-size validation is skipped when a wire label is traced.

        Uses an invalid ``vib_wires`` size to confirm the check is genuinely skipped.
        """
        hamiltonian = build_hamiltonian(fragment_list())
        wires = make_wires(2, 2)

        def make_traced(w0):
            op = qp.TrotterVibronic(
                evolution_time=0.5,
                num_trotter_steps=1,
                hamiltonian=hamiltonian,
                electronic_wires=[w0],
                vib_wires=wires["vib_wires"][:-1],  # invalid size, skipped since w0 is traced
                coefficient_wires=wires["coefficients"],
                phase_gradient_wires=wires["phase_gradient"],
                cache_wires=wires["cache"],
                work_wires=wires["work"],
            )
            assert op.name == "TrotterVibronic"
            return 0

        jax.make_jaxpr(make_traced)(np.asarray(wires["electronic"][0]))

    def test_init_accepts_traced_hamiltonian(self):
        """Test that a traced Hamiltonian is accepted and uses the ``(0, j)`` blocks structure."""
        hamiltonian = build_hamiltonian(fragment_list(n_states=2, n_modes=1))
        wires = make_wires(2, 1)

        def make_traced(constant):
            traced = replace(hamiltonian, constant=constant)
            op = qp.TrotterVibronic(
                evolution_time=0.5,
                num_trotter_steps=1,
                hamiltonian=traced,
                electronic_wires=wires["electronic"],
                vib_wires=wires["vib_wires"],
                coefficient_wires=wires["coefficients"],
                phase_gradient_wires=wires["phase_gradient"],
                cache_wires=wires["cache"],
                work_wires=wires["work"],
            )
            assert op.name == "TrotterVibronic"
            return 0

        jax.make_jaxpr(make_traced)(np.asarray(hamiltonian.constant))


# ---------------------------------------------------------------------------
# ------------------------------ Decomposition ------------------------------
# ---------------------------------------------------------------------------


class TestDecomposition:
    """Tests for the decomposition of ``TrotterVibronic``."""

    def test_zero_time_skips_arithmetic(self, seed):
        """Test that arithmetic is skipped when the evolution time is zero."""
        hamiltonian = build_hamiltonian(fragment_list(n_modes=3, seed=seed))
        op = make_op(hamiltonian, make_wires(2, 3), evolution_time=0.0)
        queue = decomposition_queue(op)
        arithmetic = (SemiAdder, OutMultiplier, SignedOutSquare, SignedOutMultiplier, AQFT)
        assert count_ops(queue, *arithmetic) == 0
        assert all(isinstance(o, (qp.Hadamard, qp.CNOT, QROM)) for o in queue)

    @pytest.mark.parametrize("num_steps", [1, 2, 3])
    def test_num_steps_scales(self, num_steps, seed):
        """Test that the number of queued operations scales linearly with the Trotter steps."""
        hamiltonian = build_hamiltonian(fragment_list(seed=seed))
        wires = make_wires(2, 2)
        one = decomposition_queue(make_op(hamiltonian, wires, num_trotter_steps=1))
        many = decomposition_queue(make_op(hamiltonian, wires, num_trotter_steps=num_steps))
        assert len(many) == num_steps * len(one)

    def test_constant_term_queues_semiadder(self, seed):
        """Test that a constant position term queues a SemiAdder."""
        fragments = [
            _single_fragment(2, 2, [()], seed),
            _single_fragment(2, 2, [("P", "P")], seed + 1),
        ]
        hamiltonian = build_hamiltonian(fragments)
        queue = decomposition_queue(make_op(hamiltonian, make_wires(2, 2), evolution_time=0.1))
        assert count_ops(queue, SemiAdder) > 0

    def test_kinetic_queues_aqft_no_basisstate(self, seed):
        """Test that the kinetic fragment queues an AQFT only at non-zero evolution time."""
        hamiltonian = build_hamiltonian(fragment_list(seed=seed))
        wires = make_wires(2, 2)
        zero = decomposition_queue(make_op(hamiltonian, wires, evolution_time=0.0))
        assert count_ops(zero, AQFT) == 0
        nonzero = decomposition_queue(make_op(hamiltonian, wires, evolution_time=0.1))
        assert count_ops(nonzero, AQFT) > 0
        assert count_ops(nonzero, qp.BasisState) == 0  # momentum coeffs loaded via ``PauliX``

    def test_basis_loading_uses_multix(self):
        """Test that non-zero momentum coefficients are loaded with ``MultiX``."""
        n_states, n_modes = 2, 1
        position = _zero_fragment(n_states, n_modes)
        kinetic = _zero_fragment(n_states, n_modes)
        for i in range(n_states):
            kinetic["kinetic"][i, i] = np.diag([3.0] * n_modes)
        hamiltonian = build_hamiltonian([position, kinetic])
        queue = decomposition_queue(make_op(hamiltonian, make_wires(n_states, n_modes), 1.0))
        assert count_ops(queue, qp.BasisState) == 0
        assert count_ops(queue, qp.MultiX) > 0

    def test_bilinear_queues_signed_out_multiplier(self):
        """Test that a bilinear fragment queues a SignedOutMultiplier."""
        fragments = [
            _single_fragment(2, 3, [("Q", "Q")], seed=0, skip_quadratic=True),
            _single_fragment(2, 3, [("P", "P")], seed=1),
        ]
        hamiltonian = build_hamiltonian(fragments)
        queue = decomposition_queue(make_op(hamiltonian, make_wires(2, 3), evolution_time=0.1))
        assert count_ops(queue, SignedOutMultiplier) > 0

    def test_resource_function_is_graph_compatible(self):
        """Test that ``compute_resources`` succeeds with abstractifiable operator keys."""
        hamiltonian = build_hamiltonian(fragment_list(seed=1))
        op = make_op(hamiltonian, make_wires(2, 2))
        rule = qp.list_decomps(qp.TrotterVibronic)[0]
        resources = rule.compute_resources(**op.arguments)
        assert resources.num_gates > 0

    @pytest.mark.parametrize("n_states, n_modes", [(2, 1), (2, 2), (4, 3)])
    def test_resources_use_branch_probs(self, n_states, n_modes, seed):
        """Test that the resource function weights the terms with ``branch_probs``, bounding the
        operations of the decomposition (see ``assert_resources_match_decomposition``)."""
        hamiltonian = build_hamiltonian(sparse_fragment_list(n_states, n_modes, seed))
        op = make_op(hamiltonian, make_wires(n_states, n_modes), num_trotter_steps=2)
        assert_resources_match_decomposition(op)

    @pytest.mark.parametrize(
        "magnitude, evolution_time, expected_prob",
        [(3e-9, 0.52, 0.5), (3e-9, 100.0, 1.0), (1e-7, 0.52, 1.0), (1e-7, 0.001, 0.5)],
    )
    def test_branch_probs_use_time_step(self, magnitude, evolution_time, expected_prob, seed):
        """Test that ``branch_probs`` take the time step into account, which scales the
        coefficients before they are compared against the skipping tolerance."""
        fragments = sparse_fragment_list(2, 2, seed)
        # Linear coefficients close to the skipping tolerance instead of exact zeros
        for i, fragment in enumerate(fragments[:-1]):
            fragment["linear"][..., i % 2] = magnitude
        hamiltonian = build_hamiltonian(fragments)
        op = make_op(hamiltonian, make_wires(2, 2), evolution_time=evolution_time)

        assert dict(op.arguments["branch_probs"])["linear"] == expected_prob
        assert_resources_match_decomposition(op)

    @pytest.mark.parametrize(
        "branch_probs, use_key, num_terms, expected",
        [
            (None, "linear", 10, 10),
            ((("constant", 0.5),), "linear", 10, 10),
            ((("linear", 0.25),), "linear", 10, 3),
            ((("quadratic", 0.7),), "quadratic", 10, 7),
            ((("bilinear", 0.0),), "bilinear", 10, 1),
            ((("kinetic", 0.0),), "kinetic", 0, 0),
        ],
    )
    def test_num_applied_terms(self, branch_probs, use_key, num_terms, expected):
        """Test that the number of applied terms is weighted with the probability of the term,
        rounded up and at least one for visited terms, and unweighted without probability."""
        assert _num_applied_terms(branch_probs, use_key, num_terms) == expected

    @pytest.mark.jax
    @pytest.mark.usefixtures("enable_and_disable_capture")
    @pytest.mark.parametrize("n_modes", [1, 2])
    def test_assert_valid(self, n_modes):
        """Test that ``TrotterVibronic`` passes ``assert_valid``."""
        hamiltonian = build_hamiltonian(fragment_list(n_states=2, n_modes=n_modes, seed=1))
        op = make_op(hamiltonian, make_wires(2, n_modes), evolution_time=0.5)
        qp.testing.assert_valid(
            op, skip_differentiation=True, skip_decomp_matrix_check=True, skip_wire_mapping=True
        )

    @pytest.mark.jax
    @pytest.mark.usefixtures("enable_and_disable_capture")
    def test_optional_work_wires_are_allocated(self):
        """Test that ``cache`` and ``work`` are optional and dynamically allocated when omitted."""
        hamiltonian = build_hamiltonian(fragment_list(n_states=2, n_modes=2, seed=1))
        wires = make_wires(2, 2)
        op = qp.TrotterVibronic(
            evolution_time=0.5,
            num_trotter_steps=1,
            hamiltonian=hamiltonian,
            electronic_wires=wires["electronic"],
            vib_wires=wires["vib_wires"],
            coefficient_wires=wires["coefficients"],
            phase_gradient_wires=wires["phase_gradient"],
            aqft_order=1,
        )
        assert len(op.arguments["cache_wires"]) == 0
        assert len(op.arguments["work_wires"]) == 0

        num_allocate, num_deallocate = count_allocations(op)
        assert num_allocate == 1
        assert num_deallocate == 1

        qp.testing.assert_valid(
            op, skip_differentiation=True, skip_decomp_matrix_check=True, skip_wire_mapping=True
        )

    @pytest.mark.jax
    @pytest.mark.usefixtures("enable_and_disable_capture")
    def test_optional_coefficient_wires_are_allocated(self):
        """Test that ``coefficient_wires`` is optional and dynamically allocated (sized to match
        ``phase_gradient_wires``) when omitted, alongside ``cache_wires``/``work_wires``."""
        hamiltonian = build_hamiltonian(fragment_list(n_states=2, n_modes=2, seed=1))
        wires = make_wires(2, 2)
        op = qp.TrotterVibronic(
            evolution_time=0.5,
            num_trotter_steps=1,
            hamiltonian=hamiltonian,
            electronic_wires=wires["electronic"],
            vib_wires=wires["vib_wires"],
            phase_gradient_wires=wires["phase_gradient"],
            aqft_order=1,
        )
        assert len(op.arguments["coefficient_wires"]) == 0
        assert len(op.arguments["cache_wires"]) == 0
        assert len(op.arguments["work_wires"]) == 0

        num_allocate, num_deallocate = count_allocations(op)
        assert num_allocate == 1
        assert num_deallocate == 1

        qp.testing.assert_valid(
            op, skip_differentiation=True, skip_decomp_matrix_check=True, skip_wire_mapping=True
        )

    def test_explicit_work_wires_are_not_allocated(self):
        """Test that providing ``cache``/``work`` explicitly skips the dynamic allocation."""
        hamiltonian = build_hamiltonian(fragment_list(n_states=2, n_modes=2, seed=1))
        op = make_op(hamiltonian, make_wires(2, 2))
        assert count_ops(decomposition_queue(op), Allocate) == 0

    @pytest.mark.capture
    @pytest.mark.parametrize("n_states", [2, 8])
    def test_position_fragments_loop_is_traced(self, n_states, seed):
        """Test that the position-fragment loop is a traced ``for_loop`` under capture, rather
        than unrolled by the fragment count: the traced decomposition contains a single position
        fragment per direction (forward and backward), regardless of the number of position
        fragments."""
        from jax._src.core import ClosedJaxpr, Jaxpr

        def count_eqns(jaxpr, predicate):
            count = sum(predicate(eqn) for eqn in jaxpr.eqns)
            for eqn in jaxpr.eqns:
                for val in eqn.params.values():
                    if isinstance(val, ClosedJaxpr):
                        val = val.jaxpr
                    if isinstance(val, Jaxpr):
                        count += count_eqns(val, predicate)
            return count

        def is_position_fragment(eqn):
            return getattr(eqn.params.get("op_cls"), "__name__", None) == "ChangeOpBasis2"

        hamiltonian = build_hamiltonian(fragment_list(n_states=n_states, n_modes=1, seed=seed))
        op = make_op(hamiltonian, make_wires(n_states, 1), evolution_time=0.3)
        decomposition = qp.list_decomps(qp.TrotterVibronic)[0]
        jaxpr = jax.make_jaxpr(lambda: decomposition(**op.arguments))().jaxpr
        # ``num_fragments == n_states`` here; an unrolled fragment loop would emit ``n_states``
        # position fragments per direction instead of one traced fragment.
        assert count_eqns(jaxpr, is_position_fragment) == 2

    @pytest.mark.capture
    @pytest.mark.parametrize("n_states, n_modes", [(2, 2), (4, 3)])
    def test_term_branch_prob_hints(self, n_states, n_modes, seed):
        """Test that the conditionals skipping terms with vanishing coefficients carry
        ``branch-prob`` hints that reproduce the number of applied terms."""
        hamiltonian = build_hamiltonian(sparse_fragment_list(n_states, n_modes, seed))
        num_steps = 2
        wires = make_wires(n_states, n_modes)
        op = make_op(hamiltonian, wires, num_trotter_steps=num_steps)
        decomposition = qp.list_decomps(qp.TrotterVibronic)[0]

        def traced_decomposition(*tensors):
            # The hints must not rely on concrete Hamiltonian data within the decomposition
            traced_hamiltonian = qp.VibronicHamiltonian(*tensors)
            return decomposition(**(op.arguments | {"hamiltonian": traced_hamiltonian}))

        plxpr = jax.make_jaxpr(traced_decomposition)(*hamiltonian.tensors)
        # The conditionals are nested in the fragment operators
        assert hint_helpers.cond_hints(plxpr.jaxpr) == []

        with qp.capture.pause():
            counts = Counter(o.name for o in decomposition_queue(op))
            nested = fragment_ops(op)
        ops = {o.name: o for o in nested}
        diagonalizations = {
            o.arguments["inverse"]: o for o in nested if o.name == "XorDiagonalization"
        }

        # Infer the number of applied terms from the arithmetic operations specific to them
        num_fragments = hamiltonian.num_fragments
        position_visits = 2 * num_fragments * num_steps
        num_pairs = n_modes * (n_modes - 1) // 2
        # A half-signed multiplier with an ``m``-wire signed register emits one ``SemiAdder`` and
        # ``2 min(m, b + 1)`` controlled ``MultiX`` gates. Its signed register is a mode register
        # for linear terms and the cache register for bilinear terms.
        k, b = len(wires["vib_wires"]) // n_modes, len(wires["coefficients"])
        num_bilinear = counts["SignedOutMultiplier"]
        num_ctrl_multix_linear = counts["C(MultiX)"] - 2 * min(2 * k, b + 1) * num_bilinear
        num_linear = num_ctrl_multix_linear / (2 * min(k, b + 1))
        p_kinetic = counts["AQFT"] / (num_steps * n_modes)
        p_constant = (counts["SemiAdder"] - num_linear - num_bilinear) / position_visits
        p_linear = num_linear / (position_visits * n_modes)
        p_quadratic = (counts["SignedOutSquare"] - counts["AQFT"]) / (position_visits * n_modes)
        p_bilinear = num_bilinear / (position_visits * num_pairs)

        def skip_hint(p):
            # The skipping branch is the true branch
            return pytest.approx((1 - p, p))

        n = int(qp.math.ceil_log2(n_states))
        diag = [pytest.approx((p, 1 - p)) for p in _diagonalize_probs(num_fragments, n)]
        terms = [skip_hint(p) for p in (p_constant, p_linear, p_quadratic, p_bilinear)]
        assert traced_rule_hints(ops["VibronicPositionFragment"], "coefficients") == terms
        assert traced_rule_hints(ops["VibronicKineticFragment"], "coefficients") == [
            skip_hint(p_kinetic)
        ]
        assert set(diagonalizations) == {False, True}
        for diagonalization in diagonalizations.values():
            assert traced_rule_hints(diagonalization, "fragment_idx") == diag

    @pytest.mark.capture
    def test_branch_probs_argument(self, seed):
        """Test that ``branch_probs`` is computed from a concrete Hamiltonian and evolution time,
        omitted if either is traced, and that provided values are used as ``branch-prob`` hints."""
        fragments = fragment_list(n_states=2, n_modes=2, seed=seed)
        # A single position fragment, so that all conditionals belong to terms
        hamiltonian = build_hamiltonian([fragments[0], fragments[-1]])
        wires = make_wires(2, 2)

        # The fragment has no bilinear terms
        expected = (
            ("constant", 1.0),
            ("linear", 1.0),
            ("quadratic", 1.0),
            ("bilinear", 0.0),
            ("kinetic", 1.0),
        )
        assert make_op(hamiltonian, wires).arguments["branch_probs"] == expected

        def make_traced(constant, evolution_time):
            traced_op = make_op(replace(hamiltonian, constant=constant), wires)
            assert traced_op.arguments["branch_probs"] is None
            traced_op = make_op(hamiltonian, wires, evolution_time=evolution_time)
            assert traced_op.arguments["branch_probs"] is None
            return 0

        jax.make_jaxpr(make_traced)(hamiltonian.constant, 0.52)

        op = make_op(hamiltonian, wires, branch_probs={"kinetic": 0.25, "constant": 0.5})
        assert op.arguments["branch_probs"] == (("constant", 0.5), ("kinetic", 0.25))
        decomposition = qp.list_decomps(qp.TrotterVibronic)[0]
        plxpr = jax.make_jaxpr(lambda: decomposition(**op.arguments))()
        assert hint_helpers.cond_hints(plxpr.jaxpr) == []
        with qp.capture.pause():
            ops = {o.name: o for o in fragment_ops(op)}
        position_hints = traced_rule_hints(ops["VibronicPositionFragment"], "coefficients")
        assert position_hints == [(0.5, 0.5), None, None, None]
        kinetic_hints = traced_rule_hints(ops["VibronicKineticFragment"], "coefficients")
        assert kinetic_hints == [(0.75, 0.25)]

    @pytest.mark.capture
    @pytest.mark.parametrize("interface", ["numpy", "jax"])
    def test_branch_probs_with_closed_over_hamiltonian(self, interface, seed):
        """Test that ``branch_probs`` is computed from a concrete Hamiltonian that is closed over
        while tracing, e.g., in a captured circuit, and matches the value computed eagerly."""
        hamiltonian = build_hamiltonian(fragment_list(n_states=2, n_modes=2, seed=seed))
        hamiltonian = replace(
            hamiltonian,
            **{
                name: qp.math.asarray(getattr(hamiltonian, name), like=interface)
                for name in ("constant", "linear", "quadratic", "kinetic")
            },
        )
        wires = make_wires(2, 2)
        expected = make_op(hamiltonian, wires).arguments["branch_probs"]
        assert expected is not None

        def circuit():
            assert make_op(hamiltonian, wires).arguments["branch_probs"] == expected
            return 0

        _ = jax.make_jaxpr(circuit)()


class TestFragmentOperators:
    """Tests for the operators that the decomposition of ``TrotterVibronic`` is built from."""

    @pytest.mark.parametrize("inverse", [False, True])
    @pytest.mark.parametrize("fragment_idx", range(4))
    def test_xor_diagonalization_matches_function(self, fragment_idx, inverse):
        """Test that ``_XorDiagonalization`` decomposes into the diagonalization circuit."""
        wires = [0, 1]
        op = _XorDiagonalization(fragment_idx, wires, num_fragments=4, inverse=inverse)
        with qp.queuing.AnnotatedQueue() as q:
            _diagonalize_vibronic_circuit(fragment_idx, wires, 4, inverse=inverse)
        assert [repr(o) for o in op.decomposition()] == [repr(o) for o in q.queue]

    @pytest.mark.parametrize("n_states", [4, 8])
    def test_xor_resources_match_decomposition(self, n_states):
        """Test that the resources of ``_XorDiagonalization`` match its decomposition for the
        fragment index with all bits set, which applies one Hadamard and ``n - 1`` CNOTs."""
        op = make_fragment_op("xor", n_states=n_states)
        actual = Counter(o.name for o in op.decomposition())
        assert actual == Counter({"Hadamard": 1, "CNOT": int(np.log2(n_states)) - 1})
        assert resource_names(op) == actual

    @pytest.mark.parametrize("dense", [True, False])
    @pytest.mark.parametrize("name", ["position", "kinetic"])
    def test_resources_match_decomposition(self, name, dense, seed):
        """Test that the resources of the fragment operators match their decompositions if all
        terms are applied, and bound them if some terms are skipped."""
        op = make_fragment_op(name, seed=seed, dense=dense)
        actual = Counter(o.name for o in op.decomposition())
        assert actual
        if dense:
            assert resource_names(op) == actual
        else:
            assert resource_names(op) >= actual

    @pytest.mark.jax
    @pytest.mark.usefixtures("enable_and_disable_capture")
    @pytest.mark.parametrize("name", ["xor", "position", "kinetic", "half_signed"])
    def test_assert_valid(self, name):
        """Test that the fragment operators and the half-signed multiplier pass
        ``assert_valid``."""
        op = make_fragment_op(name)
        qp.testing.assert_valid(
            op, skip_differentiation=True, skip_decomp_matrix_check=True, skip_wire_mapping=True
        )


# ---------------------------------------------------------------------------
# ------------------------------- Execution ---------------------------------
# ---------------------------------------------------------------------------


def test_default_qubit_execution():
    """Test that a small vibronic Trotter circuit executes on default.qubit."""
    n_states, n_modes, k, b = 2, 1, 3, 2
    n = int(qp.math.ceil_log2(n_states))
    hamiltonian = qp.VibronicHamiltonian(
        constant=np.zeros((1, n_states, n_states)),
        linear=np.zeros((1, n_states, n_states, n_modes)),
        quadratic=np.zeros((1, n_states, n_states, n_modes, n_modes)),
        kinetic=np.einsum("ab,cd->abcd", np.eye(n_states), np.diag(0.3 * np.ones(n_modes))),
    )
    wires = qp.registers(
        {
            "electronic": n,
            "vib_wires": n_modes * k,
            "cache": 2 * k,
            "coefficients": b,
            "phase_gradient": b,
            "work": max(n - 1, b + 1, 2 * k + 2),
        }
    )
    num_wires = max(w for reg in wires.values() for w in reg) + 1
    dev = qp.device("default.qubit", wires=num_wires)

    @qp.qnode(dev)
    def circuit():
        make_op(hamiltonian, wires, evolution_time=1.0, num_trotter_steps=1)
        return qp.state()

    state = circuit()
    assert np.all(np.isfinite(state))
    assert np.isclose(np.linalg.norm(state), 1.0)


def _binary_decimals_int(value, precision):
    """Integer that ``binary_decimals(value, precision, unit=2*pi)`` encodes (big-endian)."""
    bits = qp.math.binary_decimals(value, precision, unit=2 * np.pi)
    return int(np.dot(np.asarray(bits), 2 ** np.arange(precision)[::-1]))


def _phase_gradient_int(hamiltonian, wires, mode_value=0, electronic_state=0, evolution_time=1.0):
    """Run ``TrotterVibronic`` with the phase-gradient register prepared in ``|0>`` and return the
    integer it holds afterwards.

    Preparing the phase-gradient register (and everything else) in a computational basis state
    turns the phase-gradient arithmetic into an exact integer accumulation: every sub-operation
    permutes basis states, so the final register content is a single basis state whose integer can
    be predicted exactly from ``binary_decimals`` -- no phase-gradient resource state, no
    truncation error, no statevector comparison (see `Motlagh et al, arXiv:2411.13669`).
    """
    k = len(wires["vib_wires"])
    n = len(wires["electronic"])
    num_wires = max(w for reg in wires.values() for w in reg) + 1
    dev = qp.device("default.qubit", wires=num_wires)

    @qp.qnode(dev)
    def circuit():
        if mode_value:
            qp.BasisState(qp.math.int_to_binary(mode_value, k), wires=wires["vib_wires"])
        if electronic_state:
            qp.BasisState(qp.math.int_to_binary(electronic_state, n), wires=wires["electronic"])
        make_op(hamiltonian, wires, evolution_time=evolution_time, num_trotter_steps=1)
        return qp.probs(wires=wires["phase_gradient"])

    probs = circuit()
    return int(np.argmax(probs))


class TestNumericalCorrectness:
    """Exact checks of the accumulated phase-gradient integer (mod ``2**b``).

    Predicts the result from ``binary_decimals``; fails if the wrong phases are applied.
    """

    @pytest.mark.parametrize("electronic_state, m", [(0, 5), (1, 3)])
    def test_constant_term_phase(self, electronic_state, m):
        """A diagonal constant fragment adds ``binary_decimals(c/2)`` per pass (twice per step)."""
        n_states, n_modes, k, b = 2, 1, 3, 4
        # Choose the constant as an exact fraction of 2*pi so ``binary_decimals`` is exact:
        # ``c / 2 = 2*pi * m / 2**b``.
        c = 2 * np.pi * m / 2 ** (b - 1)
        constant = np.zeros((1, n_states, n_states))
        constant[0, electronic_state, electronic_state] = c
        hamiltonian = qp.VibronicHamiltonian(
            constant=constant,
            linear=np.zeros((1, n_states, n_states, n_modes)),
            quadratic=np.zeros((1, n_states, n_states, n_modes, n_modes)),
            kinetic=np.zeros((n_states, n_states, n_modes, n_modes)),
        )
        wires = make_wires(n_states, n_modes, k=k, b=b)
        got = _phase_gradient_int(hamiltonian, wires, electronic_state=electronic_state)
        # Coefficients are negated before loading (phase-gradient sign convention), so the
        # accumulated integer is ``-2 * m`` rather than ``2 * m`` (both mod ``2**b``).
        expected = (2 * _binary_decimals_int(-c / 2, b)) % (2**b)
        assert got == expected == (-2 * m) % (2**b)

    def test_linear_term_phase(self):
        """A linear fragment multiplies ``binary_decimals(lambda/2)`` by the (signed) mode value,
        exercising the half-signed multiplier."""
        n_states, n_modes, k, b = 2, 1, 3, 5
        m, q = 2, 3  # linear coefficient -> bd integer ``m``; positive mode value ``q``
        lam = 2 * np.pi * m / 2 ** (b - 1)
        linear = np.zeros((1, n_states, n_states, n_modes))
        linear[0, 0, 0, 0] = lam
        hamiltonian = qp.VibronicHamiltonian(
            constant=np.zeros((1, n_states, n_states)),
            linear=linear,
            quadratic=np.zeros((1, n_states, n_states, n_modes, n_modes)),
            kinetic=np.zeros((n_states, n_states, n_modes, n_modes)),
        )
        wires = make_wires(n_states, n_modes, k=k, b=b)
        got = _phase_gradient_int(hamiltonian, wires, mode_value=q, electronic_state=0)
        # Negated coefficient (see ``test_constant_term_phase``) times the (signed) mode value.
        expected = (2 * _binary_decimals_int(-lam / 2, b) * q) % (2**b)
        assert got == expected == (-2 * m * q) % (2**b)

    @pytest.mark.parametrize("num_extra_pg_wires", [0, 2])
    @pytest.mark.parametrize("mode_value", [0, 1, -1])
    def test_sign_matches_exact_evolution(self, mode_value, num_extra_pg_wires):
        """With a genuine phase-gradient state the template realizes ``e^{-iHt}`` (not
        ``e^{+iHt}``): the global sign that the integer-accumulation tests above cannot see.

        A single position fragment (kinetic zero) is diagonal, so one Trotter step is exact and
        the electronic register picks up the diagonal phase ``e^{-i theta_a}`` per electronic
        state ``a``. Comparing the measured relative phase against the exact one pins the sign.
        Phase-gradient wires beyond the first ``b`` must not change the result.
        """
        n_states, n_modes, k, b = 2, 1, 2, 3
        t = 1.0
        # Exact binary fractions of 2*pi (so ``binary_decimals`` is exact): coeff = 2*pi*m/2**(b-1).
        scale = 2 * np.pi / 2 ** (b - 1)
        const_m, lin_m, quad_m = [1, -1], [1, -1], [1, 0]
        constant = np.zeros((1, n_states, n_states))
        linear = np.zeros((1, n_states, n_states, n_modes))
        quadratic = np.zeros((1, n_states, n_states, n_modes, n_modes))
        for a in range(n_states):
            constant[0, a, a] = const_m[a] * scale
            linear[0, a, a, 0] = lin_m[a] * scale
            quadratic[0, a, a, 0, 0] = quad_m[a] * scale
        hamiltonian = qp.VibronicHamiltonian(
            constant=constant,
            linear=linear,
            quadratic=quadratic,
            kinetic=np.zeros((n_states, n_states, n_modes, n_modes)),
        )
        wires = make_wires(n_states, n_modes, k=k, b=b, num_extra_pg_wires=num_extra_pg_wires)
        num_wires = max(w for reg in wires.values() for w in reg) + 1
        dev = qp.device("default.qubit", wires=num_wires)

        @qp.qnode(dev)
        def circuit():
            qp.Hadamard(wires["electronic"][0])  # electronic |+>
            if mode_value:
                qp.BasisState(qp.math.int_to_binary(mode_value % 2**k, k), wires=wires["vib_wires"])
            qp.PhaseGradientStatePrep(wires["phase_gradient"])
            make_op(hamiltonian, wires, evolution_time=t, num_trotter_steps=1)
            return qp.density_matrix(wires=wires["electronic"])

        measured = np.angle(circuit()[1, 0])

        def theta(a):
            q = mode_value
            return t * (
                constant[0, a, a] + linear[0, a, a, 0] * q + quadratic[0, a, a, 0, 0] * q**2
            )

        expected = -(theta(1) - theta(0))  # arg(e^{-i theta_1} conj(e^{-i theta_0}))
        assert np.isclose(np.exp(1j * measured), np.exp(1j * expected))

    def test_kinetic_aqft_with_phase_gradient_rotations(self):
        """Test that the ``AQFT`` of the kinetic fragment may be decomposed into phase-gradient
        rotations that reuse the coefficient wires as angle wires, which requires the coefficient
        register to be zeroed during the ``AQFT``."""
        n_states, n_modes, k, b = 2, 1, 2, 4
        # The kinetic coefficient loads the bitstring 0101 into the coefficient register. For most
        # other bitstrings, a coefficient register that is occupied during the ``AQFT`` leads to a
        # global phase or to an error that commutes with the kinetic evolution, and thus would
        # not be detected.
        kinetic = 2 * np.pi * 11 / 2**b
        hamiltonian = qp.VibronicHamiltonian(
            constant=np.zeros((1, n_states, n_states)),
            linear=np.zeros((1, n_states, n_states, n_modes)),
            quadratic=np.zeros((1, n_states, n_states, n_modes, n_modes)),
            kinetic=np.einsum("ab,cd->abcd", np.eye(n_states), np.diag([kinetic])),
        )
        wires = make_wires(n_states, n_modes, k=k, b=b)
        num_wires = max(w for reg in wires.values() for w in reg) + 1
        rz_rule = make_rz_to_phase_gradient_decomp(
            wires["coefficients"], wires["phase_gradient"], wires["work"][: b - 1]
        )
        gate_set = {
            "Hadamard",
            "SWAP",
            "CNOT",
            "PauliX",
            "RX",
            "RY",
            "GlobalPhase",
            "MultiX",
            "C(MultiX)",
            "SemiAdder",
            "QROM",
            "OutMultiplier",
            "SignedOutSquare",
            "Adjoint(SignedOutSquare)",
            "PhaseGradientStatePrep",
        }

        @qp.qnode(qp.device("default.qubit", wires=num_wires))
        def circuit():
            mode_0, mode_1 = wires["vib_wires"]
            qp.Hadamard(mode_0)
            qp.Hadamard(mode_1)
            qp.RY(0.4, mode_1)
            qp.RX(0.7, mode_0)
            qp.CNOT([mode_0, mode_1])
            qp.PhaseGradientStatePrep(wires["phase_gradient"])
            make_op(hamiltonian, wires, evolution_time=1.0, num_trotter_steps=1)
            return qp.state()

        expected = circuit()
        # pylint: disable-next=protected-access
        pg_circuit = qp.transforms._tape_decompose(
            circuit, gate_set=gate_set, fixed_decomps={qp.RZ: rz_rule}
        )
        assert count_ops(qp.workflow.construct_tape(pg_circuit)().operations, SemiAdder) > 0
        assert np.isclose(np.abs(np.vdot(expected, pg_circuit())), 1.0)


# ---------------------------------------------------------------------------
# --------------------------- Extra data helpers ----------------------------
# ---------------------------------------------------------------------------


# pylint: disable-next=too-many-arguments
def _single_fragment(n_states, n_modes, include_op_types, seed=0, skip_quadratic=False, m=0):
    """Build a single random position or kinetic dense fragment for targeted tests.

    ``m`` is the XOR shift of the populated electronic blocks; as position fragment ``i``, it must
    equal ``i`` to match the ``(0, i)`` diagonalization convention.
    """
    rng = np.random.default_rng(seed)
    fragment = _zero_fragment(n_states, n_modes)

    if include_op_types == [("P", "P")]:
        diagonal = np.diag(rng.random(n_modes))
        for i in range(n_states):
            fragment["kinetic"][i, i] = diagonal
        return fragment

    op_type_to_key = {(): "constant", ("Q",): "linear", ("Q", "Q"): "quadratic"}
    elec_ids = [(i, i ^ m) for i in range(n_states) if i ^ m < n_states]
    for i, j in elec_ids:
        for op_type in include_op_types:
            tensor = rng.random((n_modes,) * len(op_type))
            if len(op_type) == 2:
                tril = 0 if skip_quadratic else -1
                tensor[np.tril_indices(n_modes, k=tril)] = 0.0
            key = op_type_to_key[op_type]
            fragment[key][i, j] = fragment[key][j, i] = tensor
    return fragment
