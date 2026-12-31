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
"""Tests of the Fast Fermionic Fourier Transform (FFFT)."""

import hint_helpers
import numpy as np
import pytest

import pennylane2 as qp
from pennylane2 import FermionicSWAP, PauliZ, device, qnode
from pennylane2.decomposition_rules.templates.subroutines.ffft import _permute_and_apply_parallel
from pennylane2.measurements import state
from pennylane2.templates import BasisEmbedding
from pennylane2.templates.subroutines.ffft import (
    FFFT,
    TwoWireFFT,
)
from pennylane2.testing import assert_decomposable
from pennylane2.wires import Wires

dev = device("default.qubit")


@qnode(dev)
def ffft(wires, input=None):
    if input is not None:
        BasisEmbedding(input, wires)
    FFFT(wires)
    return state()


@pytest.mark.parametrize(
    "wires",
    [
        (0, 1),
        (0, 1, 2, 3),
        (0, 1, 2, 3, 4, 5, 6, 7),
        (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
    ],
)
@pytest.mark.usefixtures("enable_and_disable_capture")
def test_ffft_decomposition_new(wires):
    op = FFFT(wires)

    assert_decomposable(op)


@pytest.mark.usefixtures("enable_and_disable_capture")
def test_two_wire_fft_decomposition():
    """Test that TwoWireFFT has a decomposition matching its matrix."""
    assert_decomposable(TwoWireFFT(wires=[0, 1]))


def test_ffft_on_lightning():
    """Test that FFFT runs on a device without native TwoWireFFT support."""

    def circuit():
        BasisEmbedding([0, 1, 1, 0], wires=range(4))
        FFFT(wires=range(4))
        return state()

    expected = qnode(device("default.qubit", wires=4))(circuit)()
    result = qnode(device("lightning.qubit", wires=4))(circuit)()

    assert np.allclose(result, expected)


@pytest.mark.parametrize(
    "wires, error_type, error_msg",
    [
        (tuple(), ValueError, "The number of wires must be at least 2"),
        ((0, 1, 2), NotImplementedError, "powers of two"),
        ((0, 1, 2, 3, 4, 5), NotImplementedError, "powers of two"),
    ],
)
def test_raises(wires, error_type, error_msg):
    with pytest.raises(error_type, match=error_msg):
        FFFT(wires)


_ffft_circuit_cases = [
    ((0, 1), [TwoWireFFT(Wires([0, 1]))]),
    (
        (0, 1, 2, 3),
        [
            TwoWireFFT(wires=[0, 1]),
            TwoWireFFT(wires=[2, 3]),
            PauliZ(2) ** 0.0,
            PauliZ(3) ** 0.5,
            FermionicSWAP(np.pi, wires=[1, 2]),
            TwoWireFFT(wires=[0, 1]),
            TwoWireFFT(wires=[2, 3]),
            FermionicSWAP(np.pi, wires=[1, 2]),
        ],
    ),
    (
        (0, 1, 2, 3, 4, 5, 6, 7),
        [
            TwoWireFFT(wires=[0, 1]),
            TwoWireFFT(wires=[2, 3]),
            PauliZ(2) ** 0.0,
            PauliZ(3) ** 0.5,
            FermionicSWAP(np.pi, wires=[1, 2]),
            TwoWireFFT(wires=[0, 1]),
            TwoWireFFT(wires=[2, 3]),
            FermionicSWAP(np.pi, wires=[1, 2]),
            TwoWireFFT(wires=[4, 5]),
            TwoWireFFT(wires=[6, 7]),
            PauliZ(6) ** 0.0,
            PauliZ(7) ** 0.5,
            FermionicSWAP(np.pi, wires=[5, 6]),
            TwoWireFFT(wires=[4, 5]),
            TwoWireFFT(wires=[6, 7]),
            FermionicSWAP(np.pi, wires=[5, 6]),
            PauliZ(4) ** 0.0,
            PauliZ(5) ** 0.25,
            PauliZ(6) ** 0.5,
            PauliZ(7) ** 0.75,
            FermionicSWAP(np.pi, wires=[3, 4]),
            FermionicSWAP(np.pi, wires=[2, 3]),
            FermionicSWAP(np.pi, wires=[4, 5]),
            FermionicSWAP(np.pi, wires=[1, 2]),
            FermionicSWAP(np.pi, wires=[3, 4]),
            FermionicSWAP(np.pi, wires=[5, 6]),
            TwoWireFFT(wires=[0, 1]),
            TwoWireFFT(wires=[2, 3]),
            TwoWireFFT(wires=[4, 5]),
            TwoWireFFT(wires=[6, 7]),
            FermionicSWAP(np.pi, wires=[1, 2]),
            FermionicSWAP(np.pi, wires=[3, 4]),
            FermionicSWAP(np.pi, wires=[5, 6]),
            FermionicSWAP(np.pi, wires=[2, 3]),
            FermionicSWAP(np.pi, wires=[4, 5]),
            FermionicSWAP(np.pi, wires=[3, 4]),
        ],
    ),
]


@pytest.mark.parametrize("wires, expected_circuit", _ffft_circuit_cases)
def test_ffft_circuit(wires, expected_circuit):
    """Test that FFFT decomposes into the correct operations."""
    ops = FFFT(wires).decomposition()

    assert len(ops) == len(expected_circuit)
    for op, expected in zip(ops, expected_circuit, strict=True):
        qp.assert_equal(op, expected)


@pytest.mark.capture
@pytest.mark.parametrize("wires, expected_circuit", _ffft_circuit_cases)
def test_ffft_circuit_capture(wires, expected_circuit):
    """Test that FFFT decomposes into the correct operations under capture."""
    import jax

    op = FFFT(wires)
    rule = qp.list_decomps(FFFT)[0]

    plxpr = qp.capture.make_plxpr(rule, autograph=False)(wires=op.wires)
    flat_args = jax.tree.leaves({"wires": op.wires})
    tape = qp.testing.plxpr_to_tape(plxpr.jaxpr, plxpr.consts, *flat_args)
    ops = tape.operations

    assert len(ops) == len(expected_circuit)
    for actual, expected in zip(ops, expected_circuit, strict=True):
        assert type(actual) is type(expected)
        assert actual.wires == expected.wires
        if actual.data:
            assert np.allclose(actual.data, expected.data)


@pytest.mark.capture
@pytest.mark.parametrize("n_wires", [4, 8, 16])
def test_ffft_num_iters_hints(n_wires):
    """Test that the permutation loops with dynamic bounds carry ``num-iters`` hints that
    reproduce the number of ``FermionicSWAP`` gates."""
    import jax

    def permutation():
        wires = qp.math.array(list(range(n_wires)), like="jax")
        _permute_and_apply_parallel(wires, TwoWireFFT)

    plxpr = jax.make_jaxpr(permutation)()
    ops = qp.testing.plxpr_to_tape(plxpr.jaxpr, plxpr.consts).operations
    num_fswaps = sum(isinstance(op, FermionicSWAP) for op in ops)

    num_layers = n_wires // 2 - 1
    # Only the swaps within each layer have dynamic bounds, the loops over layers and the
    # operator loop are static.
    swaps_per_layer = (num_layers + 1) / 2
    hints = [None, swaps_per_layer, None, None, swaps_per_layer]
    assert hint_helpers.loop_hints(plxpr.jaxpr) == hints
    assert 2 * num_layers * swaps_per_layer == num_fswaps


def fermionic_superposition_state(amplitudes):
    n = len(amplitudes)
    st = np.zeros(1 << n)
    for m in range(n):
        st[1 << (n - m - 1)] = amplitudes[m]
    return st / np.linalg.norm(st)


@pytest.mark.parametrize(
    "amplitudes",
    [
        (1, 0),
        (0, 1),
        (1, 0, 0, 0),
        (0, 1, 0, 0),
        (0, 0, 1, 0),
        (0, 0, 0, 1),
    ],
)
def test_ffft_correct(amplitudes):
    n = len(amplitudes)

    def ft(k, m):
        return sum(np.exp(-2j * (k / m) * np.pi) ** j * amplitudes[j] for j in range(m)) / np.sqrt(
            m
        )

    modes = [ft(k, n) for k in range(n)]

    initial = fermionic_superposition_state(amplitudes)
    expected = fermionic_superposition_state(modes)

    result = ffft(list(range(n**2)), initial)

    for elem in np.argwhere(expected):
        assert elem in np.argwhere(result)
