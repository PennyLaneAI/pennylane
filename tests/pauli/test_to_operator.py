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
"""Tests for constructing operators from Pauli representations."""

from enum import IntEnum

import numpy as np
import pytest

import pennylane2 as qp
from pennylane2.exceptions import WireError
from pennylane2.ops._pauli_conversion import _cached_factor
from pennylane2.pauli import PauliSentence, PauliWord, to_operator
from pennylane2.wires import Wires


class _IntWire(IntEnum):
    THREE = 3


@pytest.mark.parametrize("value", [1, {}, qp.X(0)])
def test_invalid_input(value):
    """Only Pauli data types are accepted."""
    with pytest.raises(TypeError, match="Expected a PauliWord or PauliSentence"):
        to_operator(value)


@pytest.mark.parametrize(
    "value",
    [
        PauliWord({2: "X", 0: "Y"}),
        PauliSentence({PauliWord({2: "X", 0: "Y"}): 1.0}),
    ],
)
def test_identity_wires_do_not_change_non_identity_wires(value):
    """Identity wires do not reorder or extend non-identity Pauli factors."""
    op = to_operator(value, identity_wires=[0, 1, 2])

    assert op.wires == qp.wires.Wires([2, 0])


def test_identity_wires_in_mixed_sentence():
    """Only the identity term receives the explicitly supplied wires."""
    sentence = PauliSentence({PauliWord({0: "X"}): 2.0, PauliWord({}): 3.0})

    op = to_operator(sentence, identity_wires=[4, 5])

    qp.assert_equal(op.operands[0], 2.0 * qp.X(0))
    qp.assert_equal(op.operands[1], 3.0 * qp.Identity([4, 5]))


def test_batched_coefficients(interface):
    """Conversion retains coefficient tensors and their broadcast dimension."""
    coefficients = qp.math.array([2.0, 3.0], like=interface.replace("-jit", ""))
    word = PauliWord({0: "X"})
    sentence = PauliSentence({word: coefficients})

    op = to_operator(sentence)

    assert op.scalar is coefficients
    assert op.batch_size == 2
    assert qp.math.allclose(qp.matrix(op), [[[0, 2], [2, 0]], [[0, 3], [3, 0]]])


@pytest.mark.jax
def test_capture_after_cache_warmup():
    """Each trace constructs its own Pauli factors after an eager conversion."""
    import jax

    word = PauliWord({0: "X"})
    to_operator(word)

    for _ in range(2):
        with qp.capture.toggle_ctx(True), jax.checking_leaks():
            closed = jax.make_jaxpr(lambda: to_operator(word))()

        assert len(closed.jaxpr.eqns) == 1
        qp.testing.assert_eqn_matches_op(closed.jaxpr.eqns[0], qp.X)


@pytest.mark.parametrize("pauli", ["I", "X", "Y", "Z"])
@pytest.mark.parametrize(
    ("alt_wire", "int_wire"),
    [
        (True, 1),
        (False, 0),
        (np.int64(3), 3),
        (_IntWire.THREE, 3),
    ],
)
def test_cached_factor_distinguishes_wire_types(pauli, alt_wire, int_wire):
    """Cached Pauli factors do not leak wire label types across equal-valued keys."""
    expected_alt_wire = Wires(alt_wire)[0]
    try:
        _cached_factor.cache_clear()
        op_alt_first = _cached_factor(pauli, alt_wire)
        op_int_second = _cached_factor(pauli, int_wire)
        assert type(op_alt_first.wires[0]) is type(expected_alt_wire)
        assert op_alt_first.wires[0] == alt_wire
        assert type(op_int_second.wires[0]) is type(int_wire)
        assert op_int_second.wires[0] == int_wire

        _cached_factor.cache_clear()
        op_int_first = _cached_factor(pauli, int_wire)
        op_alt_second = _cached_factor(pauli, alt_wire)
        assert type(op_int_first.wires[0]) is type(int_wire)
        assert op_int_first.wires[0] == int_wire
        assert type(op_alt_second.wires[0]) is type(expected_alt_wire)
        assert op_alt_second.wires[0] == alt_wire
    finally:
        _cached_factor.cache_clear()


@pytest.mark.parametrize("pauli", ["X", "Y", "Z"])
@pytest.mark.parametrize(
    "as_sentence",
    [
        pytest.param(False, id="PauliWord"),
        pytest.param(True, id="PauliSentence"),
    ],
)
@pytest.mark.parametrize(
    ("alt_wire", "int_wire"),
    [
        (True, 1),
        (False, 0),
        (np.int64(3), 3),
        (_IntWire.THREE, 3),
    ],
)
def test_to_operator_distinguishes_wire_types(pauli, as_sentence, alt_wire, int_wire):
    """to_operator preserves wire label types for equal-valued PauliWord and PauliSentence wires."""
    expected_alt_wire = Wires(alt_wire)[0]

    def _wrap(wire):
        word = PauliWord({wire: pauli})
        return PauliSentence({word: 2.0}) if as_sentence else word

    try:
        _cached_factor.cache_clear()
        op_alt_first = to_operator(_wrap(alt_wire))
        op_int_second = to_operator(_wrap(int_wire))
        assert type(op_alt_first.wires[0]) is type(expected_alt_wire)
        assert op_alt_first.wires[0] == alt_wire
        assert type(op_int_second.wires[0]) is type(int_wire)
        assert op_int_second.wires[0] == int_wire

        _cached_factor.cache_clear()
        op_int_first = to_operator(_wrap(int_wire))
        op_alt_second = to_operator(_wrap(alt_wire))
        assert type(op_int_first.wires[0]) is type(int_wire)
        assert op_int_first.wires[0] == int_wire
        assert type(op_alt_second.wires[0]) is type(expected_alt_wire)
        assert op_alt_second.wires[0] == alt_wire
    finally:
        _cached_factor.cache_clear()


@pytest.mark.parametrize(
    ("alt_wire", "int_wire"),
    [
        (True, 1),
        (False, 0),
        (np.int64(3), 3),
        (_IntWire.THREE, 3),
    ],
)
def test_to_operator_empty_word_preserves_identity_wire_types(alt_wire, int_wire):
    """Empty PauliWord conversions preserve identity wire label types in both call orders."""
    expected_alt_wire = Wires(alt_wire)[0]
    try:
        _cached_factor.cache_clear()
        op_alt = to_operator(PauliWord({}), identity_wires=[alt_wire])
        op_int = to_operator(PauliWord({}), identity_wires=[int_wire])
        assert type(op_alt.wires[0]) is type(expected_alt_wire)
        assert op_alt.wires[0] == alt_wire
        assert type(op_int.wires[0]) is type(int_wire)
        assert op_int.wires[0] == int_wire
    finally:
        _cached_factor.cache_clear()


@pytest.mark.parametrize("bad_wire", [3.0, np.float64(3.0), complex(3, 0)])
def test_to_operator_rejected_wires_do_not_poison_cache(bad_wire):
    """Rejected non-integer wires raise WireError without polluting subsequent int conversions."""
    expected_wire = 3
    try:
        _cached_factor.cache_clear()
        with pytest.raises(WireError):
            to_operator(PauliWord({bad_wire: "Z"}))

        op = to_operator(PauliWord({expected_wire: "Z"}))
        assert op.wires[0].__class__ is int
        assert op.wires[0] == expected_wire
    finally:
        _cached_factor.cache_clear()
