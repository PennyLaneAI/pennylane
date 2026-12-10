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
"""
Tests for the SignedOutMultiplier template.
"""

from collections import Counter
from functools import reduce

import numpy as np
import pytest
from jax import numpy as jnp

import pennylane2 as qp
from pennylane2 import SignedOutMultiplier, device, qnode
from pennylane2.core.operator import abstractify
from pennylane2.decomposition import list_decomps
from pennylane2.decomposition_rules.templates.subroutines.arithmetic.signed_out_multiplier import (
    _signed_out_multiplier_borrowed_resources,
    _signed_out_multiplier_zeroed_resources,
    _twos_complement_helper,
)
from pennylane2.measurements import sample, state
from pennylane2.ops import CNOT, ctrl
from pennylane2.templates import BasisEmbedding
from pennylane2.templates.subroutines.arithmetic.incrementer import Incrementer
from pennylane2.templates.subroutines.arithmetic.out_multiplier import OutMultiplier
from pennylane2.templates.subroutines.arithmetic.semi_adder import SemiAdder
from pennylane2.testing import assert_decomposable, assert_valid
from pennylane2.typing import Wire


def bin_to_int(bits):
    """Converts a binary array to an integer."""
    return int("".join(map(str, bits)), 2)


def int_to_bin(integer, pd=""):
    """Converts an integer to a binary array."""
    if integer < 0:
        bin_str = format(integer, f"#0{pd}b")[3:]
    else:
        bin_str = format(integer, f"#0{pd}b")[2:]
    return list(reduce(lambda acc, nxt: acc + [int(nxt)], bin_str, []))


def twos_complement_value(bits):
    """Calculates the value of a number encoded as a twos complement."""
    sum = 0
    for i, bit in enumerate(bits[1:][::-1]):
        sum += (2**i) * bit
    sum -= (2 ** (len(bits) - 1)) * bits[0]
    return sum


@pytest.mark.parametrize(
    (
        "x_wires",
        "y_wires",
        "output_wires",
        "work_wires",
        "output_wires_zeroed",
        "expected_num_work_wires",
    ),
    [
        ((0, 1, 2), (3, 4, 5), (10, 11, 12, 13, 14, 15), (6, 7, 8, 9), True, 4),
    ],
)
def test_abstract_init(  # pylint: disable=too-many-arguments
    x_wires, y_wires, output_wires, work_wires, output_wires_zeroed, expected_num_work_wires
):
    """Tests creating an abstract operator."""
    abstract_op = SignedOutMultiplier(
        Wire[len(x_wires)],
        Wire[len(y_wires)],
        Wire[len(output_wires)],
        Wire[len(work_wires)],
        output_wires_zeroed=output_wires_zeroed,
    )
    assert abstract_op.arguments["output_wires_zeroed"] is output_wires_zeroed
    assert len(abstract_op.work_wires) == expected_num_work_wires

    concrete_op = SignedOutMultiplier(
        x_wires, y_wires, output_wires, work_wires, output_wires_zeroed=output_wires_zeroed
    )
    assert abstractify(concrete_op) == abstract_op


def test_wires_property():
    """Test that wires includes all registers, including work wires."""
    op = SignedOutMultiplier([0], [1], [2, 3], [4, 5])
    assert op.wires == qp.wires.Wires([0, 1, 2, 3, 4, 5])


@pytest.mark.parametrize("first, second, expected_product", [(-2, -2, 4), (0, -1, 0), (-1, 0, 0)])
def test_zeroed_full_width_modular_product(first, second, expected_product):
    """Use every output bit and preserve inputs and the two clean sign wires."""

    @qp.qnode(qp.device("default.qubit", wires=9))
    def circuit():
        qp.BasisState(jnp.array([(first >> 1) & 1, first & 1]), wires=[0, 1])
        qp.BasisState(jnp.array([(second >> 1) & 1, second & 1]), wires=[2, 3])
        qp.SignedOutMultiplier([0, 1], [2, 3], [4, 5, 6], [7, 8], output_wires_zeroed=True)
        return qp.state()

    expected_index = ((first % 4) << 7) | ((second % 4) << 5) | (expected_product << 2)
    expected = jnp.zeros(512, dtype=jnp.complex128).at[expected_index].set(1)
    assert qp.math.allclose(circuit(), expected, atol=1e-10)


@pytest.mark.parametrize("zeroed", [True, False])
@pytest.mark.parametrize("n, m", [(1, 1), (1, 2), (2, 1)])
def test_single_qubit_inputs(n, m, zeroed):
    """Test that single-qubit input registers, i.e., inputs in {-1, 0}, are multiplied correctly."""
    k = 3
    x_wires = list(range(n))
    y_wires = list(range(n, n + m))
    output_wires = list(range(n + m, n + m + k))
    work_wires = list(range(n + m + k, n + m + k + (2 if zeroed else 2 * k + 1)))

    @qp.qnode(qp.device("default.qubit"), shots=1)
    def circuit(x, y, z):
        qp.BasisState(qp.math.int_to_binary(x % 2**n, n), wires=x_wires)
        qp.BasisState(qp.math.int_to_binary(y % 2**m, m), wires=y_wires)
        qp.BasisState(qp.math.int_to_binary(z, k), wires=output_wires)
        qp.SignedOutMultiplier(x_wires, y_wires, output_wires, work_wires, zeroed)
        return qp.sample(wires=x_wires + y_wires + output_wires)

    for x in range(-(2 ** (n - 1)), 2 ** (n - 1)):
        for y in range(-(2 ** (m - 1)), 2 ** (m - 1)):
            for z in [0] if zeroed else range(2**k):
                expected = (
                    list(qp.math.int_to_binary(x % 2**n, n))
                    + list(qp.math.int_to_binary(y % 2**m, m))
                    + list(qp.math.int_to_binary((z + x * y) % 2**k, k))
                )
                assert qp.math.allclose(circuit(x, y, z)[0], expected)


def test_zeroed_product_preserves_coherence_across_zero():
    """Keep the phase and clean workspace for a superposition of zero and negative products."""

    @qp.qnode(qp.device("default.qubit", wires=9))
    def circuit():
        qp.H(1)
        qp.BasisState(jnp.array([1, 1]), wires=[2, 3])
        qp.SignedOutMultiplier([0, 1], [2, 3], [4, 5, 6], [7, 8], output_wires_zeroed=True)
        return qp.state()

    expected = jnp.zeros(512, dtype=jnp.complex128)
    expected = expected.at[0b00_11_000_00].set(qp.math.sqrt(0.5))
    expected = expected.at[0b01_11_111_00].set(qp.math.sqrt(0.5))
    assert qp.math.allclose(circuit(), expected, atol=1e-10)


def test_signed_out_multiplier_resources():
    """Test resource functions declare expected abstract operator and gate counts."""
    x_wires = [0, 1]
    y_wires = [2, 3]
    output_wires = [4, 5, 6]
    work_wires = [7, 8, 9, 10]
    num_incrementer_work_wires = len(work_wires) - 2

    zeroed_resources = _signed_out_multiplier_zeroed_resources(
        x_wires, y_wires, output_wires, work_wires, output_wires_zeroed=True
    )
    mult_ops = [key for key in zeroed_resources if isinstance(key, OutMultiplier)]
    assert len(mult_ops) == 1
    mult_op = mult_ops[0]
    assert mult_op.arguments["mod"] == 2 ** len(output_wires)
    assert len(mult_op.work_wires) == num_incrementer_work_wires
    assert mult_op.arguments["output_wires_zeroed"] is True
    assert zeroed_resources[CNOT] == 6 + (len(x_wires) + len(y_wires)) * 2 + len(output_wires)

    expected_incrementers = Counter()
    for num_wires, count in (
        (len(x_wires), 2),
        (len(output_wires), 1),
        (len(y_wires), 2),
    ):
        inc_rep = ctrl(Incrementer(Wire[num_wires], Wire[num_incrementer_work_wires]), Wire[1])
        expected_incrementers[inc_rep] += count

    for inc_rep, count in expected_incrementers.items():
        assert zeroed_resources[inc_rep] == count

    not_zeroed_resources = _signed_out_multiplier_borrowed_resources(
        x_wires, y_wires, output_wires, work_wires
    )
    nested_ops = [key for key in not_zeroed_resources if isinstance(key, SignedOutMultiplier)]
    assert len(nested_ops) == 1
    assert nested_ops[0].arguments["output_wires_zeroed"] is True

    semi_adder_rep = SemiAdder(
        Wire[len(output_wires)],
        Wire[len(output_wires)],
        Wire[len(output_wires) - 1],
    )
    assert not_zeroed_resources[semi_adder_rep] == 1


@pytest.mark.parametrize(
    "x_wires, y_wires, work_wires, output_wires, zeroed",
    [
        ((0, 1, 2), (3, 4, 5), (6, 7, 8, 9), (10, 11, 12, 13, 14, 15), True),
        ((0, 1), (2, 3), (4, 5, 6, 7, 8), (9, 10), False),
        ((0,), (1,), (2, 3), (4, 5), True),
        ((0,), (1,), (2, 3, 4, 5, 6), (7, 8), False),
    ],
)
@pytest.mark.usefixtures("enable_and_disable_capture")
def test_assert_valid(x_wires, y_wires, work_wires, output_wires, zeroed):
    op = SignedOutMultiplier(x_wires, y_wires, output_wires, work_wires, zeroed)
    assert_valid(op)


@pytest.mark.parametrize(
    ("x_wires", "y_wires", "output_wires", "work_wires", "msg_match"),
    [
        (
            [0, 1, 2],
            [3, 4, 5],
            [6, 7, 8],
            [1, 10],
            "x_wires and work_wires must not overlap",
        ),
        (
            [0, 1, 2],
            [3, 4, 5],
            [6, 7, 8],
            [3, 10],
            "y_wires and work_wires must not overlap",
        ),
        (
            [0, 1, 2],
            [2, 4, 5],
            [6, 7, 8],
            [9, 10],
            "x_wires and y_wires must not overlap",
        ),
        (
            [0, 1, 2],
            [3, 7, 5],
            [6, 7, 8],
            [9, 10],
            "y_wires and output_wires must not overlap",
        ),
        (
            [0, 1, 7],
            [3, 4, 5],
            [6, 7, 8],
            [9, 10],
            "x_wires and output_wires must not overlap",
        ),
    ],
)
def test_wires_error(x_wires, y_wires, output_wires, work_wires, msg_match):
    """Test an error is raised when some work_wires don't meet the requirements"""
    with pytest.raises(ValueError, match=msg_match):
        SignedOutMultiplier(x_wires, y_wires, output_wires, work_wires)


@pytest.mark.parametrize(
    "x_wires, y_wires, work_wires, output_wires, zeroed",
    [
        ((0, 1, 2), (3, 4, 5), (6, 7, 8, 9), (10, 11, 12, 13, 14, 15), True),
        ((0, 1), (2, 3), (4, 5, 6, 7, 8), (9, 10), False),
        ((0,), (1,), (2, 3), (4, 5), True),
        ((0,), (1,), (2, 3, 4, 5, 6), (7, 8), False),
    ],
)
@pytest.mark.usefixtures("enable_and_disable_capture")
def test_decomposition(x_wires, y_wires, work_wires, output_wires, zeroed):
    op = SignedOutMultiplier(x_wires, y_wires, output_wires, work_wires, zeroed)

    assert_decomposable(op)


@pytest.mark.capture
@pytest.mark.parametrize(
    "rule_name, registers, expected_primitives",
    [
        (
            "zeroed",
            ([0, 1, 2], [3, 4, 5], [10, 11, 12, 13, 14, 15], [6, 7, 8, 9]),
            {"for_loop": 5, "OutMultiplier": 1},
        ),
        (
            "borrowed",
            ([0, 1], [2, 3], [9, 10], [4, 5, 6, 7, 8]),
            {"concatenate": 2, "SignedOutMultiplier": 1},
        ),
    ],
)
def test_decomposition_with_abstract_wires(rule_name, registers, expected_primitives):
    """Test the decomposition rules with every register passed as an abstract wire argument."""
    rule = list_decomps(SignedOutMultiplier)[rule_name]

    def decomposition(x_wires, y_wires, output_wires, work_wires):
        rule(
            x_wires=x_wires,
            y_wires=y_wires,
            output_wires=output_wires,
            work_wires=work_wires,
        )

    plxpr = qp.capture.make_plxpr(decomposition, autograph=False)(
        *(jnp.array(register) for register in registers)
    )
    primitive_names = [eqn.primitive.name for eqn in plxpr.jaxpr.eqns]
    for eqn in plxpr.jaxpr.eqns:
        if eqn.primitive.name == "operator":
            primitive_names.append(eqn.params["op_cls"].__name__)

    for primitive, expected_count in expected_primitives.items():
        assert primitive_names.count(primitive) == expected_count


@pytest.mark.parametrize(
    "x_wires, y_wires, work_wires, output_wires, init_state, zeroed",
    [
        (
            (0, 1),
            (2, 3),
            (4, 5, 6, 7, 8),
            (9, 10),
            [1, 1]  # operand one: -1
            + [0, 1]  # operand two: 1
            + [0, 0, 0, 0, 0]  # work wires are zeroed
            + [0, 1],  # output register starts in non-zero state!
            False,
        ),
        (
            (0, 1),
            (2, 3),
            (4, 5, 6, 7, 8),
            (9, 10),
            [0, 1]  # operand one: 1
            + [0, 1]  # operand two: 1
            + [0, 0, 0, 0, 0]  # work wires are zeroed
            + [1, 1],  # output register starts in negative non-zero state!
            False,
        ),
        (
            (0, 1, 2),
            (3, 4),
            (6, 7, 8, 9),
            (10, 11, 12, 13, 14, 15),
            [1, 0, 1]  # operand one: -3
            + [1, 1]  # operand two: -1
            + [0, 0, 0, 0]  # work wires are zeroed
            + [0, 0, 0, 0, 0, 0],  # output register starts in |0>
            True,
        ),
        (
            (0, 1, 2),
            (3, 4, 5),
            (6, 7, 8, 9),
            (10, 11, 12, 13, 14, 15),
            [1, 0, 1]  # operand one: -3
            + [0, 1, 1]  # operand two: 3
            + [0, 0, 0, 0]  # work wires are zeroed
            + [0, 0, 0, 0, 0, 0],  # output register starts in |0>
            True,
        ),
        (
            (0, 1, 2),
            (3, 4, 5),
            (6, 7, 8, 9),
            (10, 11, 12, 13, 14, 15),
            [1, 1, 1]  # operand one: -1
            + [1, 0, 1]  # operand two: -3
            + [0, 0, 0, 0]  # work wires are zeroed
            + [0, 0, 0, 0, 0, 0],  # output register starts in |0>
            True,
        ),
        (
            (0, 1, 2),
            (3, 4, 5),
            (6, 7, 8, 9),
            (10, 11, 12, 13, 14, 15),
            [1, 0, 0]  # operand one: -4
            + [0, 1, 1]  # operand two: 3
            + [0, 0, 0, 0]  # work wires are zeroed
            + [0, 0, 0, 0, 0, 0],  # output register starts in |0>
            True,
        ),
    ],
)
def test_signed_out_multiplier_correct(  # pylint: disable=too-many-arguments
    x_wires, y_wires, work_wires, output_wires, init_state, zeroed
):
    """Tests with a few examples that the Template yields correct results."""

    dev = device("default.qubit", wires=x_wires + y_wires + work_wires + output_wires)

    @qnode(dev)
    def signed_multiply(x_wires, y_wires, work_wires, output_wires, init_state, zeroed):
        BasisEmbedding(
            init_state,
            x_wires + y_wires + work_wires + output_wires,
        )
        SignedOutMultiplier(x_wires, y_wires, output_wires, work_wires, output_wires_zeroed=zeroed)
        return state()

    # get the initial state of our inputs
    x_state = [init_state[x] for x in x_wires]
    y_state = [init_state[y] for y in y_wires]

    # get the integer value of the x input
    if init_state[0] == 1:
        # get the value encoded using twos complement if it is negative
        x = twos_complement_value(x_state)
    else:
        # otherwise just convert from binary to int
        x = bin_to_int(x_state)

    # get the integer value of the y input
    if init_state[3] == 1:
        # get the value encoded using twos complement if it is negative
        y = twos_complement_value(y_state)
    else:
        # otherwise just convert from binary to int
        y = bin_to_int(y_state)

    # get initial output register value
    if zeroed:
        z = twos_complement_value(init_state[-6:])
    else:
        z = twos_complement_value(init_state[-2:])

    # calculate the expected result
    expected = x * y + z

    # execute the quantum signed out multiplier circuit
    result = signed_multiply(x_wires, y_wires, work_wires, output_wires, init_state, zeroed)

    # convert to bitstring
    # isclose will not match entries with wrong phase
    bin_result = int_to_bin(
        np.where(np.isclose(result, 1.0))[0][0] % (2 ** len(output_wires)), pd=len(output_wires)
    )

    # get the value encoded as a twos complement if the result is negative
    if bin_result[0] == 1:
        result = twos_complement_value(bin_result)
    else:
        result = bin_to_int(bin_result)

    assert result == expected


@pytest.mark.parametrize(
    "aux, wires, init_state, work_wires, expected",
    [
        (3, [0, 1, 2], [1, 1, 1], [4, 5], [0, 0, 1]),  # -1
        (3, [0, 1, 2], [1, 1, 0], [4, 5], [0, 1, 0]),  # -2
        (3, [0, 1, 2], [1, 0, 1], [4, 5], [0, 1, 1]),  # -3
        (3, [0, 1, 2], [1, 0, 0], [4, 5], [1, 0, 0]),  # -4
    ],
)
def test_twos_complement_helper(aux, wires, init_state, work_wires, expected):
    """Tests that the twos complement helper works correctly."""

    dev = device("default.qubit")

    @qnode(dev, shots=1)
    def twos_complement(aux, wires, init_state, work_wires):
        # load value
        BasisEmbedding(init_state, wires)

        # sign extend
        CNOT([wires[0], aux])

        # calculate twos complement
        _twos_complement_helper(wires, aux, work_wires)

        # measure
        return sample(wires=wires)

    expected_calc = -twos_complement_value(init_state)
    assert expected_calc == bin_to_int(expected)

    result = twos_complement(aux, wires, init_state, work_wires)[0]
    assert np.all(result == expected)


@pytest.mark.jax
@pytest.mark.capture
def test_twos_complement_helper_unrolls_abstract_qubits():
    """AbstractQubit wires cannot use ``for_loop`` indexing, so invert with plain CNOTs.

    Dynamically allocated wires under capture are ``AbstractQubit`` tracers. Stacking them
    into an array for ``for_loop`` indexing is unsupported, so ``_twos_complement_helper``
    unrolls the bit flips instead.
    """
    import jax

    from pennylane2.allocation import allocate
    from pennylane2.capture.primitives import for_loop_prim

    def circuit():
        with allocate(5, state="zero", restored=True) as wires:
            _twos_complement_helper(wires[:2], wires[2], wires[3:])

    jaxpr = jax.make_jaxpr(circuit)()
    assert sum(eqn.primitive == for_loop_prim for eqn in jaxpr.eqns) == 0
    op_classes = [eqn.params["op_cls"] for eqn in jaxpr.eqns if eqn.primitive.name == "operator"]
    assert op_classes == [CNOT, CNOT, Incrementer]
