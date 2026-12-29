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

"""Tests for the decomposition rule qp.decomposition_rules.phase_gradient.make_selectpaulirot_to_phase_gradient_decomp"""

import warnings

import numpy as np
import phase_gradient_helpers
import pytest
from helpers.decomposition_helpers import first_applicable_decomposition

import pennylane2 as qp
from pennylane2.decomposition_rules.phase_gradient import (
    make_selectpaulirot_to_phase_gradient_decomp,
)
from pennylane2.testing import assert_valid_decomp_rule
from pennylane2.wires import WireError


def test_wires_error_decomp_fun():
    """Test WireError is raised correctly when calling the decomposition function on a large
    SelectPauliRot that needs more work wires for its QROMLoad than are available."""
    registers = {
        "angle_wires": 3,
        "phase_grad_wires": 3,
        "work_wires": 2,
        "control_wires": 4,
        "target_wires": 1,
    }
    registers = qp.registers(registers)
    control_wires = registers.pop("control_wires")
    target_wire = registers.pop("target_wires")[0]
    rule = make_selectpaulirot_to_phase_gradient_decomp(**registers)
    angles = np.random.random(2**4)
    with pytest.raises(WireError, match=r"work_wires need to be at least of size len\(control"):
        rule(angles, control_wires, target_wire, "X")


def test_decomp_registration():
    """The phase-gradient rule can be registered alongside the built-in rule."""

    prec = 3
    num_controls = 2

    first_aux = num_controls + 1

    angle_wires = list(range(first_aux, first_aux + prec))
    phase_grad_wires = list(range(first_aux + prec, first_aux + 2 * prec))
    num_work_wires = max(prec, num_controls + 1) - 1
    work_wires = list(range(first_aux + 2 * prec, first_aux + 2 * prec + num_work_wires))

    custom_decomp = make_selectpaulirot_to_phase_gradient_decomp(
        angle_wires, phase_grad_wires, work_wires
    )
    assert custom_decomp.name == "phase_gradient"

    with qp.decomposition.local_decomps():
        standard = qp.list_decomps(qp.SelectPauliRot)["gray_code"]
        qp.add_decomps(qp.SelectPauliRot, custom_decomp)
        rules = qp.list_decomps(qp.SelectPauliRot)
        assert rules["gray_code"] is standard
        assert rules["phase_gradient"] is custom_decomp


@pytest.mark.usefixtures("enable_and_disable_capture")
@pytest.mark.parametrize("rot_axis", ["X", "Y", "Z"])
@pytest.mark.parametrize("prec", [2, 3, 5])
@pytest.mark.parametrize("num_controls", [1, 2])
def test_valid_decomp(prec, num_controls, rot_axis):
    """Test that the decomposition rule from make_selectpaulirot_to_phase_gradient_decomp works as expected
    as a fixed decomposition and yields the correct resources"""

    angles = (
        np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]])
        @ np.array([1 / 2, 1 / 4, 1 / 8])
        * 4
        * np.pi
    )[: 2**num_controls]

    # If precision is very low, the number of control wires of the multiplexer dictate the
    # required number of work wires.
    num_work_wires = max(prec, num_controls + 1) - 1

    wire_idx = 0
    angle_wires = qp.wires.Wires([wire_idx + i for i in range(prec)])
    wire_idx += len(angle_wires)
    phase_grad_wires = qp.wires.Wires([wire_idx + i for i in range(prec)])
    wire_idx += len(phase_grad_wires)
    work_wires = qp.wires.Wires([wire_idx + i for i in range(num_work_wires)])
    wire_idx += len(work_wires)

    custom_decomp = make_selectpaulirot_to_phase_gradient_decomp(
        angle_wires, phase_grad_wires, work_wires
    )

    control_wires = qp.wires.Wires([wire_idx + i for i in range(num_controls)])
    wire_idx += len(control_wires)
    op = qp.SelectPauliRot(
        angles, control_wires=control_wires, target_wire=wire_idx, rot_axis=rot_axis
    )
    assert_valid_decomp_rule(op, custom_decomp)


def test_select_swap_data_loading(seed):
    """Test that the rule is correct if enough work wires are provided for ``QROMLoad`` to use its
    Select-SWAP decomposition."""
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, size=(32, 1))
    rule = make_selectpaulirot_to_phase_gradient_decomp([0], [1], [2, 3, 4, 5, 6])
    op = qp.SelectPauliRot(
        phase_gradient_helpers.bits_to_angles(bits, 4 * np.pi),
        control_wires=[7, 8, 9, 10, 11],
        target_wire=12,
    )
    assert_valid_decomp_rule(op, rule)

    tape = qp.testing.decomp_rule_to_tape(op, rule)
    ops = phase_gradient_helpers.leaf_ops(tape.operations)
    load = next(o for o in ops if isinstance(o, qp.QROMLoad))
    # Select-SWAP loads several angles in parallel with a QROM over fewer control wires
    decomp = first_applicable_decomposition(load, "select_swap")
    nested_qrom = next(o for o in decomp if isinstance(o, qp.QROM))
    assert len(nested_qrom.control_wires) < len(load.control_wires)
    phase_gradient_helpers.assert_decomp_realizes_op(op, tape, [1], seed)


@pytest.mark.parametrize("prec", [2, 3, 5])
@pytest.mark.parametrize("num_controls", [1, 2])
def test_as_fixed_decomps(prec, num_controls):
    """Test that the decomposition rule from make_selectpaulirot_to_phase_gradient_decomp works as expected
    as a fixed decomposition and yields the correct resources"""
    angles = (
        np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]])
        @ np.array([1 / 2, 1 / 4, 1 / 8])
        * 4
        * np.pi
    )[: 2**num_controls]

    # If precision is very low, the number of control wires of the multiplexer dictate the
    # required number of work wires.
    num_work_wires = max(prec, num_controls + 1) - 1

    angle_wires = qp.wires.Wires([100 + i for i in range(prec)])
    phase_grad_wires = qp.wires.Wires([100 + len(angle_wires) + i for i in range(prec)])
    work_wires = qp.wires.Wires(
        [100 + len(angle_wires) + len(phase_grad_wires) + i for i in range(num_work_wires)]
    )

    custom_decomp = make_selectpaulirot_to_phase_gradient_decomp(
        angle_wires, phase_grad_wires, work_wires
    )

    @qp.transforms._tape_decompose(  # pylint: disable=protected-access
        gate_set={
            "QROMLoad",
            "Adjoint(QROMLoad)",
            "SemiAdder",
            "CNOT",
            "X",
            "Adjoint(X)",
            "GlobalPhase",
        },
        fixed_decomps={qp.SelectPauliRot: custom_decomp},
    )
    @qp.qnode(qp.device("null.qubit"))
    def circuit(angles):
        qp.SelectPauliRot(angles, control_wires=range(num_controls), target_wire=num_controls)
        return qp.state()

    tape = qp.workflow.construct_tape(circuit)(angles)
    specs = qp.resource.resources_from_tape(tape).quantum_operations
    expected_specs = {
        "QROMLoad": 1,
        "Adjoint(QROMLoad)": 1,
        "CNOT": 2 * prec,
        "PauliX": 2 * prec,
        "SemiAdder": 1,
    }
    assert expected_specs == specs


@pytest.mark.parametrize("rot_axis", ["X", "Y", "Z"])
def test_integration_multi_wire(rot_axis, seed):
    """Numerically verify the decomposition reproduces SelectPauliRot's
    action on the system wires.

    Mirrors ``test_integration_multi_wire`` in test_rz_phase_gradient.py.
    """
    prec = 3
    num_controls = 2
    angles = np.array([0.5, 1.5, 2.0, 2.5]) * np.pi  # 2**num_controls entries

    ctrl_wires = list(range(num_controls))
    target_wire = num_controls
    sys_wires = ctrl_wires + [target_wire]

    angle_wires = qp.wires.Wires([100 + i for i in range(prec)])
    phase_grad_wires = qp.wires.Wires([100 + len(angle_wires) + i for i in range(prec)])
    num_work = max(prec, num_controls + 1) - 1
    work_wires = qp.wires.Wires(
        [100 + len(angle_wires) + len(phase_grad_wires) + i for i in range(num_work)]
    )

    all_wires = angle_wires + phase_grad_wires + work_wires + qp.wires.Wires(sys_wires)

    custom_decomp = make_selectpaulirot_to_phase_gradient_decomp(
        angle_wires, phase_grad_wires, work_wires
    )

    gs = {
        "QROMLoad",
        "Adjoint(QROMLoad)",
        "SemiAdder",
        "CNOT",
        "PauliX",
        "GlobalPhase",
        "PhaseGradientStatePrep",
        "Adjoint(PhaseGradientStatePrep)",
        "StatePrep",
    }

    # Depending on the rot_axis, additional operators
    # are expected in the decomposition
    if rot_axis == "Y":
        gs |= {
            "S",
            "Adjoint(S)",
        }
    if rot_axis in ("X", "Y"):
        gs |= {"Hadamard"}

    # pylint: disable-next=protected-access
    @qp.transforms._tape_decompose(
        gate_set=gs,
        fixed_decomps={qp.SelectPauliRot: custom_decomp},
    )
    @qp.qnode(qp.device("default.qubit", wires=all_wires))
    def circuit(in_state):
        # input state
        qp.StatePrep(in_state, wires=sys_wires)
        # phase gradient state
        qp.PhaseGradientStatePrep(wires=phase_grad_wires)
        qp.SelectPauliRot(
            angles, control_wires=ctrl_wires, target_wire=target_wire, rot_axis=rot_axis
        )
        # uncompute phase gradient state
        qp.adjoint(qp.PhaseGradientStatePrep(wires=phase_grad_wires))
        return qp.state()

    # random input state
    rng = np.random.default_rng(seed)
    in_state = rng.random(2 ** len(sys_wires)) + 1j * rng.random(2 ** len(sys_wires))
    in_state /= np.linalg.norm(in_state)

    # returned output state

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        out_state = circuit(in_state)

    # Assert no warnings are raised from the decomposition
    assert len(record) == 0

    # expected: SelectPauliRot is applied on the system wires
    out_state_expected = (
        qp.matrix(
            qp.SelectPauliRot(
                angles, control_wires=ctrl_wires, target_wire=target_wire, rot_axis=rot_axis
            ),
            wire_order=sys_wires,
        )
        @ in_state
    )
    n_aux = len(angle_wires) + len(phase_grad_wires) + len(work_wires)
    # and aux registers back in |0...0>
    zeros = np.eye(2**n_aux, 1)[:, 0]  # |0...0> on all aux wires
    expected = np.kron(zeros, out_state_expected)

    assert np.allclose(out_state, expected), f"decomposition wrong for rot_axis={rot_axis}"


@pytest.mark.usefixtures("enable_and_disable_capture")
def test_capture_compatibility():
    """Ensures capture compatibility."""

    prec = 3
    num_controls = 2
    control_wires = list(range(num_controls))
    target_wire = num_controls
    first_aux = num_controls + 1

    angle_wires = list(range(first_aux, first_aux + prec))
    phase_grad_wires = list(range(first_aux + prec, first_aux + 2 * prec))
    num_work_wires = max(prec, num_controls + 1) - 1
    work_wires = list(range(first_aux + 2 * prec, first_aux + 2 * prec + num_work_wires))

    angles = np.array(
        [
            (1 / 2 + 1 / 4 + 1 / 8) * 4 * np.pi,
            (1 / 2 + 1 / 4 + 0 / 8) * 4 * np.pi,
            (1 / 2 + 0 / 4 + 1 / 8) * 4 * np.pi,
            (0 / 2 + 1 / 4 + 1 / 8) * 4 * np.pi,
        ]
    )

    custom_decomp = make_selectpaulirot_to_phase_gradient_decomp(
        angle_wires, phase_grad_wires, work_wires
    )

    op = qp.SelectPauliRot(angles, control_wires=control_wires, target_wire=target_wire)
    assert_valid_decomp_rule(op, custom_decomp)


@pytest.mark.parametrize(
    "rot_axis, expected_op",
    [
        ("X", qp.RX),
        ("Y", qp.RY),
        ("Z", qp.RZ),
    ],
)
@pytest.mark.usefixtures("enable_and_disable_capture")
def test_rot_axis_zero_controls(rot_axis, expected_op):
    """Test the 0-control-wire edge case for all rotation axes."""
    angle_wires = qp.wires.Wires([12])
    phase_grad_wires = qp.wires.Wires([13])
    work_wires = qp.wires.Wires([14])

    custom_decomp = make_selectpaulirot_to_phase_gradient_decomp(
        angle_wires, phase_grad_wires, work_wires
    )

    angles = np.array([1.23])
    op = qp.SelectPauliRot(angles, control_wires=[], target_wire=0, rot_axis=rot_axis)

    assert_valid_decomp_rule(op, custom_decomp)

    with qp.queuing.AnnotatedQueue() as q:
        custom_decomp(angles, [], 0, rot_axis=rot_axis)

    assert len(q.queue) == 1
    assert isinstance(q.queue[0], expected_op)


@pytest.mark.parametrize(
    "precision_stats, exact",
    [(None, True), ({2: 0, 4: 3}, True), ({0: 1, 4: 1}, False), ({2: 1}, False)],
)
def test_precision_stats_exact_resources(precision_stats, exact):
    """Test that the resources of the rule are only marked as exact if no conditional is used."""
    rule = make_selectpaulirot_to_phase_gradient_decomp(
        [0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10], precision_stats=precision_stats
    )
    assert rule.exact_resources is exact


@pytest.mark.usefixtures("enable_and_disable_capture")
@pytest.mark.parametrize(
    "bits, precision_stats, width, rot_axis",
    [
        ([[1, 0, 1, 0], [0, 1, 0, 0]], {1: 1, 3: 5}, 3, "Z"),
        # The required precision is the maximum over all angles
        ([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0], [1, 1, 0, 0]], {1: 1, 2: 1, 4: 1}, 2, "X"),
        ([[1, 0, 0, 1], [0, 0, 0, 0]], {2: 1, 3: 1}, 4, "Y"),
        ([[0, 0, 0, 0], [0, 0, 0, 0]], {0: 1, 4: 1}, 0, "Z"),
    ],
)
def test_precision_stats_decomp(bits, precision_stats, width, rot_axis, seed):
    """Test that the rule with ``precision_stats`` truncates the QROMLoad, the phase-gradient flips
    and the SemiAdder to the smallest precision that suffices for all angles, accounts for all
    gates in its resources, and realizes SelectPauliRot. The precision dispatch itself is tested in
    test_rz_phase_gradient.py."""
    angle_wires, phase_grad_wires = qp.wires.Wires([0, 1, 2, 3]), qp.wires.Wires([4, 5, 6, 7])
    rule = make_selectpaulirot_to_phase_gradient_decomp(
        angle_wires, phase_grad_wires, [8, 9, 10], precision_stats=precision_stats
    )
    num_controls = int(np.log2(len(bits)))
    op = qp.SelectPauliRot(
        phase_gradient_helpers.bits_to_angles(bits, 4 * np.pi),
        control_wires=list(range(11, 11 + num_controls)),
        target_wire=11 + num_controls,
        rot_axis=rot_axis,
    )
    assert_valid_decomp_rule(op, rule)

    tape = qp.testing.decomp_rule_to_tape(op, rule)
    ops = list(phase_gradient_helpers.leaf_ops(tape.operations))
    adders = [o for o in ops if isinstance(o, qp.SemiAdder)]
    assert [(a.x_wires, a.y_wires) for a in adders] == (
        [(angle_wires[:width], phase_grad_wires[:width])] if width else []
    )
    # Both the QROMLoad and its adjoint
    loads = [o for o in (getattr(o, "base", o) for o in ops) if isinstance(o, qp.QROMLoad)]
    assert len(loads) == (2 if width else 0)
    for load in loads:
        assert load.target_wires == angle_wires[:width]
        assert np.array_equal(load.bitstrings, np.array(bits)[:, :width])
    phase_gradient_helpers.assert_decomp_realizes_op(op, tape, phase_grad_wires, seed)
