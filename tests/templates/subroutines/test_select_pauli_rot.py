# Copyright 2018-2025 Xanadu Quantum Technologies Inc.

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
Unit tests for the SelectPauliRot template.
"""

import re
from functools import partial

import numpy as np
import pytest

import pennylane2 as qp
from pennylane2 import numpy as np
from pennylane2.decomposition_rules.templates.subroutines.select_pauli_rot import (
    _SelectPauliRotYBasis,
    _UniformRZ,
    select_pauli_rot_standard,
)
from pennylane2.testing import assert_decomposable
from pennylane2.typing import AbstractWires, Float


def get_tape(angles, wires):
    """Auxiliary function to generate a tape with the operator given some angles"""

    return qp.tape.QuantumScript(
        [
            qp.SelectPauliRot(
                angles,
                control_wires=wires["control"],
                target_wire=wires["target"],
                rot_axis="Y",
            )
        ],
        [qp.state()],
    )


@pytest.mark.unit
@pytest.mark.parametrize("alias_name", ["MultiplexedRotation", "UniformlyControlledRotation"])
def test_aliases(alias_name):
    """Test that SelectPauliRot aliases are public and instantiate SelectPauliRot."""
    alias = getattr(qp, alias_name)

    assert alias is qp.SelectPauliRot
    assert getattr(qp.templates, alias_name) is qp.SelectPauliRot
    assert alias_name in qp.__all__

    angles = np.array([1.0, 2.0, 3.0, 4.0])
    op = alias(angles, control_wires=[0, 1], target_wire=2, rot_axis="Y")
    expected = qp.SelectPauliRot(angles, control_wires=[0, 1], target_wire=2, rot_axis="Y")

    qp.assert_equal(op, expected)


class TestSelectPauliRot:

    @pytest.mark.usefixtures("enable_and_disable_capture")
    def test_standard_validity(self):
        """Check the operation using the assert_valid function."""

        wires = qp.registers({"control_wires": 3, "target_wire": 1})

        op = qp.SelectPauliRot(
            angles=qp.math.random.RandomState(8).random(8),
            control_wires=wires["control_wires"],
            target_wire=wires["target_wire"],
            rot_axis="X",
        )

        qp.testing.assert_valid(op)

    @pytest.mark.parametrize(
        ("angles", "control_wires", "target_wire", "rot_axis", "expected_error"),
        [
            (Float[4], [0, 1], 2, "X", None),  # should pass
            (
                Float[5],
                [0, 1],
                2,
                "X",
                "Number of angles must be 2^(len(control_wires))",
            ),  # wrong number of angles
            (
                np.array([1.0, 2.0, 3.0, 4.0]),
                [0, 1],
                AbstractWires(2),
                "Y",
                "Only one target wire can be specified",
            ),  # wrong number of target wires
            (np.array([1.0, 2.0, 3.0, 4.0]), AbstractWires(2), 2, "Z", None),  # should pass
            (
                Float[4],
                [0, 1],
                AbstractWires(2),
                "Q",
                "'rot_axis' can only take the values 'X', 'Y' and 'Z'.",
            ),  # invalid rot_axis
        ],
    )
    def test_abstract_init(self, angles, control_wires, target_wire, rot_axis, expected_error):
        """Tests creating abstract operators."""

        if expected_error is not None:
            with pytest.raises(ValueError, match=re.escape(expected_error)):
                qp.SelectPauliRot(angles, control_wires, target_wire, rot_axis)
        else:
            qp.SelectPauliRot(angles, control_wires, target_wire, rot_axis)

    @pytest.mark.parametrize(
        ("angles", "rot_axis", "target_wire", "msg_match"),
        [
            (
                np.array([1.0, 2.0, 3.0, 4.0]),
                "K",
                2,
                "'rot_axis' can only take the values 'X', 'Y' and 'Z'.",
            ),
            (
                np.array([1.0]),
                "Z",
                2,
                "Number of angles must",
            ),
            (
                np.array([1.0, 2.0, 3.0, 4.0]),
                "Z",
                [2, 3],
                "Only one target wire can",
            ),
        ],
    )
    def test_SelectPauliRot_error(self, angles, rot_axis, target_wire, msg_match):
        """Test that proper errors are raised for SelectPauliRot"""

        wires = qp.registers({"control_wires": 2})

        with pytest.raises(ValueError, match=msg_match):
            qp.SelectPauliRot(
                angles=angles,
                control_wires=wires["control_wires"],
                target_wire=target_wire,
                rot_axis=rot_axis,
            )

    @pytest.mark.parametrize(
        ("angles", "rot_axis"),
        [
            (np.array([1, 2, 3, 4, 5, 6, 7, 8]), "Z"),
            (np.array([12, 2, 3, 4, 5.4, 6, 7, 8]), "X"),
            (np.array([1, 2, -3, 4, 5, 26, 7, 8]), "Y"),
        ],
    )
    def test_correctness(self, angles, rot_axis):
        """Tests the correctness of the SelectPauliRot template.
        This is done by comparing the results with the naive Select(Rotation) decomposition
        """

        dev = qp.device("default.qubit", wires=4)

        gate = {"Z": qp.RZ, "Y": qp.RY, "X": qp.RX}

        # Check that applying the SelectPauliRot and adjoint(Select) to a state,
        # does not modify the state
        qs = qp.tape.QuantumScript(
            [
                qp.Hadamard(0),
                qp.Hadamard(1),
                qp.SelectPauliRot(
                    angles, control_wires=[0, 1, 2], target_wire=3, rot_axis=rot_axis
                ),
                qp.Select([gate[rot_axis](-angle, 3) for angle in angles], control=[0, 1, 2]),
                qp.Hadamard(0),
                qp.Hadamard(1),
            ],
            [qp.state()],
        )

        program, _ = dev.preprocess()
        tape = program([qs])
        output = dev.execute(tape[0])[0]

        assert np.isclose(1.0, output[0])

    @pytest.mark.parametrize("n", [1, 2, 3, 4])
    @pytest.mark.parametrize("axis", "XYZ")
    @pytest.mark.parametrize("batch_dim", [None, 1, 3])
    def test_decomposition(self, n, axis, batch_dim, seed):
        """Test that the correct gates are added in the decomposition"""

        np.random.seed(seed)
        shape = (2**n,) if batch_dim is None else (batch_dim, 2**n)
        x = np.random.random(shape)
        decomposition = qp.SelectPauliRot.compute_decomposition(
            x, control_wires=range(n), target_wire=n, rot_axis=axis
        )
        decomposition_2 = qp.SelectPauliRot(
            x, control_wires=range(n), target_wire=n, rot_axis=axis
        ).decomposition()

        if axis in "XY":
            decomp_1 = decomposition[0].decomposition()
            decomp_2 = decomposition_2[0].decomposition()
            decomposition, decomposition_2 = [], []
            for op1, op2 in zip(decomp_1, decomp_2):
                decomposition.extend(
                    op1.decomposition()
                    if type(op1) in (_UniformRZ, _SelectPauliRotYBasis)
                    else [op1]
                )
                decomposition_2.extend(
                    op2.decomposition()
                    if type(op2) in (_UniformRZ, _SelectPauliRotYBasis)
                    else [op2]
                )

        for dec in [decomposition, decomposition_2]:
            if axis == "Y":
                assert dec[0].name == "Adjoint(S)"
                assert dec[-1].name == "S"
                dec = dec[1:-1]
            if axis in "XY":
                assert dec[0].name == "Hadamard"
                assert dec[-1].name == "Hadamard"
                dec = dec[1:-1]
            # Remaining decomposition is the same for all axis types
            assert len(dec) == 2 * 2**n
            for gate in dec[::2]:
                assert gate.name == "RZ"
                assert gate.batch_size == batch_dim
            for gate in dec[1::2]:
                assert gate.name == "CNOT"

    @pytest.mark.usefixtures("enable_and_disable_capture")
    @pytest.mark.parametrize("n", [0, 1, 2, 3, 4])
    @pytest.mark.parametrize("axis", "XYZ")
    def test_decomposition_new(self, n, axis):
        """Tests that the decomposition of SelectPauliRot is correct with the new system."""

        angles = np.random.random((2**n,))
        op = qp.SelectPauliRot(angles, control_wires=range(n), target_wire=n, rot_axis=axis)
        assert_decomposable(op)

    @pytest.mark.jax
    @pytest.mark.usefixtures("enable_and_disable_capture")
    @pytest.mark.parametrize("dtype", ["float32", "float64", "int32", "int64"])
    @pytest.mark.parametrize("axis", "XYZ")
    def test_decomposition_resources_match_angle_dtype(self, dtype, axis):
        """Test that subcircuits retain the parent operator's canonical angle signature."""
        angles = qp.math.asarray([1, 2], like="jax", dtype=dtype)
        op = qp.SelectPauliRot(angles, control_wires=[0], target_wire=[1], rot_axis=axis)
        assert_decomposable(op)

    @pytest.mark.capture
    @pytest.mark.parametrize("axis", "XY")
    def test_captured_decomposition_reuses_dynamic_angles_and_wires(self, axis):
        """Test that reevaluation preserves current angles and the ordered control register."""
        import jax.numpy as jnp

        angles = jnp.array([0.1, 0.2, 0.3, 0.4])
        controls, target = jnp.array([0, 2]), jnp.array([1])
        rule = partial(select_pauli_rot_standard, rot_axis=axis)
        program = qp.capture.make_plxpr(rule)(angles, controls, target)

        for scale, control_wires, target_wire in [(1.0, [3, 1], [2]), (2.0, [4, 0], [1])]:
            runtime_angles = angles * scale
            tape = qp.testing.plxpr_to_tape(
                program.jaxpr,
                program.consts,
                runtime_angles,
                jnp.array(control_wires),
                jnp.array(target_wire),
            )
            assert len(tape.operations) == 1
            assert isinstance(tape.operations[0], qp.ops.ChangeOpBasis2)
            basis_change = tape.operations[0]
            assert basis_change.target_op.name == "UniformRZ"
            assert_decomposable(basis_change.target_op)
            if axis == "Y":
                assert basis_change.compute_op.name == "SelectPauliRotYBasis"
                assert basis_change.uncompute_op.name == "SelectPauliRotYBasis"
                assert basis_change.compute_op.arguments["reverse"] is False
                assert basis_change.uncompute_op.arguments["reverse"] is True
                assert_decomposable(basis_change.compute_op)
                assert_decomposable(basis_change.uncompute_op)
            with qp.capture.pause():
                rotation = {"X": qp.RX, "Y": qp.RY}[axis]
                expected = qp.Select(
                    [rotation(angle, target_wire) for angle in runtime_angles],
                    control=control_wires,
                )
                wires = control_wires + target_wire
                assert np.allclose(
                    qp.matrix(tape, wire_order=wires), qp.matrix(expected, wire_order=wires)
                )

    @pytest.mark.jax
    def test_interface_jax(self):
        """Test that SelectPauliRot works with jax"""

        from jax import numpy as jnp

        angles = [1, 2, 3, 4]

        wires = qp.registers({"control": 2, "target": 1})
        dev = qp.device("default.qubit", wires=3)

        qs = get_tape(jnp.array(angles), wires)

        program, _ = dev.preprocess()
        tape = program([qs])
        output_jax = dev.execute(tape[0])[0]

        qs = get_tape(angles, wires)

        program, _ = dev.preprocess()
        tape = program([qs])
        output = dev.execute(tape[0])[0]

        assert qp.math.allclose(output, output_jax)

    @pytest.mark.torch
    def test_interface_torch(self):
        """Test that SelectPauliRot works with torch"""

        import torch

        angles = [1, 2, 3, 4]

        wires = qp.registers({"control": 2, "target": 1})
        dev = qp.device("default.qubit", wires=3)

        qs = get_tape(torch.tensor(angles, dtype=torch.float64), wires)

        program, _ = dev.preprocess()
        tape = program([qs])
        output_torch = qp.execute(tape[0], dev, interface="torch")[0]
        qs = get_tape(angles, wires)

        program, _ = dev.preprocess()
        tape = program([qs])
        output = dev.execute(tape[0])[0]

        assert qp.math.allclose(output, output_torch)

    @pytest.mark.jax
    def test_jax_jit(self):
        """Test that SelectPauliRot works with jax"""

        import jax
        import jax.numpy as jnp

        angles = jnp.array([1.0, 2.0, 3.0, 4.0])

        wires = qp.registers({"control": 2, "target": 1})
        dev = qp.device("default.qubit", wires=3)

        @qp.qnode(dev)
        def circuit(angles):
            qp.SelectPauliRot(
                angles,
                control_wires=wires["control"],
                target_wire=wires["target"],
                rot_axis="Y",
            )
            return qp.state()

        expected_output = circuit(angles)
        generated_output = jax.jit(circuit)(angles)

        assert np.allclose(expected_output, generated_output)
        assert qp.math.get_interface(generated_output) == "jax"
