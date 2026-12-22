# Copyright 2025 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests the ``decompose`` transform with the new experimental graph-based decomposition system."""

# pylint: disable=too-few-public-methods

from collections import defaultdict

import numpy as np
import pytest

import pennylane2 as qp
from pennylane2.core.operator import Operation
from pennylane2.decomposition.gate_set import GateSet
from pennylane2.decomposition_rules import null_decomp
from pennylane2.decomposition_rules.qubit.non_parametric_ops import paulix_to_rx
from pennylane2.exceptions import DecompositionWarning
from pennylane2.ops.mid_measure import MidMeasure
from pennylane2.ops.mid_measure.pauli_measure import PauliMeasure
from pennylane2.ops.op_math.condition import Conditional
from pennylane2.transforms.decompose import (
    _decompose_setup_inputs,
    _resolve_gate_set,
    _tape_decompose,
)
from pennylane2.typing import Float, Wire
from tests.core.operator.operator2_utils import DynOp, OneWireDynOp


@pytest.mark.unit
def test_pass_name():
    """Makes sure the ``decompose`` transform's ``pass_name`` is set correctly."""
    assert qp.decompose.pass_name == "graph-decomposition"
    assert qp.decompose.tape_transform is None
    assert qp.transforms.decompose.pass_name == "graph-decomposition"
    assert qp.transforms.decompose.tape_transform is None
    assert _tape_decompose.pass_name is None
    assert _tape_decompose.tape_transform is not None


@pytest.mark.unit
def test_decompose_setup_inputs():
    """Test that ``_decompose_setup_inputs`` forwards only the provided options."""
    args, options = _decompose_setup_inputs(gate_set={"RX", "CNOT"})
    assert args == ()
    assert options == {"gate_set": {"RX", "CNOT"}}

    args, options = _decompose_setup_inputs(gate_set="RX")
    assert args == ()
    assert options == {"gate_set": {"RX"}}

    fixed = {qp.CNOT: null_decomp}
    excluded = {qp.RX: [null_decomp]}
    args, options = _decompose_setup_inputs(
        gate_set=qp.RX, fixed_decomps=fixed, exclude_decomps=excluded
    )
    assert args == ()
    assert options == {"gate_set": {qp.RX}, "fixed_decomps": fixed, "exclude_decomps": excluded}


@pytest.mark.unit
def test_decompose_requires_gate_set():
    """The public transform rejects an explicit None gate set."""
    with pytest.raises(TypeError, match="The gate_set argument is required\\."):
        qp.decompose(gate_set=None)


@pytest.mark.unit
def test_resolve_gate_set_requires_gate_set_with_stopping_condition():
    """A stopping condition cannot replace the target gate set."""
    with pytest.raises(TypeError, match="The gate_set argument is required\\."):
        _resolve_gate_set(gate_set=None, stopping_condition=lambda op: op.name == "RX")


@pytest.mark.unit
@pytest.mark.parametrize("excluded", [None, {}, {qp.CRX: ["to_paulirot"]}])
def test_decompose_exclusions(excluded):
    """The public transform preserves provided exclusions and omits unset options."""
    bound_transform = qp.decompose(gate_set={"RX", "CZ"}, exclude_decomps=excluded)
    expected = {"gate_set": {"RX", "CZ"}}
    if excluded is not None:
        expected["exclude_decomps"] = excluded
    assert bound_transform.kwargs == expected


@pytest.mark.unit
@pytest.mark.parametrize("transform", [qp.decompose, qp.transforms.decompose])
def test_decompose_rejects_alt_decomps(transform):
    """The public decomposition transform rejects the removed alternative-rules option."""
    with pytest.raises(TypeError, match="alt_decomps"):
        transform(gate_set={"RX"}, alt_decomps={qp.RX: [null_decomp]})


@pytest.mark.catalyst
@pytest.mark.capture
@pytest.mark.parametrize("use_name", [False, True])
def test_compiled_decompose_exclusions(use_name):
    """Compiled exclusions are local to a pass."""
    pytest.importorskip("catalyst")
    registered_rules = list(qp.list_decomps(qp.CRX))
    rule = qp.list_decomps(qp.CRX)["to_h_crz"]
    gate_set = {qp.RX, qp.CZ, qp.H, qp.CRZ}

    @qp.qnode(qp.device("null.qubit", wires=2))
    def circuit():
        qp.CRX(0.5, wires=[0, 1])
        return qp.probs()

    excluded_circuit = qp.qjit(
        qp.decompose(
            circuit,
            gate_set=gate_set,
            exclude_decomps={qp.CRX: [rule.name if use_name else rule]},
        ),
        target="mlir",
    )
    assert qp.analyze(excluded_circuit, level="user")().resources.quantum_operations == {
        "RX": 2,
        "CZ": 2,
    }

    unrestricted_circuit = qp.qjit(qp.decompose(circuit, gate_set=gate_set), target="mlir")
    assert qp.analyze(unrestricted_circuit, level="user")().resources.quantum_operations == {
        "Hadamard": 2,
        "CRZ": 1,
    }

    assert list(qp.list_decomps(qp.CRX)) == registered_rules


@pytest.mark.unit
def test_weighted_graph_handles_negative_weight():
    """Tests a DecompositionGraph raises a ValueError when given negative weights."""

    tape = qp.tape.QuantumScript([])

    # edge case: negative gate weight
    with pytest.raises(ValueError, match="Negative weights"):
        _tape_decompose(tape, gate_set={"CNOT": -10.0, "RZ": 1.0})


@pytest.mark.unit
def test_weights_affect_graph_decomposition():
    tape = qp.tape.QuantumScript([qp.CRX(0.1, wires=[0, 1]), qp.Toffoli(wires=[0, 1, 2])])

    gate_set = {qp.Toffoli: 1.23, qp.RX: 4.56, qp.CZ: 0.01, qp.H: 420, qp.CRZ: 100}
    [new_tape], _ = _tape_decompose(tape, gate_set=gate_set)
    assert new_tape.operations == [
        qp.RX(0.05, wires=[1]),
        qp.CZ(wires=[0, 1]),
        qp.RX(-0.05, wires=[1]),
        qp.CZ(wires=[0, 1]),
        qp.Toffoli(wires=[0, 1, 2]),
    ]

    gate_set = {qp.Toffoli: 1.23, qp.RX: 4.56, qp.CZ: 0.01, qp.H: 0.1, qp.CRZ: 0.1}
    [new_tape], _ = _tape_decompose(tape, gate_set=gate_set)
    assert new_tape.operations == [
        qp.H(wires=[1]),
        qp.CRZ(0.10, wires=[0, 1]),
        qp.H(wires=[1]),
        qp.Toffoli(wires=[0, 1, 2]),
    ]


class CustomOp1(Operation):
    resource_keys = set()

    @property
    def resource_params(self) -> dict:
        return {}


class AnotherOp(Operation):
    """A custom operation."""

    resource_keys = set()

    @property
    def resource_params(self):
        return {}


class CustomOpDynamicWireDecomp(Operation):
    """A custom operation."""

    resource_keys = set()

    @property
    def resource_params(self):
        return {}


@qp.register_resources(
    {qp.Toffoli: 2, qp.CRot: 1}, work_wires={"burnable": 2}, name="decomp_with_work_wire"
)
def _decomp_with_work_wire(wires, **__):
    with qp.allocation.allocate(2, state="zero", restored=False) as work_wires:
        qp.Toffoli(wires=[wires[0], wires[1], work_wires[0]])
        qp.Toffoli(wires=[wires[1], work_wires[0], work_wires[1]])
        qp.CRot(0.1, 0.2, 0.3, wires=[work_wires[1], wires[2]])


@qp.register_resources({qp.Toffoli: 4, qp.CRot: 3}, name="decomp_without_work_wire")
def _decomp_without_work_wire(wires, **__):
    qp.Toffoli(wires=wires)
    qp.CRot(0.1, 0, 0, wires=[wires[0], wires[1]])
    qp.Toffoli(wires=wires[::-1])
    qp.CRot(0, 0.2, 0, wires=[wires[1], wires[2]])
    qp.Toffoli(wires=wires)
    qp.CRot(0, 0, 0.3, wires=[wires[2], wires[0]])
    qp.Toffoli(wires=wires[::1])


class LargeOpDynamicWireDecomp(Operation):
    """A larger custom operation."""

    resource_keys = set()

    @property
    def resource_params(self):
        return {}


@qp.register_resources(
    {qp.Toffoli: 2, CustomOpDynamicWireDecomp: 2},
    work_wires={"zeroed": 1},
    name="decomp2_with_work_wire",
)
def _decomp2_with_work_wire(wires, **__):
    with qp.allocation.allocate(1, state="zero", restored=True) as work_wires:
        qp.Toffoli(wires=[wires[0], wires[1], work_wires[0]])
        CustomOpDynamicWireDecomp(wires=[work_wires[0], wires[2], wires[3]])
        qp.Toffoli(wires=[wires[0], wires[1], work_wires[0]])
        CustomOpDynamicWireDecomp(wires=[wires[1], wires[2], wires[3]])


@qp.register_resources(
    {qp.Toffoli: 4, CustomOpDynamicWireDecomp: 2}, name="decomp2_without_work_wire"
)
def _decomp2_without_work_wire(wires, **__):
    qp.Toffoli(wires=[wires[0], wires[1], wires[2]])
    CustomOpDynamicWireDecomp(wires=[wires[1], wires[2], wires[3]])
    qp.Toffoli(wires=[wires[1], wires[2], wires[3]])
    qp.Toffoli(wires=[wires[2], wires[3], wires[4]])
    CustomOpDynamicWireDecomp(wires=[wires[2], wires[3], wires[4]])
    qp.Toffoli(wires=[wires[2], wires[1], wires[0]])


class TestDecomposeGraphEnabled:
    """Tests the graph-based decompose transform."""

    @pytest.mark.unit
    def test_none_gate_set_error(self):
        """Tests that an error is raised when gate_set is None."""

        tape = qp.tape.QuantumScript([])
        with pytest.raises(TypeError, match="The gate_set argument is required."):
            _tape_decompose(tape, gate_set=None, stopping_condition=lambda op: True)

    @pytest.mark.integration
    def test_mixed_gate_set_specification(self):
        """Tests that the gate_set can be specified as both a type and a string."""

        tape = qp.tape.QuantumScript([qp.RX(0.5, wires=[0]), qp.CNOT(wires=[0, 1])])
        [new_tape], _ = _tape_decompose(tape, gate_set={"RX", qp.CNOT})
        assert new_tape.operations == tape.operations

    @pytest.mark.integration
    def test_gate_set_targeted_decompositions(self):
        """Tests that a simple circuit is correctly decomposed into different gate sets."""

        tape = qp.tape.QuantumScript(
            [
                qp.H(0),  # non-parametric op
                qp.Rot(0.1, 0.2, 0.3, wires=[0]),  # parametric single-qubit op
                qp.MultiRZ(0.5, wires=[0, 1, 2]),  # parametric multi-qubit op
            ]
        )

        [new_tape], _ = _tape_decompose(tape, gate_set={"Hadamard", "CNOT", "RZ", "RY"})
        assert new_tape.operations == [
            # H is in the target gate set
            qp.H(0),
            # Rot decomposes to ZYZ
            qp.RZ(0.1, wires=[0]),
            qp.RY(0.2, wires=[0]),
            qp.RZ(0.3, wires=[0]),
            # Decomposition of MultiRZ
            qp.CNOT(wires=[2, 1]),
            qp.CNOT(wires=[1, 0]),
            qp.RZ(0.5, wires=[0]),
            qp.CNOT(wires=[1, 0]),
            qp.CNOT(wires=[2, 1]),
        ]

        [new_tape], _ = _tape_decompose(tape, gate_set={"RY", "RZ", "CZ", "GlobalPhase"})
        assert new_tape.operations == [
            # The H decomposes to RZ and RY
            qp.RZ(np.pi, wires=[0]),
            qp.RY(np.pi / 2, wires=[0]),
            qp.GlobalPhase(-np.pi / 2),
            # Rot decomposes to ZYZ
            qp.RZ(0.1, wires=[0]),
            qp.RY(0.2, wires=[0]),
            qp.RZ(0.3, wires=[0]),
            # CNOT decomposes to H and CZ, where H decomposes to RZ and RY
            qp.RZ(np.pi, wires=[1]),
            qp.RY(np.pi / 2, wires=[1]),
            qp.GlobalPhase(-np.pi / 2),
            qp.CZ(wires=[2, 1]),
            qp.RZ(np.pi, wires=[1]),
            qp.RY(np.pi / 2, wires=[1]),
            qp.GlobalPhase(-np.pi / 2),
            # second CNOT
            qp.RZ(np.pi, wires=[0]),
            qp.RY(np.pi / 2, wires=[0]),
            qp.GlobalPhase(-np.pi / 2),
            qp.CZ(wires=[1, 0]),
            qp.RZ(np.pi, wires=[0]),
            qp.RY(np.pi / 2, wires=[0]),
            qp.GlobalPhase(-np.pi / 2),
            # The middle RZ
            qp.RZ(0.5, wires=[0]),
            # The last two CNOTs
            qp.RZ(np.pi, wires=[0]),
            qp.RY(np.pi / 2, wires=[0]),
            qp.GlobalPhase(-np.pi / 2),
            qp.CZ(wires=[1, 0]),
            qp.RZ(np.pi, wires=[0]),
            qp.RY(np.pi / 2, wires=[0]),
            qp.GlobalPhase(-np.pi / 2),
            qp.RZ(np.pi, wires=[1]),
            qp.RY(np.pi / 2, wires=[1]),
            qp.GlobalPhase(-np.pi / 2),
            qp.CZ(wires=[2, 1]),
            qp.RZ(np.pi, wires=[1]),
            qp.RY(np.pi / 2, wires=[1]),
            qp.GlobalPhase(-np.pi / 2),
        ]

    @pytest.mark.integration
    def test_fixed_decomp(self):
        """Tests that a fixed decomposition rule is used instead of the stock ones."""

        @qp.register_resources({qp.RY: 2, qp.CZ: 1, qp.Z: 2}, name="my_cnot")
        def my_cnot(wires, **__):
            qp.RY(np.pi / 2, wires[1])
            qp.Z(wires[1])
            qp.CZ(wires=wires)
            qp.RY(np.pi / 2, wires[1])
            qp.Z(wires[1])

        tape = qp.tape.QuantumScript([qp.CNOT(wires=[1, 0])])
        [new_tape], _ = _tape_decompose(
            tape,
            gate_set={"RY", "RZ", "CZ", "Hadamard", "GlobalPhase"},
            fixed_decomps={qp.CNOT: my_cnot},
        )
        assert new_tape.operations == [
            qp.RY(np.pi / 2, wires=[0]),
            qp.RZ(np.pi, wires=[0]),
            qp.GlobalPhase(-np.pi / 2),
            qp.CZ(wires=[1, 0]),
            qp.RY(np.pi / 2, wires=[0]),
            qp.RZ(np.pi, wires=[0]),
            qp.GlobalPhase(-np.pi / 2),
        ]

    @pytest.mark.integration
    def test_alt_decomp_not_used(self):
        """Tests that alt_decomp isn't necessarily used if it's not efficient."""

        @qp.register_resources({qp.RY: 2, qp.CZ: 1, qp.Z: 2}, name="my_cnot")
        def my_cnot(wires, **__):
            qp.RY(np.pi / 2, wires[1])
            qp.Z(wires[1])
            qp.CZ(wires=wires)
            qp.RY(np.pi / 2, wires[1])
            qp.Z(wires[1])

        tape = qp.tape.QuantumScript([qp.CNOT(wires=[1, 0])])
        [new_tape], _ = _tape_decompose(
            tape,
            gate_set={"RY", "RZ", "CZ", "Hadamard", "GlobalPhase"},
            alt_decomps={qp.CNOT: [my_cnot]},
        )
        assert new_tape.operations == [
            qp.H(0),
            qp.CZ(wires=[1, 0]),
            qp.H(0),
        ]

    @pytest.mark.integration
    def test_alt_decomp(self):
        """Tests that alternative decomposition rules are used when applicable."""

        @qp.register_resources({qp.RY: 2, qp.CZ: 1, qp.Z: 2}, name="my_cnot")
        def my_cnot(wires, **__):
            qp.RY(np.pi / 2, wires[1])
            qp.Z(wires[1])
            qp.CZ(wires=wires)
            qp.RY(np.pi / 2, wires[1])
            qp.Z(wires[1])

        tape = qp.tape.QuantumScript([qp.CNOT(wires=[1, 0])])
        [new_tape], _ = _tape_decompose(
            tape,
            gate_set={"RY", "RZ", "CZ", "PauliZ", "GlobalPhase"},
            alt_decomps={qp.CNOT: [my_cnot]},
        )
        assert new_tape.operations == [
            qp.RY(np.pi / 2, wires=[0]),
            qp.Z(0),
            qp.CZ(wires=[1, 0]),
            qp.RY(np.pi / 2, wires=[0]),
            qp.Z(0),
        ]

    @pytest.mark.integration
    def test_fall_back(self):
        """Tests that op.decompose() is used for ops unsolved in the graph."""

        class CustomOpWithFallback(Operation):
            """Dummy custom op."""

            resource_keys = set()

            @property
            def resource_params(self):
                return {}

            def decomposition(self):
                return [qp.H(self.wires[1]), qp.CNOT(self.wires), qp.H(self.wires[1])]

        @qp.register_resources({qp.CRZ: 1}, name="my_decomp")
        def my_decomp(wires, **__):
            qp.CRZ(np.pi, wires=wires)

        tape = qp.tape.QuantumScript([CustomOpWithFallback(wires=[0, 1])])

        with pytest.warns(
            DecompositionWarning, match="The graph-based decomposition system is unable"
        ):
            [new_tape], _ = _tape_decompose(
                [tape],
                gate_set={"CNOT", "Hadamard"},
                fixed_decomps={CustomOpWithFallback: my_decomp},
            )

        assert new_tape.operations == [qp.H(1), qp.CNOT(wires=[0, 1]), qp.H(1)]

    @pytest.mark.integration
    def test_strict_false(self, recwarn):
        """Test that a decomposition is found if strict=False."""

        @qp.register_resources({AnotherOp: 1}, name="decomp")
        def _decomp(wires):
            AnotherOp(wires)

        tape = qp.tape.QuantumScript([CustomOp1([0, 1])])

        qp.add_decomps(CustomOp1, _decomp)
        [decomp], _ = _tape_decompose(tape, gate_set=qp.gate_sets.CLIFFORD_T, strict=False)

        assert decomp.operations == [AnotherOp([0, 1])]
        assert not recwarn

    @pytest.mark.integration
    def test_no_decomp_op_with_alternative(self, recwarn):
        """Tests that when strict=False, ops without decompositions are not chosen
        if there is an alternative pathway available."""

        @qp.register_resources({AnotherOp: 1}, name="decomp")
        def _decomp(wires):
            AnotherOp(wires)

        @qp.register_resources({qp.H: 2, qp.CNOT: 1}, name="decomp2")
        def _decomp2(wires):
            qp.H(wires[1])
            qp.CNOT(wires)
            qp.H(wires[1])

        tape = qp.tape.QuantumScript([AnotherOp([0, 1]), CustomOp1([0, 1])])

        qp.add_decomps(CustomOp1, _decomp, _decomp2)
        [decomp], _ = _tape_decompose(tape, gate_set=qp.gate_sets.CLIFFORD_T, strict=False)

        assert decomp.operations == [AnotherOp([0, 1]), qp.H(1), qp.CNOT([0, 1]), qp.H(1)]
        assert not recwarn

    @pytest.mark.integration
    def test_global_phase_warning(self):
        """Tests that a sensible warning is raised when the graph fails to find a solution
        due to GlobalPhase not being part of the gate set."""

        class LegacyX(CustomOp1):
            """Legacy X gate with a method-based decomposition."""

            def decomposition(self):
                return [qp.RX(np.pi, wires=self.wires), qp.GlobalPhase(-np.pi / 2)]

        qp.add_decomps(LegacyX, paulix_to_rx)
        tape = qp.tape.QuantumScript([LegacyX(wires=0)])

        # Only legacy operators fall back to op.decomposition() after graph solving fails.
        # This exposes the unsupported GlobalPhase and triggers the second warning.
        with pytest.warns(UserWarning, match="GlobalPhase is not assumed"):
            with pytest.warns(DecompositionWarning, match="decomposition system is unable"):
                [new_tape], _ = _tape_decompose(tape, gate_set={"RX"})

        assert new_tape.operations == [qp.RX(np.pi, wires=0), qp.GlobalPhase(-np.pi / 2)]

    @pytest.mark.integration
    def test_controlled_decomp(self):
        """Tests decomposing a controlled operation."""

        # MultiRZ decomposes into a ChangeOpBasis conjugating an RZ with a CNOT ladder, so
        # controlling it only controls the RZ and leaves the ladder as plain CNOTs rather than
        # promoting them to Toffolis.
        # The decomposition of MultiRZ also contains an RZ gate
        # So this also tests logic involving custom controlled operators.
        ops = [qp.ctrl(qp.MultiRZ(0.5, wires=[0, 1]), control=[2])]
        tape = qp.tape.QuantumScript(ops)
        # The graph accounts for possible X gates on zero-valued controls.
        [new_tape], _ = _tape_decompose(tape, gate_set={"RZ", "CNOT", "Toffoli", "PauliX"})
        assert new_tape.operations == [
            # The conjugating ladder stays control-free
            qp.CNOT(wires=[1, 0]),
            # Decomposition of C(RZ) -> CRZ
            qp.RZ(0.25, wires=[0]),
            qp.CNOT(wires=[0, 2]),
            qp.RZ(-0.25, wires=[2]),
            qp.CNOT(wires=[0, 2]),
            # The conjugating ladder stays control-free
            qp.CNOT(wires=[1, 0]),
        ]

    @pytest.mark.integration
    def test_controlled_op_shared_control(self):
        """A 4-control RZ with 3 zeroed work wires should collapse to one TemporaryAND
        ladder plus a single CRZ, not a CRZ per control wire."""
        op = qp.ctrl(
            qp.RZ(0.5, 0),
            control=[1, 2, 3, 4],
            work_wires=[5, 6, 7],
            work_wire_type="zeroed",
        )
        tape = qp.tape.QuantumScript([op])
        gate_set = {"TemporaryAND", "Adjoint(TemporaryAND)", "CRZ", "X"}
        [new_tape], _ = _tape_decompose(tape, gate_set=gate_set)
        op_names = [operation.name for operation in new_tape.operations]
        expected = ["TemporaryAND"] * 3 + ["CRZ"] + ["Adjoint(TemporaryAND)"] * 3
        assert op_names == expected

    @pytest.mark.integration
    def test_controlled_change_op_basis(self):
        """Tests that a controlled ChangeOpBasis is correctly decomposed."""

        op = qp.ctrl(
            qp.change_op_basis(qp.SWAP([1, 2]), qp.PhaseAdder(1, x_wires=[1, 2])), control=0
        )
        tape = qp.tape.QuantumScript([op])
        [new_tape], _ = _tape_decompose(tape, gate_set=qp.gate_sets.ALL_OPS, max_expansion=1)

        assert new_tape.operations == [
            qp.SWAP([1, 2]),
            qp.ctrl(qp.PhaseAdder(1, x_wires=[1, 2]), control=0),
            qp.adjoint(qp.SWAP([1, 2])),
        ]

    @pytest.mark.integration
    def test_controlled_pow(self):
        """Tests that a controlled Pow is correctly decomposed."""

        op = qp.ctrl(qp.pow(qp.QubitUnitary([[0, 1], [1, 0]], wires=0), 1), control=1)
        tape = qp.tape.QuantumScript([op])
        [new_tape], _ = _tape_decompose(tape, gate_set={qp.ControlledQubitUnitary})
        assert new_tape.operations == [qp.ControlledQubitUnitary([[0, 1], [1, 0]], wires=[1, 0])]

    @pytest.mark.integration
    def test_adjoint_decomp(self):
        """Tests decomposing an adjoint operation."""

        @qp.register_resources({qp.RX: 1, qp.RY: 1, qp.RZ: 1}, name="custom_decomp")
        def custom_decomp(theta, phi, omega, wires):
            qp.RX(theta, wires[0])
            qp.RY(phi, wires[0])
            qp.RZ(omega, wires[0])

        tape = qp.tape.QuantumScript(
            [
                qp.adjoint(qp.RX(0.5, wires=[0])),
                qp.adjoint(qp.adjoint(qp.MultiRZ(0.5, wires=[0, 1]))),
                qp.adjoint(CustomOp1(0.1, 0.2, 0.3, wires=[0])),
            ]
        )
        [new_tape], _ = _tape_decompose(
            tape,
            gate_set={"CNOT", "RX", "RY", "RZ"},
            fixed_decomps={CustomOp1: custom_decomp},
        )
        assert new_tape.operations == [
            qp.RX(-0.5, wires=[0]),
            qp.CNOT(wires=[1, 0]),
            qp.RZ(0.5, wires=[0]),
            qp.CNOT(wires=[1, 0]),
            qp.RZ(-0.3, wires=[0]),
            qp.RY(-0.2, wires=[0]),
            qp.RX(-0.1, wires=[0]),
        ]

    @pytest.mark.parametrize("m_type", ["mcm", "ppm"])
    def test_decompose_with_mid_measures(self, m_type):
        """Tests that circuits and decomposition rules containing MCMs and PPMs are supported."""

        measure_obj_class = MidMeasure if m_type == "mcm" else PauliMeasure
        # ``MidMeasure`` and ``PauliMeasure`` are ``Operator2``s with compilable arguments, so
        # neither can be abstractified from its bare type; abstract instances are used as the
        # resource keys.
        measure_resource = (
            MidMeasure(wires=Wire[1]) if m_type == "mcm" else PauliMeasure("XY", wires=Wire[2])
        )

        @qp.register_resources({qp.H: 2, measure_resource: 1}, name="custom_decomp")
        def _custom_decomp(wires, **_):
            qp.H(wires[0])
            m0 = (
                qp.measure(wires[0])
                if m_type == "mcm"
                else qp.pauli_measure("XY", wires=[wires[0], wires[1]])
            )
            qp.cond(m0, qp.H)(wires[1])

        @qp.register_resources({qp.H: 3, qp.X: 2, qp.CNOT: 1}, name="expensive_decomp")
        def _expensive_decomp(wires, **_):
            raise NotImplementedError

        @_tape_decompose(
            gate_set={qp.RX, qp.RY, qp.RZ, qp.CNOT, "measure", "ppm"},
            fixed_decomps={qp.GlobalPhase: null_decomp},
            alt_decomps={CustomOp1: [_custom_decomp, _expensive_decomp]},
        )
        @qp.qnode(qp.device("default.qubit"))
        def circuit():
            CustomOp1(wires=[0, 1])
            m0 = qp.measure(0) if m_type == "mcm" else qp.pauli_measure("XZ", wires=[0, 1])
            qp.cond(m0, qp.X)(0)
            return qp.probs()

        decomposed_tape = qp.workflow.construct_tape(circuit, level="user")()
        assert len(decomposed_tape.operations) == 7

        def equivalent_circuit():
            qp.RZ(np.pi, wires=0)
            qp.RY(np.pi / 2, wires=0)
            m0 = qp.measure(0) if m_type == "mcm" else qp.pauli_measure("XZ", wires=[0, 1])
            qp.cond(m0, qp.RZ)(np.pi, wires=1)
            qp.cond(m0, qp.RY)(np.pi / 2, wires=1)
            m1 = qp.measure(0) if m_type == "mcm" else qp.pauli_measure("XY", wires=[0, 1])
            qp.cond(m1, qp.RX)(np.pi, wires=0)

        with qp.queuing.AnnotatedQueue() as q:
            equivalent_circuit()

        qp.assert_equal(decomposed_tape.operations[0], q.queue[0])
        qp.assert_equal(decomposed_tape.operations[1], q.queue[1])
        assert isinstance(decomposed_tape.operations[3], Conditional)
        assert isinstance(decomposed_tape.operations[4], Conditional)
        assert isinstance(decomposed_tape.operations[6], Conditional)
        qp.assert_equal(decomposed_tape.operations[3].base, q.queue[3].base)
        qp.assert_equal(decomposed_tape.operations[4].base, q.queue[4].base)
        qp.assert_equal(decomposed_tape.operations[6].base, q.queue[6].base)
        assert isinstance(decomposed_tape.operations[2], measure_obj_class)
        assert isinstance(decomposed_tape.operations[5], measure_obj_class)

    @pytest.mark.integration
    @pytest.mark.parametrize(
        "num_work_wires, expected_gate_count",
        [
            (
                None,
                {
                    qp.Toffoli: 2 + 2 * 2 + 2,
                    qp.RZ: 2 * 3 + 3,
                    qp.RY: 2 * 2 + 2,
                    qp.CNOT: 2 * 2 + 2,
                },
            ),
            (
                0,
                {
                    qp.Toffoli: 4 + 2 * 4 + 4,
                    qp.RZ: 2 * 3 * 3 + 3 * 3,
                    qp.RY: 2 * 3 * 2 + 3 * 2,
                    qp.CNOT: 2 * 3 * 2 + 3 * 2,
                },
            ),
            (
                1,
                {
                    qp.Toffoli: 2 + 2 * 4 + 4,
                    qp.RZ: 2 * 3 * 3 + 3 * 3,
                    qp.RY: 2 * 3 * 2 + 3 * 2,
                    qp.CNOT: 2 * 3 * 2 + 3 * 2,
                },
            ),
            (
                2,
                {
                    qp.Toffoli: 4 + 2 * 2 + 2,
                    qp.RZ: 2 * 3 + 3,
                    qp.RY: 2 * 2 + 2,
                    qp.CNOT: 2 * 2 + 2,
                },
            ),
            (
                3,
                {
                    qp.Toffoli: 2 + 2 * 2 + 2,
                    qp.RZ: 2 * 3 + 3,
                    qp.RY: 2 * 2 + 2,
                    qp.CNOT: 2 * 2 + 2,
                },
            ),
        ],
    )
    def test_dynamic_work_wire_allocation(self, num_work_wires, expected_gate_count):
        """Tests that the decompose transform supports dynamic wire allocation."""

        op1 = LargeOpDynamicWireDecomp(wires=[0, 1, 2, 3, 4])
        op2 = CustomOpDynamicWireDecomp(wires=[0, 1, 2])
        tape = qp.tape.QuantumScript([op1, op2])

        [decomp], _ = _tape_decompose(
            [tape],
            gate_set={qp.Toffoli, qp.RZ, qp.RY, qp.CNOT},
            num_work_wires=num_work_wires,
            alt_decomps={
                CustomOpDynamicWireDecomp: [_decomp_without_work_wire, _decomp_with_work_wire],
                LargeOpDynamicWireDecomp: [_decomp2_without_work_wire, _decomp2_with_work_wire],
            },
        )
        if num_work_wires is None:
            [result], _ = qp.transforms.resolve_dynamic_wires([decomp], min_int=5)
        else:
            [result], _ = qp.transforms.resolve_dynamic_wires(
                [decomp], zeroed=range(5, 5 + num_work_wires)
            )

        gate_counts = defaultdict(int)
        for op in result.operations:
            if isinstance(op, qp.ops.MidMeasure):
                continue
            gate_counts[type(op)] += 1
        assert gate_counts == expected_gate_count

    def test_minimize_work_wires(self):
        """Tests that the number of allocations can be minimized."""

        @qp.register_resources(
            {qp.CNOT: 2, LargeOpDynamicWireDecomp: 2}, work_wires={"zeroed": 1}, name="some_decomp"
        )
        def _some_decomp(wires):
            with qp.allocation.allocate(1, state="zero", restored=True) as work_wires:
                qp.CNOT([wires[0], work_wires[0]])
                LargeOpDynamicWireDecomp(wires)
                qp.CNOT([wires[0], work_wires[0]])

        op1 = AnotherOp(wires=[0, 1, 2, 3, 4])
        op2 = CustomOpDynamicWireDecomp(wires=[0, 1, 4])
        tape = qp.tape.QuantumScript([op1, op2])

        [decomp], _ = _tape_decompose(
            [tape],
            gate_set={qp.Toffoli: 1, qp.CRot: 7, qp.CNOT: 1},
            num_work_wires=None,
            minimize_work_wires=True,
            alt_decomps={
                CustomOpDynamicWireDecomp: [_decomp_with_work_wire, _decomp_without_work_wire],
                LargeOpDynamicWireDecomp: [_decomp2_with_work_wire],
                AnotherOp: [_some_decomp],
            },
        )

        [result], _ = qp.transforms.resolve_dynamic_wires([decomp], min_int=5)

        with qp.queuing.AnnotatedQueue() as q:
            # The only decomposition rule available for SomeOtherOp
            with qp.allocation.allocate(1, state="zero", restored=True) as work_wires:
                qp.CNOT([0, work_wires[0]])
                # The only decomposition available for LargeOpDynamicWireDecomp
                with qp.allocation.allocate(1, state="zero", restored=True) as sub_work_wires:
                    qp.Toffoli(wires=[0, 1, sub_work_wires[0]])
                    # At this point, to minimize the number of work wires allocated, we
                    # select the decomposition rule that does not use any work wires for
                    # the CustomOpDynamicWireDecomp at the very bottom of the chain
                    _decomp_without_work_wire(wires=[sub_work_wires[0], 2, 3])
                    qp.Toffoli(wires=[0, 1, sub_work_wires[0]])
                    _decomp_without_work_wire(wires=[1, 2, 3])
                qp.CNOT([0, work_wires[0]])
            # Since the SomeOtherOp that came before already used two work wires, this
            # second CustomOpDynamicWireDecomp should be free to use up to two work wires,
            # and we verify that this is indeed what happens.
            _decomp_with_work_wire(wires=[0, 1, 4])

        expected = qp.tape.QuantumScript.from_queue(q)
        [expected], _ = qp.transforms.resolve_dynamic_wires([expected], min_int=5)

        for actual, exp in zip(result.operations, expected.operations, strict=True):
            qp.assert_equal(actual, exp)

    def test_operator2_integration(self):
        """Tests that circuits containing Operator2 instances can be decomposed."""

        @qp.register_resources(
            {qp.H: 2, qp.CNOT: 1, DynOp(Float, Wire[2]): 2}, name="custom_decomp"
        )
        def _custom_decomp(theta, wires):
            qp.H(wires[0])
            qp.H(wires[1])
            DynOp(theta / 2, wires[:2])
            qp.CNOT(wires[:2])
            DynOp(theta / 2, wires[:2])

        @qp.register_resources({qp.CNOT: 1, OneWireDynOp: 2}, name="dynop_decomp")
        def _dynop_decomp(phi, wires):
            OneWireDynOp(phi / 2, wires[0])
            qp.CNOT(wires)
            OneWireDynOp(phi / 2, wires[1])

        with qp.queuing.AnnotatedQueue() as q:
            CustomOp1(0.6, [0, 1])
            DynOp(0.5, [0, 1])

        tape = qp.tape.QuantumScript.from_queue(q)

        expected = [
            qp.H(0),
            qp.H(1),
            OneWireDynOp(0.15, 0),
            qp.CNOT([0, 1]),
            OneWireDynOp(0.15, 1),
            qp.CNOT([0, 1]),
            OneWireDynOp(0.15, 0),
            qp.CNOT([0, 1]),
            OneWireDynOp(0.15, 1),
            OneWireDynOp(0.25, 0),
            qp.CNOT([0, 1]),
            OneWireDynOp(0.25, 1),
        ]

        qp.add_decomps(CustomOp1, _custom_decomp)
        qp.add_decomps(DynOp, _dynop_decomp)

        [result], _ = _tape_decompose([tape], gate_set={qp.CNOT, qp.H, OneWireDynOp})

        assert result.operations == expected


@pytest.mark.unit
def test_stopping_condition_graph_enabled():
    """Tests that the stopping condition is resolved correctly."""

    def _stopping_condition(op):
        return op.num_params > 0 and all(qp.math.allclose(p, 0) for p in op.parameters)

    gate_set, stopping_condition = _resolve_gate_set({"RX", "RY"}, _stopping_condition)
    assert stopping_condition(qp.RX(0.1, wires=0))
    assert stopping_condition(qp.RY(0.1, wires=0))
    assert not stopping_condition(qp.RZ(0.1, wires=0))
    assert stopping_condition(qp.RZ(0, wires=1))
    assert gate_set == GateSet({"RX", "RY"})


@pytest.mark.integration
def test_stopping_condition():
    """Tests that the stopping condition is respected."""

    # Prepare a unitary matrix that we want to decompose
    U = qp.matrix(qp.Rot(0.1, 0.2, 0.3, wires=0) @ qp.Identity(wires=1))

    def stopping_condition(op):
        if isinstance(op, qp.QubitUnitary):
            identity = qp.math.eye(2 ** len(op.wires))
            return qp.math.allclose(op.matrix(), identity)

        return False

    tape = qp.tape.QuantumScript([qp.QubitUnitary(U, wires=[0, 1])])

    [decomp], _ = _tape_decompose(
        tape,
        gate_set={qp.RZ, qp.RY, qp.GlobalPhase, qp.CNOT},
        stopping_condition=stopping_condition,
    )

    assert decomp.operations == [
        qp.RZ(0.1, wires=[0]),
        qp.RY(0.2, wires=[0]),
        qp.RZ(0.3, wires=[0]),
        qp.QubitUnitary(qp.math.eye(2), wires=[1]),
    ]
