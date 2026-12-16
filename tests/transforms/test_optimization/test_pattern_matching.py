# Copyright 2022 Xanadu Quantum Technologies Inc.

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
Unit tests for the optimization transform ``pattern_matching_optimization``.
"""

# pylint: disable=too-many-statements


import pytest

import pennylane2 as qp
import pennylane2.numpy as np
from pennylane2.exceptions import QuantumFunctionError
from pennylane2.transforms.commutation_dag import commutation_dag
from pennylane2.transforms.optimization.pattern_matching import (
    BackwardMatch,
    ForwardMatch,
    _update_qubits,
    pattern_matching,
    pattern_matching_optimization,
)


class TestPatternMatchingOptimization:
    """Pattern matching circuit optimization tests."""

    @pytest.mark.parametrize(
        "spectator_wire, matched_wire",
        [
            (1, 0),
            (2, 0),
            ("b", "a"),
        ],
    )
    def test_pattern_matching_preserves_physical_wire_mapping(self, spectator_wire, matched_wire):
        """Test that pattern matching preserves the original physical wire labels."""
        pattern = qp.tape.QuantumScript([qp.S(0), qp.S(0), qp.PauliZ(0)])

        tape = qp.tape.QuantumScript(
            [
                qp.PauliX(spectator_wire),
                qp.PauliZ(matched_wire),
                qp.S(matched_wire),
            ]
        )

        (optimized_tape,), _ = pattern_matching_optimization(tape, pattern_tapes=[pattern])

        wire_order = sorted(tape.wires, key=str)

        assert np.allclose(
            qp.matrix(tape, wire_order=wire_order),
            qp.matrix(optimized_tape, wire_order=wire_order),
        )

    def test_simple_quantum_function_pattern_matching(self):
        """Test pattern matching algorithm for circuit optimization with a CNOTs template."""

        def circuit():
            qp.Toffoli(wires=[3, 4, 0])
            qp.CNOT(wires=[1, 4])
            qp.CNOT(wires=[2, 1])
            qp.Hadamard(wires=3)
            qp.PauliZ(wires=1)
            qp.CNOT(wires=[2, 3])
            qp.Toffoli(wires=[2, 3, 0])
            qp.CNOT(wires=[1, 4])
            return qp.expval(qp.PauliX(wires=0))

        with qp.queuing.AnnotatedQueue() as q_template:
            qp.CNOT(wires=[1, 2])
            qp.CNOT(wires=[0, 1])
            qp.CNOT(wires=[1, 2])
            qp.CNOT(wires=[0, 1])
            qp.CNOT(wires=[0, 2])

        template = qp.tape.QuantumScript.from_queue(q_template)
        dev = qp.device("default.qubit", wires=5)

        qnode = qp.QNode(circuit, dev)
        qnode_res = qnode()

        optimized_qfunc = pattern_matching_optimization(circuit, pattern_tapes=[template])
        optimized_qnode = qp.QNode(optimized_qfunc, dev)
        optimized_qnode_res = optimized_qnode()

        tape = qp.workflow.construct_tape(qnode)()
        tape_optimized = qp.workflow.construct_tape(optimized_qnode)()

        cnots_qnode = qp.resource.resources_from_tape(tape).quantum_operations["CNOT"]
        cnots_optimized_qnode = qp.resource.resources_from_tape(tape_optimized).quantum_operations[
            "CNOT"
        ]

        tape = qp.workflow.construct_tape(qnode)()
        assert len(tape.operations) == 8
        assert cnots_qnode == 4

        optimized_tape = qp.workflow.construct_tape(optimized_qnode)()
        assert len(optimized_tape.operations) == 7
        assert cnots_optimized_qnode == 3

        assert qnode_res == optimized_qnode_res
        assert np.allclose(qp.matrix(optimized_qnode)(), qp.matrix(qnode)())

    def test_simple_quantum_function_pattern_matching_qnode(self):
        """Test pattern matching algorithm for circuit optimization with a CNOTs template."""
        dev = qp.device("default.qubit", wires=5)

        @qp.qnode(device=dev)
        def circuit():
            qp.Toffoli(wires=[3, 4, 0])
            qp.CNOT(wires=[1, 4])
            qp.CNOT(wires=[2, 1])
            qp.Hadamard(wires=3)
            qp.PauliZ(wires=1)
            qp.CNOT(wires=[2, 3])
            qp.Toffoli(wires=[2, 3, 0])
            qp.CNOT(wires=[1, 4])
            return qp.expval(qp.PauliX(wires=0))

        with qp.queuing.AnnotatedQueue() as q_template:
            qp.CNOT(wires=[1, 2])
            qp.CNOT(wires=[0, 1])
            qp.CNOT(wires=[1, 2])
            qp.CNOT(wires=[0, 1])
            qp.CNOT(wires=[0, 2])

        template = qp.tape.QuantumScript.from_queue(q_template)

        optimized_qnode = pattern_matching_optimization(circuit, pattern_tapes=[template])
        optimized_qnode()
        assert np.allclose(qp.matrix(optimized_qnode)(), qp.matrix(circuit)())

    def test_custom_quantum_cost(self):
        """Test pattern matching algorithm for circuit optimization with a CNOTs template with custom quantum dict."""

        def circuit():
            qp.Toffoli(wires=[3, 4, 0])
            qp.CNOT(wires=[1, 4])
            qp.CNOT(wires=[2, 1])
            qp.Hadamard(wires=3)
            qp.PauliZ(wires=1)
            qp.CNOT(wires=[2, 3])
            qp.Toffoli(wires=[2, 3, 0])
            qp.CNOT(wires=[1, 4])
            return qp.expval(qp.PauliX(wires=0))

        with qp.queuing.AnnotatedQueue() as q_template:
            qp.CNOT(wires=[1, 2])
            qp.CNOT(wires=[0, 1])
            qp.CNOT(wires=[1, 2])
            qp.CNOT(wires=[0, 1])
            qp.CNOT(wires=[0, 2])

        template = qp.tape.QuantumScript.from_queue(q_template)
        dev = qp.device("default.qubit", wires=5)

        qnode = qp.QNode(circuit, dev)
        qnode_res = qnode()

        quantum_cost = {"CNOT": 10}
        optimized_qfunc = pattern_matching_optimization(
            circuit, pattern_tapes=[template], custom_quantum_cost=quantum_cost
        )
        optimized_qnode = qp.QNode(optimized_qfunc, dev)
        optimized_qnode_res = optimized_qnode()

        tape = qp.workflow.construct_tape(qnode)()
        tape_optimized = qp.workflow.construct_tape(optimized_qnode)()

        cnots_qnode = qp.resource.resources_from_tape(tape).quantum_operations["CNOT"]
        cnots_optimized_qnode = qp.resource.resources_from_tape(tape_optimized).quantum_operations[
            "CNOT"
        ]

        tape = qp.workflow.construct_tape(qnode)()
        assert len(tape.operations) == 8
        assert cnots_qnode == 4

        optimized_tape = qp.workflow.construct_tape(optimized_qnode)()
        assert len(optimized_tape.operations) == 7
        assert cnots_optimized_qnode == 3

        assert qnode_res == optimized_qnode_res
        assert np.allclose(qp.matrix(optimized_qnode)(), qp.matrix(qnode)())

    def test_no_match_not_optimized(self):
        """Test pattern matching algorithm for circuit optimization with no match and therefore no optimization."""

        def circuit():
            qp.Toffoli(wires=[3, 4, 0])
            qp.CNOT(wires=[1, 4])
            qp.CNOT(wires=[2, 1])
            qp.Hadamard(wires=3)
            qp.PauliZ(wires=1)
            qp.CNOT(wires=[2, 3])
            qp.Toffoli(wires=[2, 3, 0])
            qp.CNOT(wires=[1, 4])
            return qp.expval(qp.PauliX(wires=0))

        with qp.queuing.AnnotatedQueue() as q_template:
            qp.PauliX(wires=0)
            qp.PauliX(wires=0)

        template = qp.tape.QuantumScript.from_queue(q_template)
        dev = qp.device("default.qubit", wires=5)

        qnode = qp.QNode(circuit, dev)
        qnode_res = qnode()

        optimized_qfunc = pattern_matching_optimization(circuit, pattern_tapes=[template])
        optimized_qnode = qp.QNode(optimized_qfunc, dev)
        optimized_qnode_res = optimized_qnode()

        tape = qp.workflow.construct_tape(qnode)()
        tape_optimized = qp.workflow.construct_tape(optimized_qnode)()

        cnots_qnode = qp.resource.resources_from_tape(tape).quantum_operations["CNOT"]
        cnots_optimized_qnode = qp.resource.resources_from_tape(tape_optimized).quantum_operations[
            "CNOT"
        ]

        tape = qp.workflow.construct_tape(qnode)()
        assert len(tape.operations) == 8
        assert cnots_qnode == 4

        optimized_tape = qp.workflow.construct_tape(optimized_qnode)()
        assert len(optimized_tape.operations) == 8
        assert cnots_optimized_qnode == 4

        assert qnode_res == optimized_qnode_res
        assert np.allclose(qp.matrix(optimized_qnode)(), qp.matrix(qnode)())

    def test_adjoint_s(self):
        def circuit():
            qp.S(wires=0)
            qp.PauliZ(wires=0)
            qp.S(wires=1)
            qp.CZ(wires=[0, 1])
            qp.S(wires=1)
            qp.S(wires=2)
            qp.CZ(wires=[1, 2])
            qp.S(wires=2)
            return qp.expval(qp.PauliX(wires=0))

        with qp.queuing.AnnotatedQueue() as q_template:
            qp.S(wires=0)
            qp.S(wires=0)
            qp.PauliZ(wires=0)

        template = qp.tape.QuantumScript.from_queue(q_template)
        dev = qp.device("default.qubit", wires=5)

        qnode = qp.QNode(circuit, dev)
        qnode_res = qnode()

        optimized_qfunc = pattern_matching_optimization(circuit, pattern_tapes=[template])
        optimized_qnode = qp.QNode(optimized_qfunc, dev)
        optimized_qnode_res = optimized_qnode()

        tape = qp.workflow.construct_tape(qnode)()
        tape_optimized = qp.workflow.construct_tape(optimized_qnode)()

        s_qnode = qp.resource.resources_from_tape(tape).quantum_operations["S"]
        s_adjoint_optimized_qnode = qp.resource.resources_from_tape(
            tape_optimized
        ).quantum_operations["Adjoint(S)"]

        tape = qp.workflow.construct_tape(qnode)()
        assert len(tape.operations) == 8
        assert s_qnode == 5

        optimized_tape = qp.workflow.construct_tape(optimized_qnode)()
        assert len(optimized_tape.operations) == 5
        assert s_adjoint_optimized_qnode == 1

        assert qnode_res == optimized_qnode_res
        assert np.allclose(qp.matrix(optimized_qnode)(), qp.matrix(qnode)())

    def test_template_with_toffoli(self):
        """Test pattern matching algorithm for circuit optimization with a template having Toffoli gates."""

        def circuit():
            qp.Toffoli(wires=[0, 2, 4])
            qp.CZ(wires=[0, 2])
            qp.RY(0.1, wires=[1])
            qp.PauliZ(wires=[0])
            qp.CNOT(wires=[0, 2])
            qp.PauliZ(wires=[0])
            qp.CNOT(wires=[1, 4])
            qp.PauliY(wires=1)
            qp.PauliZ(wires=0)
            qp.CZ(wires=[0, 2])
            qp.Toffoli(wires=[0, 2, 4])
            return qp.expval(qp.PauliX(wires=0))

        with qp.queuing.AnnotatedQueue() as q_template:
            qp.Toffoli(wires=[0, 1, 2])
            qp.CNOT(wires=[0, 1])
            qp.Toffoli(wires=[0, 1, 2])
            qp.CNOT(wires=[0, 1])
            qp.CNOT(wires=[0, 2])

        template = qp.tape.QuantumScript.from_queue(q_template)
        dev = qp.device("default.qubit", wires=5)

        qnode = qp.QNode(circuit, dev)
        qnode_res = qnode()

        optimized_qfunc = pattern_matching_optimization(circuit, pattern_tapes=[template])
        optimized_qnode = qp.QNode(optimized_qfunc, dev)
        optimized_qnode_res = optimized_qnode()

        tape = qp.workflow.construct_tape(qnode)()
        tape_optimized = qp.workflow.construct_tape(optimized_qnode)()

        toffolis_qnode = qp.resource.resources_from_tape(tape).quantum_operations.get("Toffoli", 0)
        toffolis_optimized_qnode = qp.resource.resources_from_tape(
            tape_optimized
        ).quantum_operations.get("Toffoli", 0)

        tape = qp.workflow.construct_tape(qnode)()
        assert len(tape.operations) == 11
        assert toffolis_qnode == 2

        optimized_tape = qp.workflow.construct_tape(optimized_qnode)()
        assert len(optimized_tape.operations) == 10
        assert toffolis_optimized_qnode == 0

        assert qnode_res == optimized_qnode_res
        assert np.allclose(qp.matrix(optimized_qnode)(), qp.matrix(qnode)())

    def test_template_with_swap(self):
        """Test pattern matching algorithm for circuit optimization with a template having swap gates."""

        def circuit():
            qp.PauliZ(wires=1)
            qp.PauliZ(wires=3)
            qp.CNOT(wires=[2, 0])
            qp.SWAP(wires=[1, 3])
            qp.CZ(wires=[0, 2])
            qp.PauliX(wires=1)
            qp.PauliX(wires=3)
            qp.Toffoli(wires=[2, 0, 3])
            return qp.expval(qp.PauliX(wires=0))

        with qp.queuing.AnnotatedQueue() as q_template:
            qp.CNOT(wires=[0, 1])
            qp.CNOT(wires=[1, 0])
            qp.CNOT(wires=[0, 1])
            qp.SWAP(wires=[0, 1])

        template = qp.tape.QuantumScript.from_queue(q_template)
        dev = qp.device("default.qubit", wires=4)

        qnode = qp.QNode(circuit, dev)
        qnode_res = qnode()

        quantum_cost = {"SWAP": 10, "CNOT": 1}
        optimized_qfunc = pattern_matching_optimization(
            circuit, pattern_tapes=[template], custom_quantum_cost=quantum_cost
        )
        optimized_qnode = qp.QNode(optimized_qfunc, dev)
        optimized_qnode_res = optimized_qnode()

        tape = qp.workflow.construct_tape(qnode)()
        tape_optimized = qp.workflow.construct_tape(optimized_qnode)()

        gate_qnode = qp.resource.resources_from_tape(tape).quantum_operations
        swap_qnode = gate_qnode.get("SWAP", 0)
        cnot_qnode = gate_qnode.get("CNOT", 0)

        gate_qnode_optimized = qp.resource.resources_from_tape(tape_optimized).quantum_operations
        swap_optimized_qnode = gate_qnode_optimized.get("SWAP", 0)
        cnot_optimized_qnode = gate_qnode_optimized.get("CNOT", 0)

        tape = qp.workflow.construct_tape(qnode)()
        assert len(tape.operations) == 8
        assert swap_qnode == 1
        assert cnot_qnode == 1

        optimized_tape = qp.workflow.construct_tape(optimized_qnode)()
        assert len(optimized_tape.operations) == 10
        assert swap_optimized_qnode == 0
        assert cnot_optimized_qnode == 4

        assert qnode_res == optimized_qnode_res
        assert np.allclose(qp.matrix(optimized_qnode)(), qp.matrix(qnode)())

    def test_template_with_multiple_swap(self):
        """Test pattern matching algorithm for circuit optimization with a template having multiple swap gates."""

        def circuit():
            qp.PauliZ(wires=1)
            qp.PauliZ(wires=3)
            qp.CNOT(wires=[2, 0])
            qp.SWAP(wires=[1, 3])
            qp.SWAP(wires=[1, 3])
            qp.CZ(wires=[0, 2])
            qp.PauliX(wires=1)
            qp.PauliX(wires=3)
            qp.Toffoli(wires=[2, 0, 3])
            qp.SWAP(wires=[3, 1])
            qp.SWAP(wires=[1, 3])
            return qp.expval(qp.PauliX(wires=0))

        with qp.queuing.AnnotatedQueue() as q_template:
            qp.SWAP(wires=[0, 1])
            qp.SWAP(wires=[0, 1])

        template = qp.tape.QuantumScript.from_queue(q_template)
        dev = qp.device("default.qubit", wires=4)

        qnode = qp.QNode(circuit, dev)
        qnode_res = qnode()

        optimized_qfunc = pattern_matching_optimization(circuit, pattern_tapes=[template])
        optimized_qnode = qp.QNode(optimized_qfunc, dev)
        optimized_qnode_res = optimized_qnode()

        tape = qp.workflow.construct_tape(qnode)()
        tape_optimized = qp.workflow.construct_tape(optimized_qnode)()

        gate_qnode = qp.resource.resources_from_tape(tape).quantum_operations
        swap_qnode = gate_qnode.get("SWAP", 0)
        cnot_qnode = gate_qnode.get("CNOT", 0)

        gate_qnode_optimized = qp.resource.resources_from_tape(tape_optimized).quantum_operations
        swap_optimized_qnode = gate_qnode_optimized.get("SWAP", 0)
        cnot_optimized_qnode = gate_qnode_optimized.get("CNOT", 0)

        tape = qp.workflow.construct_tape(qnode)()
        assert len(tape.operations) == 11
        assert swap_qnode == 4
        assert cnot_qnode == 1

        optimized_tape = qp.workflow.construct_tape(optimized_qnode)()
        assert len(optimized_tape.operations) == 7
        assert swap_optimized_qnode == 0
        assert cnot_optimized_qnode == 1

        assert qnode_res == optimized_qnode_res
        assert np.allclose(qp.matrix(optimized_qnode)(), qp.matrix(qnode)())

    def test_template_with_multiple_control_swap(self):
        """Test pattern matching algorithm for circuit optimization with a template having multiple cswap gates."""

        def circuit():
            qp.PauliZ(wires=1)
            qp.PauliZ(wires=3)
            qp.CNOT(wires=[2, 0])
            qp.CSWAP(wires=[0, 1, 3])
            qp.CSWAP(wires=[0, 1, 3])
            qp.CZ(wires=[0, 2])
            qp.PauliX(wires=1)
            qp.PauliX(wires=3)
            qp.Toffoli(wires=[2, 0, 3])
            qp.CSWAP(wires=[0, 3, 1])
            qp.CSWAP(wires=[0, 1, 3])
            return qp.expval(qp.PauliX(wires=0))

        with qp.queuing.AnnotatedQueue() as q_template:
            qp.CSWAP(wires=[0, 1, 2])
            qp.CSWAP(wires=[0, 1, 2])

        template = qp.tape.QuantumScript.from_queue(q_template)
        dev = qp.device("default.qubit", wires=4)

        qnode = qp.QNode(circuit, dev)
        qnode_res = qnode()

        optimized_qfunc = pattern_matching_optimization(circuit, pattern_tapes=[template])
        optimized_qnode = qp.QNode(optimized_qfunc, dev)
        optimized_qnode_res = optimized_qnode()

        tape = qp.workflow.construct_tape(qnode)()
        tape_optimized = qp.workflow.construct_tape(optimized_qnode)()

        gate_qnode = qp.resource.resources_from_tape(tape).quantum_operations
        cswap_qnode = gate_qnode.get("CSWAP", 0)
        cnot_qnode = gate_qnode.get("CNOT", 0)

        gate_qnode_optimized = qp.resource.resources_from_tape(tape_optimized).quantum_operations
        cswap_optimized_qnode = gate_qnode_optimized.get("CSWAP", 0)
        cnot_optimized_qnode = gate_qnode_optimized.get("CNOT", 0)

        tape = qp.workflow.construct_tape(qnode)()
        assert len(tape.operations) == 11
        assert cswap_qnode == 4
        assert cnot_qnode == 1

        optimized_tape = qp.workflow.construct_tape(optimized_qnode)()
        assert len(optimized_tape.operations) == 7
        assert cswap_optimized_qnode == 0
        assert cnot_optimized_qnode == 1

        assert qnode_res == optimized_qnode_res
        assert np.allclose(qp.matrix(optimized_qnode)(), qp.matrix(qnode)())

    def test_parametrized_pattern_matching(self):
        """Test pattern matching algorithm for circuit optimization with parameters."""

        def circuit(x, y):
            qp.Toffoli(wires=[3, 4, 0])
            qp.RZ(x, wires=[0])
            qp.RZ(-x, wires=[0])
            qp.RZ(-x, wires=[1])
            qp.CNOT(wires=[1, 4])
            qp.RZ(x, wires=[1])
            qp.CNOT(wires=[2, 1])
            qp.Hadamard(wires=3)
            qp.PauliZ(wires=1)
            qp.RX(y, wires=[3])
            qp.CNOT(wires=[2, 3])
            qp.RX(-y, wires=[3])
            qp.Toffoli(wires=[2, 3, 0])
            qp.CNOT(wires=[1, 4])
            return qp.expval(qp.PauliX(wires=0))

        with qp.queuing.AnnotatedQueue() as q_template_rz:
            qp.RZ(0.1, wires=[0])
            qp.RZ(-0.1, wires=[0])

        template_rz = qp.tape.QuantumScript.from_queue(q_template_rz)
        with qp.queuing.AnnotatedQueue() as q_template_rx:
            qp.RX(0.2, wires=[0])
            qp.RX(-0.2, wires=[0])

        template_rx = qp.tape.QuantumScript.from_queue(q_template_rx)
        dev = qp.device("default.qubit", wires=5)

        qnode = qp.QNode(circuit, dev)
        qnode_res = qnode(0.1, 0.2)

        optimized_qfunc = pattern_matching_optimization(
            circuit, pattern_tapes=[template_rx, template_rz]
        )
        optimized_qnode = qp.QNode(optimized_qfunc, dev)
        optimized_qnode_res = optimized_qnode(0.1, 0.2)

        tape = qp.workflow.construct_tape(qnode)(0.1, 0.2)
        tape_optimized = qp.workflow.construct_tape(optimized_qnode)(0.1, 0.2)

        resources_qnode = qp.resource.resources_from_tape(tape).quantum_operations
        resources_optimized_qnode = qp.resource.resources_from_tape(
            tape_optimized
        ).quantum_operations

        rx_qnode = resources_qnode.get("RX", 0)
        rx_optimized_qnode = resources_optimized_qnode.get("RX", 0)

        rz_qnode = resources_qnode.get("RZ", 0)
        rz_optimized_qnode = resources_optimized_qnode.get("RZ", 0)

        tape = qp.workflow.construct_tape(qnode)(0.1, 0.2)
        assert len(tape.operations) == 14
        assert rx_qnode == 2
        assert rz_qnode == 4

        optimized_tape = qp.workflow.construct_tape(optimized_qnode)(0.1, 0.2)
        assert len(optimized_tape.operations) == 8
        assert rx_optimized_qnode == 0
        assert rz_optimized_qnode == 0

        assert qnode_res == optimized_qnode_res
        assert np.allclose(qp.matrix(optimized_qnode)(0.1, 0.2), qp.matrix(qnode)(0.1, 0.2))

    def test_multiple_patterns(self):
        """Test pattern matching algorithm for circuit optimization with three different templates."""

        def circuit():
            qp.CNOT(wires=[0, 1])
            qp.PauliZ(wires=0)
            qp.CNOT(wires=[0, 1])
            qp.PauliZ(wires=0)
            qp.PauliX(wires=1)
            qp.CNOT(wires=[0, 1])
            qp.PauliX(wires=1)
            return qp.expval(qp.PauliX(wires=0))

        with qp.queuing.AnnotatedQueue() as q_template_cnot:
            qp.CNOT(wires=[0, 1])
            qp.CNOT(wires=[0, 1])

        template_cnot = qp.tape.QuantumScript.from_queue(q_template_cnot)
        with qp.queuing.AnnotatedQueue() as q_template_x:
            qp.PauliX(wires=[0])
            qp.PauliX(wires=[0])

        template_x = qp.tape.QuantumScript.from_queue(q_template_x)
        with qp.queuing.AnnotatedQueue() as q_template_z:
            qp.PauliZ(wires=[0])
            qp.PauliZ(wires=[0])

        template_z = qp.tape.QuantumScript.from_queue(q_template_z)
        dev = qp.device("default.qubit", wires=5)

        qnode = qp.QNode(circuit, dev)
        qnode_res = qnode()

        optimized_qfunc = pattern_matching_optimization(
            circuit, pattern_tapes=[template_x, template_z, template_cnot]
        )
        optimized_qnode = qp.QNode(optimized_qfunc, dev)
        optimized_qnode_res = optimized_qnode()

        tape = qp.workflow.construct_tape(qnode)()
        tape_optimized = qp.workflow.construct_tape(optimized_qnode)()

        cnots_qnode = qp.resource.resources_from_tape(tape).quantum_operations["CNOT"]
        cnots_optimized_qnode = qp.resource.resources_from_tape(tape_optimized).quantum_operations[
            "CNOT"
        ]

        tape = qp.workflow.construct_tape(qnode)()
        assert len(tape.operations) == 7
        assert cnots_qnode == 3

        optimized_tape = qp.workflow.construct_tape(optimized_qnode)()
        assert len(optimized_tape.operations) == 1
        assert cnots_optimized_qnode == 1

        assert qnode_res == optimized_qnode_res
        assert np.allclose(qp.matrix(optimized_qnode)(), qp.matrix(qnode)())

    def test_mod_5_4_pattern_matching(self):
        """Test pattern matching algorithm for mod_5_4 with a CNOTs template."""

        def mod_5_4():
            qp.PauliX(wires=4)
            qp.Hadamard(wires=4)
            qp.CNOT(wires=[3, 4])
            qp.CNOT(wires=[0, 4])
            qp.T(wires=4)
            qp.CNOT(wires=[3, 4])
            qp.adjoint(qp.T)(wires=4)
            qp.CNOT(wires=[0, 4])
            qp.CNOT(wires=[0, 3])
            qp.adjoint(qp.T)(wires=3)
            qp.CNOT(wires=[0, 3])
            qp.CNOT(wires=[3, 4])
            qp.CNOT(wires=[2, 4])
            qp.adjoint(qp.T)(wires=4)
            qp.CNOT(wires=[3, 4])
            qp.T(wires=4)
            qp.CNOT(wires=[2, 4])
            qp.CNOT(wires=[2, 3])
            qp.T(wires=3)
            qp.CNOT(wires=[2, 3])
            qp.Hadamard(wires=4)
            qp.CNOT(wires=[3, 4])
            qp.Hadamard(wires=4)
            qp.CNOT(wires=[2, 4])
            qp.adjoint(qp.T)(wires=4)
            qp.CNOT(wires=[1, 4])
            qp.T(wires=4)
            qp.CNOT(wires=[2, 4])
            qp.adjoint(qp.T)(wires=4)
            qp.CNOT(wires=[1, 4])
            qp.T(wires=4)
            qp.CNOT(wires=[1, 2])
            qp.adjoint(qp.T)(wires=2)
            qp.CNOT(wires=[1, 2])
            qp.Hadamard(wires=4)
            qp.CNOT(wires=[2, 4])
            qp.Hadamard(wires=4)
            qp.CNOT(wires=[1, 4])
            qp.T(wires=4)
            qp.CNOT(wires=[0, 4])
            qp.adjoint(qp.T)(wires=4)
            qp.CNOT(wires=[1, 4])
            qp.T(wires=4)
            qp.CNOT(wires=[0, 4])
            qp.adjoint(qp.T)(wires=4)
            qp.CNOT(wires=[0, 1])
            qp.T(wires=1)
            qp.CNOT(wires=[0, 1])
            qp.Hadamard(wires=4)
            qp.CNOT(wires=[1, 4])
            qp.CNOT(wires=[0, 4])
            return qp.expval(qp.PauliX(wires=0))

        with qp.queuing.AnnotatedQueue() as q_template:
            qp.CNOT(wires=[1, 2])
            qp.CNOT(wires=[0, 1])
            qp.CNOT(wires=[1, 2])
            qp.CNOT(wires=[0, 1])
            qp.CNOT(wires=[0, 2])

        template = qp.tape.QuantumScript.from_queue(q_template)
        dev = qp.device("default.qubit", wires=5)

        qnode = qp.QNode(mod_5_4, dev)
        qnode_res = qnode()

        optimized_qfunc = pattern_matching_optimization(mod_5_4, pattern_tapes=[template])
        optimized_qnode = qp.QNode(optimized_qfunc, dev)
        optimized_qnode_res = optimized_qnode()

        tape = qp.workflow.construct_tape(qnode)()
        tape_optimized = qp.workflow.construct_tape(optimized_qnode)()

        cnots_qnode = qp.resource.resources_from_tape(tape).quantum_operations["CNOT"]
        cnots_optimized_qnode = qp.resource.resources_from_tape(tape_optimized).quantum_operations[
            "CNOT"
        ]

        tape = qp.workflow.construct_tape(qnode)()
        assert len(tape.operations) == 51
        assert cnots_qnode == 28

        optimized_tape = qp.workflow.construct_tape(optimized_qnode)()
        assert len(optimized_tape.operations) == 49
        assert cnots_optimized_qnode == 26

        assert qnode_res == optimized_qnode_res
        assert np.allclose(qp.matrix(optimized_qnode)(), qp.matrix(qnode)())

    @pytest.mark.slow
    def test_vbe_adder_3_pattern_matching(self):
        """Test pattern matching algorithm for vbe_adder_3 with a CNOTs template."""

        def vbe_adder_3():
            qp.T(wires=7)
            qp.T(wires=8)
            qp.Hadamard(wires=3)
            qp.CNOT(wires=[2, 3])
            qp.adjoint(qp.T)(wires=3)
            qp.CNOT(wires=[1, 3])
            qp.CNOT(wires=[2, 3])
            qp.adjoint(qp.T)(wires=3)
            qp.CNOT(wires=[1, 3])
            qp.CNOT(wires=[1, 2])
            qp.CNOT(wires=[2, 3])
            qp.CNOT(wires=[0, 3])
            qp.T(wires=3)
            qp.CNOT(wires=[2, 3])
            qp.adjoint(qp.T)(wires=3)
            qp.CNOT(wires=[0, 3])
            qp.S(wires=3)
            qp.Hadamard(wires=3)
            qp.Hadamard(wires=6)
            qp.CNOT(wires=[5, 6])
            qp.adjoint(qp.T)(wires=6)
            qp.CNOT(wires=[4, 6])
            qp.CNOT(wires=[5, 6])
            qp.adjoint(qp.T)(wires=6)
            qp.CNOT(wires=[4, 6])
            qp.CNOT(wires=[4, 5])
            qp.CNOT(wires=[4, 6])
            qp.CNOT(wires=[3, 6])
            qp.T(wires=6)
            qp.CNOT(wires=[5, 6])
            qp.adjoint(qp.T)(wires=6)
            qp.CNOT(wires=[3, 6])
            qp.S(wires=6)
            qp.Hadamard(wires=6)
            qp.T(wires=6)
            qp.Hadamard(wires=9)
            qp.CNOT(wires=[8, 9])
            qp.adjoint(qp.T)(wires=9)
            qp.CNOT(wires=[7, 9])
            qp.CNOT(wires=[8, 9])
            qp.adjoint(qp.T)(wires=9)
            qp.CNOT(wires=[7, 9])
            qp.CNOT(wires=[7, 8])
            qp.CNOT(wires=[8, 9])
            qp.CNOT(wires=[6, 9])
            qp.T(wires=9)
            qp.CNOT(wires=[8, 9])
            qp.adjoint(qp.T)(wires=9)
            qp.CNOT(wires=[6, 9])
            qp.T(wires=9)
            qp.CNOT(wires=[6, 8])
            qp.adjoint(qp.T)(wires=8)
            qp.Hadamard(wires=9)
            qp.Hadamard(wires=6)
            qp.adjoint(qp.T)(wires=6)
            qp.CNOT(wires=[5, 6])
            qp.CNOT(wires=[3, 6])
            qp.adjoint(qp.T)(wires=6)
            qp.CNOT(wires=[5, 6])
            qp.T(wires=6)
            qp.CNOT(wires=[3, 6])
            qp.CNOT(wires=[4, 5])
            qp.CNOT(wires=[5, 6])
            qp.T(wires=6)
            qp.CNOT(wires=[4, 6])
            qp.CNOT(wires=[5, 6])
            qp.T(wires=6)
            qp.CNOT(wires=[4, 6])
            qp.CNOT(wires=[3, 5])
            qp.CNOT(wires=[4, 5])
            qp.Hadamard(wires=6)
            qp.Hadamard(wires=3)
            qp.adjoint(qp.S)(wires=3)
            qp.CNOT(wires=[2, 3])
            qp.CNOT(wires=[0, 3])
            qp.adjoint(qp.T)(wires=3)
            qp.CNOT(wires=[2, 3])
            qp.T(wires=3)
            qp.CNOT(wires=[0, 3])
            qp.CNOT(wires=[1, 2])
            qp.CNOT(wires=[2, 3])
            qp.T(wires=3)
            qp.CNOT(wires=[1, 3])
            qp.CNOT(wires=[2, 3])
            qp.T(wires=3)
            qp.CNOT(wires=[1, 3])
            qp.CNOT(wires=[0, 2])
            qp.CNOT(wires=[1, 2])
            qp.Hadamard(wires=3)
            return qp.expval(qp.PauliX(wires=0))

        with qp.queuing.AnnotatedQueue() as q_template:
            qp.CNOT(wires=[1, 2])
            qp.CNOT(wires=[0, 1])
            qp.CNOT(wires=[1, 2])
            qp.CNOT(wires=[0, 1])
            qp.CNOT(wires=[0, 2])

        template = qp.tape.QuantumScript.from_queue(q_template)
        dev = qp.device("default.qubit", wires=10)

        qnode = qp.QNode(vbe_adder_3, dev)
        qnode_res = qnode()

        optimized_qfunc = pattern_matching_optimization(vbe_adder_3, pattern_tapes=[template])
        optimized_qnode = qp.QNode(optimized_qfunc, dev)
        optimized_qnode_res = optimized_qnode()

        tape = qp.workflow.construct_tape(qnode)()
        tape_optimized = qp.workflow.construct_tape(optimized_qnode)()

        cnots_qnode = qp.resource.resources_from_tape(tape).quantum_operations["CNOT"]
        cnots_optimized_qnode = qp.resource.resources_from_tape(tape_optimized).quantum_operations[
            "CNOT"
        ]

        tape = qp.workflow.construct_tape(qnode)()
        assert len(tape.operations) == 89
        assert cnots_qnode == 50

        optimized_tape = qp.workflow.construct_tape(optimized_qnode)()
        assert len(optimized_tape.operations) == 84
        assert cnots_optimized_qnode == 45

        assert qnode_res == optimized_qnode_res
        assert np.allclose(qp.matrix(optimized_qnode)(), qp.matrix(qnode)())

    def test_transform_tape(self):
        """Test that the transform works as expected with a tape."""

        operations = [
            qp.S(0),
            qp.Z(0),
            qp.S(1),
            qp.CZ([0, 1]),
            qp.S(1),
            qp.S(2),
            qp.CZ([1, 2]),
            qp.S(2),
        ]
        measurement = [qp.expval(qp.X(0))]
        tape = qp.tape.QuantumScript(operations, measurement)

        pattern = qp.tape.QuantumScript([qp.S(0), qp.S(0), qp.Z(0)])

        batch, postprocessing_fn = qp.transforms.pattern_matching_optimization(
            tape, pattern_tapes=[pattern]
        )

        dev = qp.device("default.qubit")
        result = dev.execute(batch)

        assert batch[0].measurements == measurement
        assert batch[0].operations == [
            qp.adjoint(qp.S(0)),
            qp.Z(1),
            qp.Z(2),
            qp.CZ([0, 1]),
            qp.CZ([1, 2]),
        ]

        assert np.allclose(result, 0.0)

        # pattern_matching_optimization returns a null postprocessing function
        assert postprocessing_fn(result) == result[0]

    def test_wrong_pattern_type(self):
        """Test that we cannot give a quantum function as pattern."""

        def circuit():
            qp.Toffoli(wires=[3, 4, 0])
            qp.CNOT(wires=[1, 4])
            qp.CNOT(wires=[2, 1])
            qp.Hadamard(wires=3)
            qp.PauliZ(wires=1)
            qp.CNOT(wires=[2, 3])
            qp.Toffoli(wires=[2, 3, 0])
            qp.CNOT(wires=[1, 4])
            return qp.expval(qp.PauliX(wires=0))

        def template():
            qp.CNOT(wires=[1, 2])
            qp.CNOT(wires=[0, 1])
            qp.CNOT(wires=[1, 2])
            qp.CNOT(wires=[0, 1])
            qp.CNOT(wires=[0, 2])

        dev = qp.device("default.qubit", wires=10)

        with pytest.raises(QuantumFunctionError, match="The pattern is not a valid quantum tape."):
            optimized_qfunc = pattern_matching_optimization(circuit, pattern_tapes=[template])
            optimized_qnode = qp.QNode(optimized_qfunc, dev)
            optimized_qnode()

    def test_not_identity(self):
        """Test that we cannot give a pattern that does not implement the identity as argument."""

        def circuit():
            qp.Toffoli(wires=[3, 4, 0])
            qp.CNOT(wires=[1, 4])
            qp.CNOT(wires=[2, 1])
            qp.Hadamard(wires=3)
            qp.PauliZ(wires=1)
            qp.CNOT(wires=[2, 3])
            qp.Toffoli(wires=[2, 3, 0])
            qp.CNOT(wires=[1, 4])
            return qp.expval(qp.PauliX(wires=0))

        with qp.queuing.AnnotatedQueue() as q_template:
            qp.CNOT(wires=[1, 2])

        template = qp.tape.QuantumScript.from_queue(q_template)
        dev = qp.device("default.qubit", wires=10)

        with pytest.raises(
            QuantumFunctionError,
            match="Pattern is not valid, it does not implement identity.",
        ):
            optimized_qfunc = pattern_matching_optimization(circuit, pattern_tapes=[template])
            optimized_qnode = qp.QNode(optimized_qfunc, dev)
            optimized_qnode()

    def test_less_qubit_circuit(self):
        """Test that we cannot have less qubit in the circuit than in the pattern."""

        def circuit():
            qp.PauliX(wires=0)
            return qp.expval(qp.PauliX(wires=0))

        with qp.queuing.AnnotatedQueue() as q_template:
            qp.CNOT(wires=[0, 1])
            qp.CNOT(wires=[0, 1])

        template = qp.tape.QuantumScript.from_queue(q_template)
        dev = qp.device("default.qubit", wires=1)

        with pytest.raises(QuantumFunctionError, match="Circuit has less qubits than the pattern."):
            optimized_qfunc = pattern_matching_optimization(circuit, pattern_tapes=[template])
            optimized_qnode = qp.QNode(optimized_qfunc, dev)
            optimized_qnode()

    def test_pattern_no_measurements(self):
        """Test that pattern cannot contain measurements."""

        def circuit():
            qp.Toffoli(wires=[3, 4, 0])
            qp.CNOT(wires=[1, 4])
            qp.CNOT(wires=[2, 1])
            qp.Hadamard(wires=3)
            qp.PauliZ(wires=1)
            qp.CNOT(wires=[2, 3])
            qp.Toffoli(wires=[2, 3, 0])
            qp.CNOT(wires=[1, 4])
            return qp.expval(qp.PauliX(wires=0))

        with qp.queuing.AnnotatedQueue() as q_template:
            qp.CNOT(wires=[1, 2])
            qp.CNOT(wires=[0, 1])
            qp.CNOT(wires=[1, 2])
            qp.CNOT(wires=[0, 1])
            qp.CNOT(wires=[0, 2])
            qp.expval(qp.PauliX(wires=0))

        template = qp.tape.QuantumScript.from_queue(q_template)
        dev = qp.device("default.qubit", wires=10)

        with pytest.raises(QuantumFunctionError, match="The pattern contains measurements."):
            optimized_qfunc = pattern_matching_optimization(circuit, pattern_tapes=[template])
            optimized_qnode = qp.QNode(optimized_qfunc, dev)
            optimized_qnode()


class TestPatternMatching:
    """Pattern matching tests."""

    def test_pattern_matching_paper_example(self):
        """Test results of the pattern matching for the paper example."""

        def circuit():
            qp.CNOT(wires=[6, 7])
            qp.CNOT(wires=[7, 5])
            qp.CNOT(wires=[6, 7])
            qp.Toffoli(wires=[7, 6, 5])
            qp.CNOT(wires=[6, 7])
            qp.CNOT(wires=[1, 4])
            qp.CNOT(wires=[6, 3])
            qp.CNOT(wires=[3, 4])
            qp.CNOT(wires=[4, 5])
            qp.CNOT(wires=[0, 5])
            qp.PauliZ(wires=3)
            qp.PauliX(wires=4)
            qp.CNOT(wires=[4, 3])
            qp.CNOT(wires=[3, 1])
            qp.PauliX(wires=4)
            qp.CNOT(wires=[1, 2])
            qp.CNOT(wires=[3, 1])
            qp.CNOT(wires=[3, 5])
            qp.CNOT(wires=[3, 6])
            qp.PauliX(wires=3)
            qp.CNOT(wires=[4, 5])
            return qp.expval(qp.PauliX(wires=0))

        with qp.queuing.AnnotatedQueue() as q_pattern:
            qp.CNOT(wires=[3, 0])
            qp.PauliX(wires=4)
            qp.PauliZ(wires=0)
            qp.CNOT(wires=[4, 2])
            qp.CNOT(wires=[0, 1])
            qp.CNOT(wires=[3, 4])
            qp.CNOT(wires=[1, 2])
            qp.PauliX(wires=1)
            qp.CNOT(wires=[1, 0])
            qp.PauliX(wires=1)
            qp.CNOT(wires=[1, 2])
            qp.CNOT(wires=[0, 3])

        pattern = qp.tape.QuantumScript.from_queue(q_pattern)
        circuit_dag = commutation_dag(circuit)()
        pattern_dag = commutation_dag(pattern)

        wires, target_wires, control_wires = _update_qubits(circuit_dag, [0, 5, 1, 2, 4])

        forward = ForwardMatch(
            circuit_dag,
            pattern_dag,
            6,
            0,
            wires,
            target_wires,
            control_wires,
        )
        forward.run_forward_match()

        forward_match = forward.match
        forward_match.sort()

        forward_match_expected = [
            [0, 6],
            [2, 10],
            [4, 7],
            [6, 8],
            [7, 11],
            [8, 12],
            [9, 14],
            [10, 20],
            [11, 18],
        ]

        assert forward_match_expected == forward_match
        qubits = [0, 5, 1, 2, 4]

        backward = BackwardMatch(
            circuit_dag,
            pattern_dag,
            qubits,
            forward.match,
            forward.circuit_matched_with,
            forward.circuit_blocked,
            forward.pattern_matched_with,
            6,
            0,
            wires,
            control_wires,
            target_wires,
        )
        backward.run_backward_match()

        # Figure 5 in the paper
        backward_match_1 = backward.match_final[0].match
        backward_match_qubit_1 = backward.match_final[0].qubit[0]
        backward_match_1.sort()

        # Figure 6 in the paper
        backward_match_2 = backward.match_final[1].match
        backward_match_qubit_2 = backward.match_final[0].qubit[0]
        backward_match_2.sort()

        backward_match_1_expected = [
            [0, 6],
            [2, 10],
            [4, 7],
            [5, 4],
            [6, 8],
            [7, 11],
            [8, 12],
            [9, 14],
            [10, 20],
            [11, 18],
        ]
        backward_match_2_expected = [
            [0, 6],
            [2, 10],
            [3, 1],
            [4, 7],
            [5, 2],
            [6, 8],
            [7, 11],
            [8, 12],
            [9, 14],
            [10, 20],
        ]

        assert backward_match_1_expected == backward_match_1
        assert backward_match_2_expected == backward_match_2
        assert qubits == backward_match_qubit_1 == backward_match_qubit_2

    def test_forward_diamond_pattern(self):
        """Test for a pattern with a diamond shape graph."""

        def circuit():
            qp.CNOT(wires=[1, 2])
            qp.CNOT(wires=[0, 3])
            qp.CNOT(wires=[0, 3])
            qp.CNOT(wires=[2, 1])
            qp.CNOT(wires=[1, 3])
            qp.PauliX(wires=2)
            qp.PauliX(wires=0)
            return qp.expval(qp.PauliX(wires=0))

        with qp.queuing.AnnotatedQueue() as q_pattern:
            qp.CNOT(wires=[1, 0])
            qp.CNOT(wires=[0, 1])
            qp.CNOT(wires=[0, 1])
            qp.PauliX(wires=[0])

        pattern = qp.tape.QuantumScript.from_queue(q_pattern)
        circuit_dag = commutation_dag(circuit)()
        pattern_dag = commutation_dag(pattern)

        max_matches = pattern_matching(circuit_dag, pattern_dag)
        expected_longest_match = [[1, 1], [2, 2], [3, 6]]

        assert expected_longest_match == max_matches[0].match

    def test_forward_diamond_pattern_and_circuit(self):
        """Test for a pattern and circuit with a diamond shape graph."""

        def circuit():
            qp.CNOT(wires=[0, 2])
            qp.S(wires=[1])
            qp.Hadamard(wires=3)
            qp.CNOT(wires=[0, 3])
            qp.S(wires=1)
            qp.Hadamard(wires=2)
            qp.Hadamard(wires=0)
            qp.CNOT(wires=[1, 2])
            qp.Hadamard(wires=3)
            qp.CNOT(wires=[0, 2])
            qp.CNOT(wires=[1, 3])
            qp.S(wires=0)
            qp.S(wires=2)
            qp.Hadamard(wires=3)
            return qp.expval(qp.PauliX(wires=0))

        with qp.queuing.AnnotatedQueue() as q_pattern:
            qp.S(wires=0)
            qp.Hadamard(wires=0)
            qp.Hadamard(wires=1)
            qp.T(wires=1)
            qp.T(wires=1)
            qp.CNOT(wires=[0, 1])

        pattern = qp.tape.QuantumScript.from_queue(q_pattern)
        circuit_dag = commutation_dag(circuit)()
        pattern_dag = commutation_dag(pattern)

        max_matches = [x.match for x in pattern_matching(circuit_dag, pattern_dag)]
        assert [[1, 6], [5, 9]] in max_matches
