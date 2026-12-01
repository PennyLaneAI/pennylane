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
"""Unit tests for the track transform"""

from functools import partial

import pytest

import pennylane as qp
from pennylane import numpy as pnp
from pennylane.core.shots import Shots
from pennylane.resource import CircuitSpecs, SpecsResources

catalyst = pytest.importorskip("catalyst")

pytestmark = pytest.mark.catalyst


class TestTrack:
    """Test qp.track()"""

    @pytest.fixture
    def circuit(self):
        """Fixture for a qjit'd circuit."""

        @qp.qjit
        @qp.qnode(qp.device("null.qubit", wires=2))
        def circuit(x, y):
            qp.RX(x, wires=0)
            qp.RY(y, wires=1)
            qp.CNOT(wires=[0, 1])
            return qp.probs()

        return circuit

    def test_results_and_specs(self, circuit):
        """Test that track returns both the execution result and the circuit specs."""

        results, specs = qp.track(circuit)(0.1, 0.2)

        assert results.shape == (4,)
        assert specs == CircuitSpecs(
            device_name="null.qubit",
            num_device_wires=2,
            shots=Shots(None),
            level="device",
            resources=SpecsResources(
                counts={"RX": 1, "RY": 1, "CNOT": 1},
                measurement_processes={"probs(all wires)": 1},
                num_wires=2,
                circuit_depth=2,
            ),
        )

    @pytest.mark.usefixtures("enable_and_disable_capture")
    def test_with_and_without_capture(self):
        """Test track with program capture enabled and disabled."""

        @qp.qjit(capture="global")
        @qp.qnode(qp.device("null.qubit", wires=2))
        def circuit(x):
            qp.RX(x, wires=0)
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0))

        results, specs = qp.track(circuit)(0.1)

        assert results.shape == ()
        assert specs.resources.quantum_operations == {"RX": 1, "CNOT": 1}

    def test_with_catalyst_passes_and_capture(self):
        """Test that track counts resources after a pipeline of Catalyst passes is applied to a
        program-captured workflow."""

        pipeline = qp.CompilePipeline(
            catalyst.passes.cancel_inverses, catalyst.passes.merge_rotations
        )

        @qp.qjit(capture=True)
        @pipeline
        @qp.qnode(qp.device("null.qubit", wires=2))
        def circuit(x):
            qp.Hadamard(wires=0)
            qp.Hadamard(wires=0)
            qp.RX(x, wires=0)
            qp.RX(x, wires=0)
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0))

        results, specs = qp.track(circuit)(0.5)

        assert results.shape == ()
        assert specs.resources.quantum_operations == {"RX": 1, "CNOT": 1}
        assert specs.resources.circuit_depth == 2

    def test_pbc_pipeline(self):
        """Test that track counts device-level resources after a Clifford+T → PPR → PPM
        compilation pipeline, including H/T from lowered magic-state fabrication."""

        @qp.qjit(capture=True)
        @qp.transforms.ppr_to_ppm
        @qp.transforms.to_ppr
        @qp.decompose(gate_set=qp.gate_sets.CLIFFORD_T)
        @qp.qnode(qp.device("null.qubit", wires=3))
        def qfunc():
            qp.Toffoli([0, 1, 2])
            qp.Hadamard(0)
            qp.Hadamard(0)
            return qp.expval(qp.Z(0))

        _, specs = qp.track(qfunc)()

        assert specs.level == "device"
        assert specs.resources == SpecsResources(
            counts={
                "T": 7,
                "Hadamard": 7,
                "PauliMeasure-w2": 31,
                "PauliMeasure-w3": 6,
                "PauliRot-pi-w1": 12,
                "PauliMeasure-w1": 37,
                "PauliRot-pi-w2": 6,
                "GlobalPhase": 17,
            },
            measurement_processes={"expval(PauliZ)": 1},
            num_wires=4,
            circuit_depth=40,
        )

    def test_partial(self, circuit):
        """Test track for a partial-wrapped Catalyst jitted QNode."""

        results, specs = qp.track(partial(circuit, 0.1))(0.2)

        assert results.shape == (4,)
        assert specs.resources.counts == {"RX": 1, "RY": 1, "CNOT": 1}

    def test_device_level_number(self, circuit):
        """Test that the device level number is equivalent to level='device'."""

        # The circuit has no user transforms, so the device level is 1
        results, specs = qp.track(circuit, level=1)(0.1, 0.2)
        expected_results, expected_specs = qp.track(circuit, level="device")(0.1, 0.2)

        assert qp.math.allclose(results, expected_results)
        assert specs == expected_specs

    @pytest.mark.parametrize("level", [slice(0, None), slice(0, 1)])
    def test_levels_equivalent_to_device(self, circuit, level):
        """Test that a slice that selects all the transforms including the device preprocessing
        is the same as level='device'."""

        results, specs = qp.track(circuit, level=level)(0.1, 0.2)
        expected_results, expected_specs = qp.track(circuit, level="device")(0.1, 0.2)

        assert qp.math.allclose(results, expected_results)
        assert specs == expected_specs

    @pytest.mark.parametrize(
        "level",
        [
            0,
            "top",
            "user",
            "all",
            [0],
            ["device"],
            [1],
            ("device",),
            ["user"],
            (0, 1),
            slice(0, 0),
            slice(1, None),
        ],
    )
    def test_unsupported_level(self, circuit, level):
        """Test that a helpful error message is raised for levels other than 'device'."""

        with pytest.raises(NotImplementedError, match="qp.track only supports level='device'"):
            qp.track(circuit, level=level)(0.1, 0.2)

    @pytest.mark.parametrize("level", [None, 0.5, [], ["typo"], slice(-1, None)])
    def test_invalid_level(self, circuit, level):
        """Test that invalid levels are rejected, even if they are of an unsupported type such as
        a Sequence or a slice."""

        with pytest.raises(ValueError, match="Invalid level|Marker name 'typo' not found"):
            qp.track(circuit, level=level)(0.1, 0.2)

    def test_error_with_non_qjit(self):
        """Test that a helpful error message is raised if the input is not QJIT'd."""

        @qp.qnode(qp.device("null.qubit", wires=1))
        def circuit():
            qp.Hadamard(0)
            return qp.expval(qp.PauliZ(0))

        with pytest.raises(ValueError, match="qp.track can only be applied to a qjit'd QNode"):
            qp.track(circuit)()


class TestDeviceLevelResources:
    """Test the resources tracked by qp.track() at the device level"""

    def test_with_passes(self):
        """Test that device-level tracking counts resources *after* all passes are applied"""

        dev = qp.device("lightning.qubit", wires=2)

        @qp.qjit
        @qp.transforms.merge_rotations
        @qp.transforms.cancel_inverses
        @qp.qnode(dev)
        def circuit():
            qp.Hadamard(wires=0)
            qp.Hadamard(wires=0)
            qp.CNOT(wires=[0, 1])
            qp.CNOT(wires=[0, 1])
            qp.RX(1.2, wires=0)
            qp.RX(1.2, wires=0)
            return qp.expval(qp.PauliZ(0))

        _, specs = qp.track(circuit)()

        assert specs.resources.total_quantum_operations == 1
        assert specs.resources.quantum_operations == {"RX": 1}

    def test_simple(self):
        """Test a simple case of qp.track()"""

        dev = qp.device("lightning.qubit", wires=1)

        @qp.qnode(dev)
        def circuit():
            qp.Hadamard(wires=0)
            return qp.expval(qp.PauliZ(0))

        _, specs = qp.track(qp.qjit(circuit))()

        assert specs == CircuitSpecs(
            device_name="lightning.qubit",
            num_device_wires=1,
            shots=Shots(None),
            level="device",
            resources=SpecsResources(
                counts={"Hadamard": 1},
                measurement_processes={"expval(PauliZ)": 1},
                num_wires=1,
                circuit_depth=1,
            ),
        )

    def test_complex(self):
        """Test a complex case of qp.track()"""

        dev = qp.device("lightning.qubit", wires=4)
        U = 1 / pnp.sqrt(2) * pnp.array([[1, 1], [1, -1]], dtype=pnp.complex128)

        @qp.qjit
        @qp.qnode(dev)
        def circuit():
            qp.PauliX(0)
            qp.adjoint(qp.T)(0)
            qp.ctrl(op=qp.S, control=[1], control_values=[1])(0)
            qp.ctrl(op=qp.S, control=[1, 2], control_values=[1, 0])(0)
            qp.ctrl(op=qp.adjoint(qp.Y), control=[2], control_values=[1])(0)
            qp.CNOT([0, 1])

            qp.QubitUnitary(U, wires=0)
            qp.adjoint(qp.QubitUnitary(U, wires=0))

            return qp.probs()

        _, specs = qp.track(circuit)()

        assert specs == CircuitSpecs(
            device_name="lightning.qubit",
            num_device_wires=4,
            shots=Shots(None),
            level="device",
            resources=SpecsResources(
                counts={
                    "PauliX": 1,
                    "Adjoint(T)": 1,
                    "C(S)": 1,
                    "2C(S)": 1,
                    "C(PauliY)": 1,
                    "CNOT": 1,
                    "QubitUnitary": 1,
                    "Adjoint(QubitUnitary)": 1,
                },
                measurement_processes={"probs(all wires)": 1},
                num_wires=4,
                circuit_depth=8,
            ),
        )

    def test_paulirot_and_measure(self):
        """Test that PauliRot and PauliMeasure are tracked at the device level."""

        dev = qp.device("null.qubit", wires=2)

        @qp.qjit
        @qp.qnode(dev)
        def circuit():
            qp.PauliRot(0.42, pauli_word="Y", wires=0)  # arbitrary angle
            qp.PauliRot(pnp.pi / 2, pauli_word="YZ", wires=[0, 1])  # pi/2 angle
            qp.PauliRot(2 * pnp.pi, pauli_word="X", wires=0)  # identity
            qp.pauli_measure("X", wires=0)
            return qp.probs()

        _, specs = qp.track(circuit)()

        assert specs.resources.total_quantum_operations == 4
        assert specs.resources.quantum_operations == {
            "PauliRot-pi/2-w2": 1,
            "PauliRot-identity-w1": 1,
            "PauliRot-Phi-w1": 1,
            "PauliMeasure-w1": 1,
        }

    def test_measurements_simple(self):
        """Test that measurements are tracked correctly at device level."""

        @qp.set_shots(1)
        @qp.qnode(qp.device("null.qubit", wires=3))
        def circuit():
            return (
                qp.expval(qp.PauliX(0)),
                qp.expval(qp.PauliZ(0)),
                qp.expval(qp.PauliZ(1)),
                qp.probs(),
                qp.probs(wires=[0]),
                qp.sample(),
                qp.counts(),
                qp.counts(wires=[1]),
            )

        _, specs = qp.track(qp.qjit(circuit))()

        expected_measurements = {
            "expval(PauliX)": 1,
            "expval(PauliZ)": 2,
            "probs(all wires)": 1,
            "probs(1 wires)": 1,
            "sample(all wires)": 1,
            "counts(all wires)": 1,
            "counts(1 wires)": 1,
        }

        assert specs.resources.measurement_processes == expected_measurements

    def test_measurements_complex(self):
        """Test that measurements are tracked correctly at device level."""

        @qp.qnode(qp.device("null.qubit", wires=3))
        def circuit_complex():
            coeffs = [0.2, -0.543]
            obs = [qp.X(0) @ qp.Z(1), qp.Z(0) @ qp.Hadamard(2)]
            ham = qp.ops.LinearCombination(coeffs, obs)
            return (
                qp.expval(qp.PauliZ(0) @ qp.PauliX(1)),
                qp.expval(ham),
                qp.state(),
                qp.var(qp.PauliX(0) @ qp.PauliY(1) @ qp.PauliZ(2)),
            )

        _, specs = qp.track(qp.qjit(circuit_complex))()
        expected_measurements = {
            "expval(Prod(num_terms=2))": 1,
            "expval(Hamiltonian(num_terms=2))": 1,
            "state(all wires)": 1,
            "var(Prod(num_terms=3))": 1,
        }
        assert specs.resources.measurement_processes == expected_measurements
