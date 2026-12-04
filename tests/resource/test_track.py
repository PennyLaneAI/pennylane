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

import pennylane2 as qp
from pennylane2.core.shots import Shots
from pennylane2.resource import CircuitSpecs, SpecsResources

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

        assert qp.math.allclose(results, circuit(0.1, 0.2))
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

    def test_real_results(self):
        """Test that track returns the results of executing on the QNode's own device."""

        @qp.qjit
        @qp.qnode(qp.device("lightning.qubit", wires=2))
        def circuit(theta):
            qp.RX(theta, wires=0)
            qp.CNOT(wires=(0, 1))
            return qp.probs(wires=(0, 1))

        results, specs = qp.track(circuit)(1.23)

        expected = [qp.math.cos(1.23 / 2) ** 2, 0, 0, qp.math.sin(1.23 / 2) ** 2]
        assert qp.math.allclose(results, expected)
        assert specs.device_name == "lightning.qubit"
        assert specs.resources.quantum_operations == {"RX": 1, "CNOT": 1}

    def test_original_device_unchanged(self, circuit):
        """Test that tracking does not set a tracking file on the QNode's own device."""

        qp.track(circuit)(0.1, 0.2)

        assert circuit.original_function.device.tracking_file is None

    def test_with_capture(self):
        """Test that track matches device-level specs with program capture enabled."""

        @qp.qjit(capture=True)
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
        assert specs == qp.specs(circuit, level="device")(0.5)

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
