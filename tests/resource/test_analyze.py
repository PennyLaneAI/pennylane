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
"""Unit tests for the analyze transform"""

from functools import partial

import pytest

import pennylane as qp
from pennylane.core.shots import Shots
from pennylane.devices.capabilities import DeviceCapabilities, OperatorProperties
from pennylane.resource import CircuitSpecs, PBCSpecsResources, SpecsResources
from pennylane.typing import Float, Wire

catalyst = pytest.importorskip("catalyst")

pytestmark = pytest.mark.catalyst


class CapabilitiesDevice(qp.devices.NullQubit):
    """Device that allows setting capabilities on a per-instance basis."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._capabilities = super().capabilities

    @property
    def capabilities(self) -> DeviceCapabilities:
        """Capabilities."""
        return self._capabilities

    @capabilities.setter
    def capabilities(self, obj: DeviceCapabilities):
        """Capabilities setter."""
        self._capabilities = obj
        self._capabilities.qjit_compatible = True

    @property
    def qjit_capabilities(self):
        """Alias used by Catalyst instead of loading a TOML file."""
        return self._capabilities


class TestAnalyze:  # pylint: disable=too-many-public-methods
    """Test qp.analyze() with capture enabled and disabled."""

    @pytest.fixture
    def circuit(self):
        """Fixture for a qjit'd circuit with two transforms and a marker between them."""

        dev = CapabilitiesDevice(wires=2)
        dev.capabilities = DeviceCapabilities(
            operations={op: OperatorProperties() for op in qp.gate_sets.ALL_QUBIT_OPS},
            non_commuting_observables=True,
            observables={
                "PauliX": OperatorProperties(),
                "PauliY": OperatorProperties(),
                "PauliZ": OperatorProperties(),
                "Hadamard": OperatorProperties(),
            },
            measurement_processes={"ExpectationMP": [], "SampleMP": [], "CountsMP": []},
        )

        @qp.qjit(capture=True)
        @qp.transforms.merge_rotations
        @qp.marker("cancelled")
        @qp.transforms.cancel_inverses
        @qp.qnode(dev)
        def circuit(x):
            qp.RX(x, wires=0)
            qp.RX(x, wires=0)
            qp.X(0)
            qp.X(0)
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.sum(qp.H(0), qp.Z(1)))

        return circuit

    # Gate counts of the ``circuit`` fixture at each level
    TOP_COUNTS = {"RX": 2, "PauliX": 2, "CNOT": 1}
    CANCELLED_COUNTS = {"RX": 2, "CNOT": 1}
    USER_COUNTS = {"RX": 1, "CNOT": 1}
    DEVICE_COUNTS = {"RX": 1, "CNOT": 1}

    # Measurement processes of the ``circuit`` fixture at each level
    TOP_MEASUREMENT_PROCESSES = {"expval(Hamiltonian(num_terms=2))": 1}
    CANCELLED_MEASUREMENT_PROCESSES = {"expval(Hamiltonian(num_terms=2))": 1}
    USER_MEASUREMENT_PROCESSES = {"expval(Hamiltonian(num_terms=2))": 1}
    DEVICE_MEASUREMENT_PROCESSES = {"expval(Hadamard)": 1, "expval(PauliZ)": 1}

    @pytest.mark.parametrize("level", ["all", "all-user", range(3)])
    def test_resources_at_each_level(self, circuit, level):
        """Test that analyze counts the resources left after each transform."""

        specs = qp.analyze(circuit, level=level)(0.1)

        expected_level = {0: "Before MLIR Passes", 1: "cancelled", 2: "After merge-rotations"}
        expected_resources = {
            "Before MLIR Passes": SpecsResources(
                counts=self.TOP_COUNTS,
                measurement_processes=self.TOP_MEASUREMENT_PROCESSES,
                num_wires=2,
            ),
            "cancelled": SpecsResources(
                counts=self.CANCELLED_COUNTS,
                measurement_processes=self.CANCELLED_MEASUREMENT_PROCESSES,
                num_wires=2,
            ),
            "merge-rotations": SpecsResources(
                counts=self.USER_COUNTS,
                measurement_processes=self.USER_MEASUREMENT_PROCESSES,
                num_wires=2,
            ),
        }
        if level == "all":
            expected_level[3] = "After Device Preprocessing"
            expected_resources["Device Preprocessing"] = SpecsResources(
                counts=self.DEVICE_COUNTS,
                measurement_processes=self.DEVICE_MEASUREMENT_PROCESSES,
                num_wires=2,
            )

        assert specs == CircuitSpecs(
            device_name="null.qubit",
            num_device_wires=2,
            shots=Shots(None),
            level=expected_level,
            resources=expected_resources,
        )

    @pytest.mark.parametrize(
        "level, expected_counts, expected_mps",
        [
            (0, TOP_COUNTS, TOP_MEASUREMENT_PROCESSES),
            ("top", TOP_COUNTS, TOP_MEASUREMENT_PROCESSES),
            (1, CANCELLED_COUNTS, CANCELLED_MEASUREMENT_PROCESSES),
            ("cancelled", CANCELLED_COUNTS, CANCELLED_MEASUREMENT_PROCESSES),
            (2, USER_COUNTS, USER_MEASUREMENT_PROCESSES),
            ("user", USER_COUNTS, USER_MEASUREMENT_PROCESSES),
            ("device", DEVICE_COUNTS, DEVICE_MEASUREMENT_PROCESSES),
        ],
    )
    def test_single_level(self, circuit, level, expected_counts, expected_mps):
        """Test that analyze counts the resources at a single level."""

        specs = qp.analyze(circuit, level=level)(0.1)

        assert specs.resources.counts == expected_counts
        assert specs.resources.measurement_processes == expected_mps

    def test_default_level_is_user(self, circuit):
        """Test that analyze defaults to the resources after all user transforms."""

        assert qp.analyze(circuit)(0.1) == qp.analyze(circuit, level="user")(0.1)

    @pytest.mark.parametrize(
        "level, expected_counts",
        [
            ([0, "cancelled"], {"Before MLIR Passes": TOP_COUNTS, "cancelled": CANCELLED_COUNTS}),
            ((0, 2), {"Before MLIR Passes": TOP_COUNTS, "merge-rotations": USER_COUNTS}),
        ],
    )
    def test_multiple_levels(self, circuit, level, expected_counts):
        """Test that analyze counts the resources at each of the given levels only."""

        specs = qp.analyze(circuit, level=level)(0.1)

        assert {name: res.counts for name, res in specs.resources.items()} == expected_counts

    def test_symbolic_resources(self):
        """Test that analyze counts the resources inside a loop with a number of iterations that
        is not known at compile time symbolically."""

        @qp.qjit(autograph=True, capture="global")
        @qp.qnode(qp.device("null.qubit", wires=1))
        def circuit(n):
            qp.Hadamard(0)
            for _ in range(n):
                qp.PauliX(0)
            return qp.expval(qp.Z(0))

        resources = qp.analyze(circuit, level=0)(5).resources

        assert resources.is_symbolic
        assert len(resources.vars) == 1

        concrete = resources.subs({var: 5 for var in resources.vars})
        assert not concrete.is_symbolic
        assert concrete.counts == {"Hadamard": 1, "PauliX": 5}

    def test_with_catalyst_passes(self):
        """Test that analyze counts the resources after each pass of a pipeline of Catalyst passes,
        with program capture enabled and disabled."""

        pipeline = qp.CompilePipeline(
            catalyst.passes.cancel_inverses, catalyst.passes.merge_rotations
        )

        @qp.qjit(capture="global")
        @pipeline
        @qp.qnode(qp.device("null.qubit", wires=2))
        def circuit(x):
            qp.Hadamard(wires=0)
            qp.Hadamard(wires=0)
            qp.RX(x, wires=0)
            qp.RX(x, wires=0)
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0))

        if qp.capture.enabled():
            specs = qp.analyze(circuit, level="all")(0.5)

            assert specs.level == {
                0: "Before MLIR Passes",
                1: "After cancel-inverses",
                2: "After merge-rotations",
                3: "After Device Preprocessing",
            }
            assert [resources.counts for resources in specs.resources.values()] == [
                {"Hadamard": 2, "RX": 2, "CNOT": 1},
                {"RX": 2, "CNOT": 1},
                {"RX": 1, "CNOT": 1},
                {"RX": 1, "CNOT": 1},
            ]
        else:
            with pytest.raises(
                ValueError, match="Device level is only supported when capture is enabled"
            ):
                specs = qp.analyze(circuit, level="all")(0.5)

    def test_pbc_pipeline(self):
        """Test that analyze counts device-level resources after a Clifford+T → PPR → PPM
        compilation pipeline."""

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

        specs = qp.analyze(qfunc, level="device")()

        assert specs.level == "After Device Preprocessing"
        assert specs.resources == PBCSpecsResources(
            counts={
                "GlobalPhase": 17,
                "PPM-w1": 37,
                "PPM-w2": 31,
                "PPM-w3": 6,
                "PPR-pi/2-w1": 31,
                "PPR-pi/2-w2": 6,
                "pbc.fabricate": 7,
            },
            measurement_processes={"expval(PauliZ)": 1},
            num_wires=40,
            any_commuting_depth=68,
            qubit_disjoint_depth=75,
        )

    def test_partial(self, circuit):
        """Test analyze for a partial-wrapped Catalyst jitted QNode."""

        specs = qp.analyze(partial(circuit, 0.1), level="user")()

        assert specs.resources.counts == self.USER_COUNTS

    # Only merge_rotations is applied, so the X gates are not cancelled
    MERGED_COUNTS = {"RX": 1, "PauliX": 2, "CNOT": 1}

    @pytest.mark.parametrize(
        "level, expected_level, expected_counts",
        [
            (slice(1, 2), "After merge-rotations", MERGED_COUNTS),
            (slice(1, None), "After Device Preprocessing", MERGED_COUNTS),
            (slice(2, None), "After Device Preprocessing", TOP_COUNTS),
        ],
    )
    def test_slice_level(self, circuit, level, expected_level, expected_counts):
        """Test that a slice only applies that portion of the compile pipeline, and gives the
        resources at the end of it."""

        specs = qp.analyze(circuit, level=level)(0.1)

        assert specs.level == expected_level
        assert specs.resources.counts == expected_counts

    @pytest.mark.parametrize(
        "level_slice, level",
        [
            (slice(0, 1), 1),
            (slice(0, 2), "user"),
            (slice(0, None), "device"),
            (slice(0, 100), "device"),
        ],
    )
    def test_slice_level_from_start(self, circuit, level_slice, level):
        """Test that a slice from the start of the compile pipeline gives the same resources and
        level name as the level at the end of the slice."""

        specs = qp.analyze(circuit, level=level_slice)(0.1)
        expected = qp.analyze(circuit, level=level)(0.1)

        assert specs.level == expected.level
        assert specs.resources == expected.resources

    @pytest.mark.parametrize("level_slice", [slice(0, 0), slice(1, 1)])
    def test_empty_slice_level(self, circuit, level_slice):
        """Test that a slice that selects no transforms gives the resources at level 0, with a
        warning."""

        with pytest.warns(UserWarning, match="does not select any transforms"):
            specs = qp.analyze(circuit, level=level_slice)(0.1)

        assert specs.level == "Before MLIR Passes"
        assert specs.resources.counts == self.TOP_COUNTS

    def test_slice_level_with_negative_bounds(self, circuit):
        """Test that a slice with negative bounds is rejected, as in get_compile_pipeline."""

        with pytest.raises(ValueError, match="the bounds of a slice must be non-negative"):
            qp.analyze(circuit, level=slice(-2, -1))(0.1)

    def test_slice_level_with_negative_step(self, circuit):
        """Test that a slice with a negative step is rejected, as in get_compile_pipeline."""

        with pytest.raises(ValueError, match="the step of a slice must be positive"):
            qp.analyze(circuit, level=slice(None, None, -1))(0.1)

    def test_slice_level_with_step_greater_than_one(self, circuit):
        """Test that a slice with a step greater than 1 skips transforms, with a warning."""

        with pytest.warns(UserWarning, match="has a step greater than 1"):
            specs = qp.analyze(circuit, level=slice(0, None, 2))(0.1)

        assert specs.level == "After Device Preprocessing"

    def test_empty_sequence_level(self, circuit):
        """Test that an empty Sequence of levels is rejected, as in get_compile_pipeline."""

        with pytest.raises(ValueError, match="does not select any level"):
            qp.analyze(circuit, level=[])(0.1)

    @pytest.mark.parametrize("level", ["all-user", "all", "device", 1, slice(0, None)])
    def test_device_level_requires_capture(self, level):
        """Device-containing levels require capture"""

        @qp.qjit(capture=False)
        @qp.qnode(qp.device("null.qubit", wires=1))
        def circuit():
            qp.Hadamard(0)
            return qp.expval(qp.Z(0))

        if level == "all-user":
            qp.analyze(circuit, level=level)()
        else:
            with pytest.raises(
                ValueError, match="Device level is only supported when capture is enabled"
            ):
                qp.analyze(circuit, level=level)()

    @pytest.mark.parametrize("level", [None, 1.5])
    def test_unsupported_level(self, circuit, level):
        """Test that a helpful error message is raised for levels of an unsupported type."""

        with pytest.raises(ValueError, match="Invalid level"):
            qp.analyze(circuit, level=level)(0.1)

    def test_tape_transforms(self):
        """Test that an error is raised if the user has applied tape transforms."""

        @qp.transform
        def dummy_transform(tape):
            """Returns a tape-only transform that can be used for testing"""
            return (tape,), lambda res: res[0]

        @qp.qjit
        @dummy_transform
        @qp.qnode(qp.device("null.qubit", wires=1))
        def circuit():
            qp.Hadamard(0)
            return qp.expval(qp.Z(0))

        with pytest.raises(
            ValueError,
            match=r"Encountered the following tape transforms: .*dummy_transform.*\. Tape "
            "transforms are no longer supported.",
        ):
            qp.analyze(circuit, level="all-user")()

    @pytest.mark.parametrize("level", [0, slice(0, 0)])
    def test_tape_transforms_after_level(self, level):
        """Test that tape transforms after the analyzed level are allowed, since they are not
        applied."""

        @qp.transform
        def dummy_transform(tape):
            """Returns a tape-only transform that can be used for testing"""
            return (tape,), lambda res: res[0]

        @qp.qjit
        @dummy_transform
        @qp.qnode(qp.device("null.qubit", wires=1))
        def circuit():
            qp.Hadamard(0)
            return qp.expval(qp.Z(0))

        assert qp.analyze(circuit, level=level)().resources.counts == {"Hadamard": 1}

    def test_error_with_non_qjit(self):
        """Test that a helpful error message is raised if the input is not QJIT'd."""

        @qp.qnode(qp.device("null.qubit", wires=1))
        def circuit():
            qp.Hadamard(0)
            return qp.expval(qp.PauliZ(0))

        with pytest.raises(ValueError, match="qp.analyze can only be applied to a qjit'd QNode"):
            qp.analyze(circuit, level=0)()

    def test_user_level_skips_device_preprocessing(self):
        """Non-device analyze levels set skip_preprocess so device transforms are skipped.

        Note: this test's effectiveness assumes graph-decomposition to the device target
        gateset is added by default during device preprocessing.

        TODO: remove the note above when
        https://github.com/PennyLaneAI/catalyst/pull/3275 is merged.
        """

        class DummyOp(qp.core.Operator2):  # pylint: disable=too-few-public-methods
            def __init__(self, wires):
                super().__init__(wires=wires)

        @qp.qjit(capture=True)
        @qp.qnode(qp.device("null.qubit", wires=1))
        def circuit():
            DummyOp(wires=0)
            return qp.expval(qp.Z(0))

        # Must not raise catalyst.utils.exceptions.CompileError
        specs = qp.analyze(circuit, level="user")()
        assert specs.resources.counts == {"DummyOp": 1}


@pytest.mark.catalyst
class TestAnalyzeHintIntegration:
    """Test integration of hints with qp.analyze."""

    def test_for_loop_hint_outside(self):
        """Test for_loop hints."""

        @qp.qjit(capture=True)
        @qp.qnode(qp.device("null.qubit", wires=10))
        def c(n):

            @qp.hint({"num-iters": 20})
            @qp.for_loop(n)
            def loop(i):
                qp.X(i)

            loop()

            return qp.probs(wires=0)

        r = qp.analyze(c)(2)
        assert r.resources.quantum_operations["PauliX"] == 20

    def test_for_loop_hint_inside(self):
        """Test for_loop hints where the loop itself is decorated."""

        @qp.qjit(capture=True)
        @qp.qnode(qp.device("null.qubit", wires=10))
        def c(n):

            @qp.for_loop(n)
            @qp.hint({"num-iters": 4})
            def loop(i):
                qp.Y(i)

            loop()

            return qp.probs(wires=0)

        r = qp.analyze(c)(2)
        assert r.resources.quantum_operations["PauliY"] == 4

    def test_while_loop_hint_outside(self):
        """Test while_loop hints."""

        @qp.qjit(capture=True)
        @qp.qnode(qp.device("null.qubit", wires=10))
        def c(n):

            @qp.hint({"num-iters": 20})
            @qp.while_loop(lambda i: i < n)
            def loop(i):
                qp.X(i)
                return i + 1

            loop(0)

            return qp.probs(wires=0)

        r = qp.analyze(c)(2)
        assert r.resources.quantum_operations["PauliX"] == 20

    def test_while_loop_hint_inside(self):
        """Test while_loop hints where the loop itself is decorated."""

        @qp.qjit(capture=True)
        @qp.qnode(qp.device("null.qubit", wires=10))
        def c(n):

            @qp.while_loop(lambda i: i < n)
            @qp.hint({"num-iters": 4})
            def loop(i):
                qp.Y(i)
                return i + 1

            loop(0)

            return qp.probs(wires=0)

        r = qp.analyze(c)(2)
        assert r.resources.quantum_operations["PauliY"] == 4

    def test_cond_branch_prob_weighted_resources(self):
        """``branch-prob`` should weight resources instead of taking a max over branches."""

        @qp.qjit(capture=True)
        @qp.qnode(qp.device("null.qubit", wires=1))
        def circuit(m1, m2):

            @qp.hint({"branch-prob": 0.4})
            def true_fn():
                for _ in range(10):
                    qp.X(0)

            @qp.hint({"branch-prob": 0.4})
            def false_fn():
                for _ in range(10):
                    qp.Y(0)

            def elif_fn():
                for _ in range(10):
                    qp.X(0)
                    qp.Z(0)

            qp.cond(m1, true_fn, false_fn, elifs=(m2, elif_fn))()
            return qp.expval(qp.Z(0))

        r = qp.analyze(circuit)(True, True)
        assert r.resources.quantum_operations["PauliX"] == 6
        assert r.resources.quantum_operations["PauliY"] == 4
        assert r.resources.quantum_operations["PauliZ"] == 2
        assert r.resources.total_quantum_operations == 12

    def test_cond_multiple_unhinted_branches(self):
        """Multiple unhinted branches should share remaining probability in specs."""

        @qp.qjit(capture=True)
        @qp.qnode(qp.device("null.qubit", wires=1))
        def circuit(m1, m2, m3):

            @qp.hint({"branch-prob": 0.4})
            def true_fn():
                for _ in range(10):
                    qp.X(0)

            def elif_fn1():
                for _ in range(10):
                    qp.Y(0)

            def elif_fn2():
                for _ in range(10):
                    qp.Z(0)

            def false_fn():
                for _ in range(10):
                    qp.H(0)

            qp.cond(m1, true_fn, false_fn, elifs=((m2, elif_fn1), (m3, elif_fn2)))()
            return qp.expval(qp.Z(0))

        r = qp.analyze(circuit)(True, False, False)
        # remaining 0.6 split three ways -> 0.2 each: 4 X, 2 Y, 2 Z, 2 H
        assert r.resources.quantum_operations["PauliX"] == 4
        assert r.resources.quantum_operations["PauliY"] == 2
        assert r.resources.quantum_operations["PauliZ"] == 2
        assert r.resources.quantum_operations["Hadamard"] == 2
        assert r.resources.total_quantum_operations == 10

    def test_cond_branch_probs_sum_greater_than_one(self):
        """When hinted probs sum above 1, later branches are truncated in specs."""

        @qp.qjit(capture=True)
        @qp.qnode(qp.device("null.qubit", wires=1))
        def circuit(m1, m2):

            @qp.hint({"branch-prob": 0.7})
            def true_fn():
                for _ in range(10):
                    qp.X(0)

            @qp.hint({"branch-prob": 0.7})
            def false_fn():
                for _ in range(10):
                    qp.Y(0)

            def elif_fn():
                for _ in range(10):
                    qp.Z(0)

            qp.cond(m1, true_fn, false_fn, elifs=(m2, elif_fn))()
            return qp.expval(qp.Z(0))

        r = qp.analyze(circuit)(True, False)
        # pennylane fills unhinted with 0 -> (0.7, 0.0, 0.7); catalyst clamps total weight to 1
        assert r.resources.quantum_operations["PauliX"] == 7
        assert r.resources.quantum_operations["PauliZ"] == 0
        assert r.resources.quantum_operations["PauliY"] == 3
        assert r.resources.total_quantum_operations == 10

    def test_cond_low_branch_prob_rounds_resources_up(self):
        """Fractional resources from branch probabilities are rounded up."""

        @qp.qjit(capture=True)
        @qp.qnode(qp.device("null.qubit", wires=1))
        def circuit(m):

            @qp.hint({"branch-prob": 0.4})
            def true_fn():
                qp.X(0)

            @qp.hint({"branch-prob": 0.6})
            def false_fn():
                qp.Y(0)

            qp.cond(m, true_fn, false_fn)()
            return qp.expval(qp.Z(0))

        r = qp.analyze(circuit)(True)
        # 0.4 * 1 and 0.6 * 1 both round up to 1
        assert r.resources.quantum_operations["PauliX"] == 1
        assert r.resources.quantum_operations["PauliY"] == 1
        assert r.resources.total_quantum_operations == 2


class TestPassByPassAnalyze:
    """Test qp.analyze() pass-by-pass"""

    @pytest.fixture
    def simple_circuit(self):
        """Fixture for a circuit."""

        @qp.qnode(qp.device("lightning.qubit", wires=2))
        def circ():
            qp.RX(1.0, 0)
            qp.RX(2.0, 0)
            qp.RZ(3.0, 1)
            qp.RZ(4.0, 1)
            qp.Hadamard(0)
            qp.Hadamard(0)
            qp.CNOT([0, 1])
            qp.CNOT([0, 1])
            return qp.probs()

        return circ

    def test_invalid_levels(self, simple_circuit):
        """Test invalid inputs."""

        no_passes = qp.qjit(simple_circuit)
        with pytest.raises(
            ValueError,
            match="The 'level' argument is out of bounds, got -5.",
        ):
            qp.analyze(no_passes, level=-5)()

        with pytest.raises(
            ValueError,
            match="The 'level' argument is out of bounds, got 10.",
        ):
            qp.analyze(no_passes, level=10)()

        with pytest.raises(
            ValueError,
            match="The 'level' argument is out of bounds, got 10.",
        ):
            qp.analyze(no_passes, level=[10, 11])()

    def test_error_for_tape_transforms(self, simple_circuit):
        """Test that an error is raised if the user has applied tape transforms to the QNode."""

        @qp.transform
        def dummy_transform(tape):
            """Returns a tape-only transform that can be used for testing"""
            return (tape,), lambda res: res[0]

        simple_circuit = dummy_transform(simple_circuit)
        simple_circuit = qp.qjit(simple_circuit)

        with pytest.raises(
            ValueError,
            match=r"Encountered the following tape transforms: .*dummy_transform.*\. Tape transforms are no longer supported.",
        ):
            qp.analyze(simple_circuit, level="all-user")()

    def test_basic_passes_multi_level(self, simple_circuit):
        """Test that when passes are applied, the circuit resources are updated accordingly."""

        simple_circuit = qp.transforms.cancel_inverses(simple_circuit)
        simple_circuit = qp.transforms.merge_rotations(simple_circuit)

        simple_circuit = qp.qjit(simple_circuit)

        expected = CircuitSpecs(
            device_name="lightning.qubit",
            num_device_wires=2,
            shots=Shots(None),
            level=dict(
                enumerate(
                    (
                        "Before MLIR Passes",
                        "After cancel-inverses",
                        "After merge-rotations",
                    )
                )
            ),
            resources={
                "Before MLIR Passes": SpecsResources(
                    counts={"RX": 2, "RZ": 2, "Hadamard": 2, "CNOT": 2},
                    measurement_processes={"probs(all wires)": 1},
                    num_wires=2,
                ),
                "cancel-inverses": SpecsResources(
                    counts={"RX": 2, "RZ": 2},
                    measurement_processes={"probs(all wires)": 1},
                    num_wires=2,
                ),
                "merge-rotations": SpecsResources(
                    counts={"RX": 1, "RZ": 1},
                    measurement_processes={"probs(all wires)": 1},
                    num_wires=2,
                ),
            },
        )

        actual = qp.analyze(simple_circuit, level="all-user")()

        assert actual == expected

        # Test resources at each level match individual analyze calls
        for i, res in enumerate(actual["resources"].values()):
            single_level_specs = qp.analyze(simple_circuit, level=i)()
            assert res == single_level_specs.resources

    def test_user_level(self, simple_circuit):
        """Test that 'user' level is handled correctly."""

        simple_circuit = qp.transform(pass_name="cancel-inverses")(simple_circuit)
        simple_circuit = qp.transform(pass_name="merge-rotations")(simple_circuit)
        simple_circuit = qp.qjit(simple_circuit)

        specs = qp.analyze(simple_circuit, level="user")()
        assert specs.level == "After merge-rotations"
        assert specs.resources == SpecsResources(
            counts={"RX": 1, "RZ": 1},
            measurement_processes={"probs(all wires)": 1},
            num_wires=2,
        )

    def test_duplicate_level_names(self, simple_circuit):
        """Test that duplicate pass names are handled gracefully."""

        simple_circuit = qp.transforms.cancel_inverses(simple_circuit)
        simple_circuit = qp.transform(pass_name="cancel-inverses")(simple_circuit)
        simple_circuit = qp.qjit(simple_circuit)

        before_res = SpecsResources(
            counts={"RX": 2, "RZ": 2, "Hadamard": 2, "CNOT": 2},
            measurement_processes={"probs(all wires)": 1},
            num_wires=2,
        )

        canceled_res = SpecsResources(
            counts={"RX": 2, "RZ": 2},
            measurement_processes={"probs(all wires)": 1},
            num_wires=2,
        )

        expected = CircuitSpecs(
            device_name="lightning.qubit",
            num_device_wires=2,
            shots=Shots(None),
            level=dict(
                enumerate(
                    (
                        "Before MLIR Passes",
                        "After cancel-inverses",
                        "After cancel-inverses-2",
                    )
                )
            ),
            resources={
                "Before MLIR Passes": before_res,
                "cancel-inverses": canceled_res,
                "cancel-inverses-2": canceled_res,
            },
        )

        actual = qp.analyze(simple_circuit, level="all-user")()

        assert actual == expected

    def test_circuit_with_args(self):
        """Test circuits with positional args"""

        @qp.qnode(qp.device("lightning.qubit", wires=2))
        def circ(x):
            qp.RX(x * 1.0, 0)
            qp.RX(x * 2.0, 0)
            qp.RZ(x * 3.0, 1)
            qp.RZ(x * 4.0, 1)
            qp.Hadamard(0)
            qp.Hadamard(0)
            qp.CNOT([0, 1])
            qp.CNOT([0, 1])
            return qp.probs()

        circ = qp.transforms.cancel_inverses(circ)
        circ = qp.transforms.merge_rotations(circ)  # Can be applied as an MLIR pass

        circ = qp.qjit(circ)

        actual = qp.analyze(circ, level="all-user")(3)
        expected = CircuitSpecs(
            device_name="lightning.qubit",
            num_device_wires=2,
            shots=Shots(None),
            level=dict(
                enumerate(
                    (
                        "Before MLIR Passes",
                        "After cancel-inverses",
                        "After merge-rotations",
                    )
                )
            ),
            resources={
                "Before MLIR Passes": SpecsResources(
                    counts={"CNOT": 2, "Hadamard": 2, "RX": 2, "RZ": 2},
                    measurement_processes={"probs(all wires)": 1},
                    num_wires=2,
                ),
                "cancel-inverses": SpecsResources(
                    counts={"RX": 2, "RZ": 2},
                    measurement_processes={"probs(all wires)": 1},
                    num_wires=2,
                ),
                "merge-rotations": SpecsResources(
                    counts={"RX": 1, "RZ": 1},
                    measurement_processes={"probs(all wires)": 1},
                    num_wires=2,
                ),
            },
        )

        assert actual == expected

    def test_advanced_measurements(self):
        """Test that advanced measurements such as LinearCombination are handled correctly."""

        dev = qp.device("lightning.qubit", wires=7)

        @qp.qjit
        @qp.qnode(dev, shots=10)
        def circ():
            coeffs = [0.2, -0.543]
            obs = [qp.X(0) @ qp.Z(1), qp.Z(0) @ qp.Hadamard(2)]
            ham = qp.ops.LinearCombination(coeffs, obs)

            return (
                qp.expval(ham),
                qp.expval(qp.PauliZ(0) @ qp.PauliZ(1)),
                qp.sample(wires=3),
                qp.sample(),
            )

        # Representations are slightly different from plain PL -- wire counts are missing
        info = qp.analyze(circ, level=0)()

        assert info.resources.measurement_processes == {
            "expval(Hamiltonian(num_terms=2))": 1,
            "expval(Prod(num_terms=2))": 1,
            "sample(1 wires)": 1,
            "sample(all wires)": 1,
        }

    def test_conditionals(self):
        """Test that conditionals are handled correctly."""

        @qp.qjit(autograph=True)
        @qp.qnode(qp.device("null.qubit", wires=1))
        def circuit(x):
            if x > 0.5:
                qp.Hadamard(0)
                qp.PauliX(0)
            else:
                qp.PauliX(0)
                if x < 2:
                    qp.PauliX(0)
                else:
                    qp.PauliZ(0)

            return qp.expval(qp.PauliX(0))

        with pytest.warns(
            UserWarning,
            match="Resource analysis was unable to determine the branch of a conditional or switch statement.",
        ):
            actual = qp.analyze(circuit, level=0)(3)
        expected = CircuitSpecs(
            device_name="null.qubit",
            num_device_wires=1,
            shots=Shots(None),
            level="Before MLIR Passes",
            resources=SpecsResources(
                counts={"Hadamard": 1, "PauliX": 2, "PauliZ": 1},
                measurement_processes={"expval(PauliX)": 1},
                num_wires=1,
            ),
        )

        assert actual == expected

    def test_loops(self):
        """Test that static loops are handled correctly and that resources are counted
        according to the number of iterations (including nested loops)."""

        @qp.qjit(autograph=True)
        @qp.qnode(qp.device("null.qubit", wires=1))
        def circuit():
            for _ in range(5):
                qp.PauliX(0)
                for _ in range(3):
                    qp.Hadamard(0)
            return qp.expval(qp.PauliX(0))

        actual = qp.analyze(circuit, level=0)()
        expected = CircuitSpecs(
            device_name="null.qubit",
            num_device_wires=1,
            shots=Shots(None),
            level="Before MLIR Passes",
            resources=SpecsResources(
                counts={"Hadamard": 15, "PauliX": 5},
                measurement_processes={"expval(PauliX)": 1},
                num_wires=1,
            ),
        )

        assert actual == expected

    def test_split_non_commuting_mlir(self):
        """Test that split-non-commuting works as expected"""

        @qp.transforms.cancel_inverses
        @qp.transform(pass_name="split-non-commuting")  # Applies as MLIR pass
        @qp.qnode(qp.device("null.qubit", wires=3))
        def circuit():
            qp.H(0)
            qp.X(0)
            qp.X(0)
            return qp.expval(qp.X(0)), qp.expval(qp.Y(0)), qp.expval(qp.Z(0))

        actual = qp.analyze(qp.qjit(circuit), level=[1, 2])()
        expected = CircuitSpecs(
            device_name="null.qubit",
            num_device_wires=3,
            shots=Shots(None),
            level={1: "After split-non-commuting", 2: "After cancel-inverses"},
            resources={
                "split-non-commuting": [
                    SpecsResources(
                        counts={"Hadamard": 1, "PauliX": 2},
                        measurement_processes={"expval(PauliX)": 1},
                        num_wires=3,
                    ),
                    SpecsResources(
                        counts={"Hadamard": 1, "PauliX": 2},
                        measurement_processes={"expval(PauliY)": 1},
                        num_wires=3,
                    ),
                    SpecsResources(
                        counts={"Hadamard": 1, "PauliX": 2},
                        measurement_processes={"expval(PauliZ)": 1},
                        num_wires=3,
                    ),
                ],
                "cancel-inverses": [  # The split should remain throughout subsequent passes
                    SpecsResources(
                        counts={"Hadamard": 1},
                        measurement_processes={"expval(PauliX)": 1},
                        num_wires=3,
                    ),
                    SpecsResources(
                        counts={"Hadamard": 1},
                        measurement_processes={"expval(PauliY)": 1},
                        num_wires=3,
                    ),
                    SpecsResources(
                        counts={"Hadamard": 1},
                        measurement_processes={"expval(PauliZ)": 1},
                        num_wires=3,
                    ),
                ],
            },
        )

        assert actual == expected

    def test_subroutine(self):
        """Test qp.analyze when there is a Catalyst subroutine"""
        dev = qp.device("lightning.qubit", wires=3)

        @qp.capture.subroutine
        def subroutine():
            qp.Hadamard(wires=0)

        @qp.qjit(autograph=True)
        @qp.qnode(dev)
        def circuit():
            qp.PauliX(wires=1)

            for _ in range(3):
                subroutine()

            return qp.probs()

        actual = qp.analyze(circuit, level=0)()
        expected = CircuitSpecs(
            device_name="lightning.qubit",
            num_device_wires=3,
            shots=Shots(None),
            level="Before MLIR Passes",
            resources=SpecsResources(
                counts={"Hadamard": 3, "PauliX": 1},
                measurement_processes={"probs(all wires)": 1},
                num_wires=3,
            ),
        )

        assert actual == expected

    def test_operator2(self):
        """Test that analyze works with operator2 classes."""

        class DummyOp(qp.core.Operator2):  # pylint: disable=too-few-public-methods
            """Dummy Local Operator."""

            dynamic_argnames = ("phi",)
            wire_argnames = ("reg1", "reg2")
            compilable_argnames = ("metadata",)

            # pylint: disable-next=useless-parent-delegation
            def __init__(self, phi, reg1, reg2, metadata):
                super().__init__(phi, reg1, reg2, metadata)

        @qp.qjit(target="mlir")
        @qp.transforms.merge_rotations
        @qp.qnode(qp.device("null.qubit", wires=10))
        def c():
            DummyOp(0.5, (0, 1), (2, 3, 4), metadata="word")
            DummyOp(0.5, (2, 3, 4), (0,), metadata="word")
            return qp.state()

        for level in [0, 1]:
            resources = qp.analyze(c, level=level)().resources

            assert resources.quantum_operations == {"DummyOp": 2}

    def test_symbolic_array(self):
        """Test using analyze with symbolic_array."""

        @qp.qjit(target="mlir")
        @qp.transforms.merge_rotations
        @qp.qnode(qp.device("null.qubit", wires=1))
        def c():
            x = qp.capture.symbolic_array((), float)
            qp.RX(x, 0)
            qp.RX(2 * x, 0)
            return qp.probs()

        counts = qp.analyze(c, level=0)().resources.quantum_operations
        assert counts == {"RX": 2}

        counts1 = qp.analyze(c, level=1)().resources.quantum_operations
        assert counts1 == {"RX": 1}

        with pytest.raises(catalyst.utils.exceptions.CompileError, match="is a placeholder op"):
            qp.track(c)()


@pytest.mark.capture
class TestAnalyzeWithPPR:
    """Tests for using qp.analyze with PPRs"""

    def test_ppr(self):
        """Test that PPRs are handled correctly."""

        @qp.qjit(target="mlir")
        @catalyst.passes.to_ppr
        @qp.qnode(qp.device("null.qubit", wires=2))
        def circ():
            qp.H(0)
            qp.T(0)

        expected = CircuitSpecs(
            device_name="null.qubit",
            num_device_wires=2,
            shots=Shots(None),
            level="After to-ppr",
            resources=PBCSpecsResources(
                counts={"GlobalPhase": 2, "PPR-pi/4-w1": 3, "PPR-pi/8-w1": 1},
                measurement_processes={},
                num_wires=2,
                any_commuting_depth=3,
                qubit_disjoint_depth=4,
            ),
        )

        actual = qp.analyze(circ, level=1)()
        assert actual == expected

    def test_arbitrary_ppr(self):
        """Test that PPRs are handled correctly."""

        @qp.qjit(target="mlir")
        @qp.transforms.decompose_arbitrary_ppr
        @qp.transforms.to_ppr
        @qp.qnode(qp.device("null.qubit", wires=3))
        def circ():
            qp.PauliRot(0.1, pauli_word="XY", wires=[0, 1])

        expected = CircuitSpecs(
            device_name="null.qubit",
            num_device_wires=3,
            shots=Shots(None),
            level="After decompose-arbitrary-ppr",
            resources=PBCSpecsResources(
                counts={
                    "pbc.prepare": 1,
                    "PPM-w3": 1,
                    "PPM-w1": 1,
                    "PPR-pi/2-w1": 1,
                    "PPR-pi/2-w2": 1,
                    "PPR-Phi-w1": 1,
                },
                measurement_processes={},
                num_wires=4,
                any_commuting_depth=4,
                qubit_disjoint_depth=4,
            ),
        )

        actual = qp.analyze(circ, level=2)()
        assert actual == expected


@pytest.mark.capture
class TestSymbolicAnalyze:
    """Tests for using qp.analyze with dynamic loops whose bounds are not known at compile time"""

    def test_dynamic_loop(self):
        """Test analyze with a dynamic loop that can't be resolved at compile time"""

        @qp.qjit(autograph=True)
        @qp.qnode(qp.device("lightning.qubit", wires=1))
        def circuit(x):
            qp.Hadamard(0)
            qp.PauliX(0)
            for _ in range(x):
                qp.PauliX(0)
            return qp.expval(qp.PauliX(0))

        s = qp.analyze(circuit, level=0)(5)
        assert s.level == "Before MLIR Passes"
        assert s.device_name == "lightning.qubit"
        res = s.resources
        assert res.is_symbolic
        assert len(res.vars) == 1

        concrete_res = res.subs({var: 5 for var in res.vars})
        assert isinstance(concrete_res, SpecsResources) and not concrete_res.is_symbolic

        expected_res = SpecsResources(
            counts={"Hadamard": 1, "PauliX": 6},
            measurement_processes={"expval(PauliX)": 1},
            num_wires=1,
        )
        assert concrete_res == expected_res

    def test_dynamic_loop_and_static_loop(self):
        """
        Test analyze with a dynamic loop that can't be resolved at compile time and
        a static loop nested inside it
        """

        @qp.qjit(autograph=True)
        @qp.qnode(qp.device("lightning.qubit", wires=1))
        def circuit(x):
            qp.Hadamard(0)
            qp.PauliX(0)
            for _ in range(x):
                qp.PauliX(0)
                for _ in range(3):
                    qp.PauliY(0)
                for _ in range(5):
                    qp.PauliZ(0)

            return qp.expval(qp.PauliX(0))

        s = qp.analyze(circuit, level=0)(5)
        assert s.level == "Before MLIR Passes"
        assert s.device_name == "lightning.qubit"

        res = s.resources
        assert res.is_symbolic
        assert len(res.vars) == 1

        concrete_res = res.subs({var: 5 for var in res.vars})
        assert isinstance(concrete_res, SpecsResources) and not concrete_res.is_symbolic

        expected_res = SpecsResources(
            counts={"Hadamard": 1, "PauliX": 6, "PauliY": 15, "PauliZ": 25},
            measurement_processes={"expval(PauliX)": 1},
            num_wires=1,
        )
        assert concrete_res == expected_res

    def test_dynamic_loop_and_static_loop2(self):
        """
        Test analyze with a static loop and a dynamic loop that can't be resolved at compile time
        nested inside it
        """

        @qp.qjit(autograph=True)
        @qp.qnode(qp.device("lightning.qubit", wires=1))
        def circuit(x):
            qp.Hadamard(0)
            qp.PauliX(0)
            for _ in range(3):
                qp.PauliZ(0)
                for _ in range(x):
                    qp.PauliX(0)

            return qp.expval(qp.PauliX(0))

        s = qp.analyze(circuit, level=0)(5)
        assert s.level == "Before MLIR Passes"
        assert s.device_name == "lightning.qubit"

        res = s.resources
        assert res.is_symbolic
        assert len(res.vars) == 1

        concrete_res = res.subs({var: 5 for var in res.vars})
        assert isinstance(concrete_res, SpecsResources) and not concrete_res.is_symbolic

        expected_res = SpecsResources(
            counts={"Hadamard": 1, "PauliX": 16, "PauliZ": 3},
            measurement_processes={"expval(PauliX)": 1},
            num_wires=1,
        )
        assert concrete_res == expected_res

    def test_nested_dynamic_loop(self):
        """Test analyze with a nested dynamic loops that can't be resolved at compile time"""

        @qp.qjit(autograph=True)
        @qp.qnode(qp.device("lightning.qubit", wires=1))
        def circuit(x, y):
            qp.Hadamard(0)
            for _ in range(x):
                qp.PauliX(0)
                for _ in range(y):
                    qp.Hadamard(0)
            return qp.expval(qp.PauliX(0))

        s = qp.analyze(circuit, level=0)(5, 3)
        assert s.level == "Before MLIR Passes"
        assert s.device_name == "lightning.qubit"
        res = s.resources
        assert res.is_symbolic
        assert len(res.vars) == 2

        for n in [2, 3]:
            concrete_res = res.subs({var: n for var in res.vars})
            assert isinstance(concrete_res, SpecsResources) and not concrete_res.is_symbolic
            expected_res = SpecsResources(
                counts={"Hadamard": 1 + n * n, "PauliX": n},
                measurement_processes={"expval(PauliX)": 1},
                num_wires=1,
            )
            assert concrete_res == expected_res

    def test_dynamic_loops_multi_level(self):
        """Test multi-level analyze with dynamic loops"""

        @qp.qjit(autograph=True)
        @qp.transforms.cancel_inverses
        @qp.qnode(qp.device("lightning.qubit", wires=1))
        def circuit(x, y):
            qp.Hadamard(0)
            for _ in range(x):
                qp.Hadamard(0)
                qp.PauliX(0)
                for _ in range(y):
                    qp.Hadamard(0)
            return qp.expval(qp.PauliX(0))

        s = qp.analyze(circuit, level="all-user")(3, 5)
        assert s.level == {0: "Before MLIR Passes", 1: "After cancel-inverses"}
        assert s.device_name == "lightning.qubit"
        all_res = s.resources

        assert isinstance(all_res, dict)
        for res in all_res.values():
            assert res.is_symbolic
            assert len(res.vars) == 2

        for n in [2, 3]:
            for res in all_res.values():
                concrete_res = res.subs({var: n for var in res.vars})

                assert concrete_res == SpecsResources(
                    counts={"Hadamard": n * n + n + 1, "PauliX": n},
                    measurement_processes={"expval(PauliX)": 1},
                    num_wires=1,
                )

    def test_symbolic_array_inside_loop(self):
        """Test dynamic loop with symbolic_array in a loop."""

        @qp.qjit
        @qp.qnode(qp.device("null.qubit", wires=1))
        def c(n):

            @qp.for_loop(n)
            def loop(i):  # pylint: disable=unused-argument
                x = qp.capture.symbolic_array((), float)
                qp.RX(x, 0)

            loop()

            return qp.state()

        r = qp.analyze(c, level=0)(2).resources
        assert r.subs({var: 10 for var in r.vars}).quantum_operations["RX"] == 10

    def test_symbolic_array_loop_argument(self):
        """Test dynamic loop with a symbolic array as a loop argument."""

        @qp.qjit
        @qp.qnode(qp.device("null.qubit", wires=1))
        def c(n):

            @qp.for_loop(n)
            def loop(i, x):  # pylint: disable=unused-argument
                qp.RX(x, 0)
                return x

            y = qp.capture.symbolic_array((), float)
            loop(y)

            return qp.state()

        r = qp.analyze(c, level=0)(2).resources
        assert r.subs({var: 10 for var in r.vars}).quantum_operations["RX"] == 10

    def test_empty_loops(self):
        """Test that empty static loops are handled correctly."""

        @qp.qjit
        @qp.qnode(qp.device("null.qubit", wires=1))
        def circuit():
            for _ in range(0):
                qp.PauliX(0)
            for _ in range(2, 2):
                qp.Hadamard(0)
            return qp.expval(qp.PauliX(0))

        actual = qp.analyze(circuit, level=0)()
        expected = CircuitSpecs(
            device_name="null.qubit",
            num_device_wires=1,
            shots=Shots(None),
            level="Before MLIR Passes",
            resources=SpecsResources(
                counts={},  # No operations executed
                measurement_processes={"expval(PauliX)": 1},
                num_wires=1,
            ),
        )

        assert actual == expected


@pytest.mark.capture
class TestSymbolicAnalyzeLoopConcretization:
    """
    Integration tests for the loop concretization feature of the resource analysis pass, which
    resolves nested loops whose inner bounds are the immediately enclosing loop's induction
    variable.
    """

    def test_loop_concretization(self):
        """Test a straightforward nested loop whose inner bound depends on the outer loop var."""
        n = 8

        @qp.qjit(autograph=True)
        @qp.qnode(qp.device("null.qubit", wires=n))
        def circuit():
            for i in range(n):
                for j in range(i):
                    qp.PauliZ(wires=j % 2)
            return qp.expval(qp.X(0))

        resources = qp.analyze(circuit, level=0)().resources

        assert resources.quantum_operations["PauliZ"] == 28

    def test_triple_nested_loop_concretization(self):
        """Test 3 nested loops whose bounds depends on the outer loop var."""
        n = 8

        @qp.qjit(autograph=True)
        @qp.qnode(qp.device("null.qubit", wires=n))
        def circuit():
            for i in range(n):  # Runs 8 times total
                for j in range(i):  # Runs 28 times total
                    for k in range(j):  # Runs 56 times total
                        qp.PauliZ(wires=k % 2)
                    qp.PauliX(wires=j % 2)

            return qp.expval(qp.X(0))

        resources = qp.analyze(circuit, level=0)().resources

        assert resources.quantum_operations["PauliZ"] == 56
        assert resources.quantum_operations["PauliX"] == 28

    def test_loop_concretization_with_unrelated_middle_loop(self):
        """Test 3 nested loops where the middle loop is unrelated to the other 2."""
        a, b = 4, 3

        @qp.qjit(autograph=True)
        @qp.qnode(qp.device("null.qubit", wires=2))
        def circuit():
            for i in range(a):  # Runs 4 times total
                for j in range(b):  # Runs 12 times total
                    for k in range(i):  # Runs 18 times total
                        qp.PauliZ(wires=k % 2)
                    qp.PauliX(wires=j % 2)

            return qp.expval(qp.X(0))

        resources = qp.analyze(circuit, level=0)().resources

        assert resources.quantum_operations["PauliZ"] == 18
        assert resources.quantum_operations["PauliX"] == 12

    def test_loop_concretization_symbolic(self):
        """Test nested dynamic loops."""

        @qp.qjit(autograph=True)
        @qp.qnode(qp.device("null.qubit", wires=8))
        def circuit(n):
            for i in range(n):
                for j in range(i):
                    qp.PauliZ(wires=j % 2)

            return qp.expval(qp.X(0))

        resources = qp.analyze(circuit, level=0)(8).resources

        # Current behaviour is that these loops are *NOT* folded like static loops
        assert not isinstance(resources.quantum_operations["PauliZ"], (int, float))
        assert len(resources.quantum_operations["PauliZ"].vars) == 2

    def test_loop_concretization_with_step(self):
        """Test an outer loop with a step != 1."""
        n = 8

        @qp.qjit(autograph=True)
        @qp.qnode(qp.device("null.qubit", wires=n))
        def circuit():
            for i in range(0, n, 2):
                for j in range(i):
                    qp.PauliZ(wires=j % 2)

            return qp.expval(qp.X(0))

        resources = qp.analyze(circuit, level=0)().resources

        assert resources.quantum_operations["PauliZ"] == 12

    def test_loop_concretization_with_inner_step(self):
        """Test an inner loop with a step != 1."""
        n = 8

        @qp.qjit(autograph=True)
        @qp.qnode(qp.device("null.qubit", wires=n))
        def circuit():
            for i in range(n):
                for j in range(0, i, 2):
                    qp.PauliZ(wires=j % 2)

            return qp.expval(qp.X(0))

        resources = qp.analyze(circuit, level=0)().resources

        assert resources.quantum_operations["PauliZ"] == 16

    def test_loop_concretization_with_lower_bound(self):
        """Test an outer loop with a lower bound."""
        n = 8

        @qp.qjit(autograph=True)
        @qp.qnode(qp.device("null.qubit", wires=n))
        def circuit():
            for i in range(2, n):
                for j in range(i):
                    qp.PauliZ(wires=j % 2)

            return qp.expval(qp.X(0))

        resources = qp.analyze(circuit, level=0)().resources

        assert resources.quantum_operations["PauliZ"] == 27

    def test_loop_concretization_with_inner_lower_bound(self):
        """Test an inner loop with a lower bound."""
        n = 8

        @qp.qjit(autograph=True)
        @qp.qnode(qp.device("null.qubit", wires=n))
        def circuit():
            for i in range(n):
                for j in range(1, i):
                    qp.PauliZ(wires=j % 2)

            return qp.expval(qp.X(0))

        resources = qp.analyze(circuit, level=0)().resources

        assert resources.quantum_operations["PauliZ"] == 21

    def test_loop_concretization_reverse(self):
        """Test concretization on a decrementing loop."""
        n = 8

        @qp.qjit(autograph=True)
        @qp.qnode(qp.device("null.qubit", wires=n))
        def circuit():
            for i in range(n, 0, -1):
                for j in range(i):
                    qp.PauliZ(wires=j % 2)

            return qp.expval(qp.X(0))

        resources = qp.analyze(circuit, level=0)().resources

        # Expect a symbolic value: reverse iteration is not supported for concretization
        assert not isinstance(resources.quantum_operations["PauliZ"], (int, float))

    def test_loop_concretization_static_change(self):
        """Test concretization where the inner loop depends indirectly on the outer loop var."""
        n = 8

        @qp.qjit(autograph=True)
        @qp.qnode(qp.device("null.qubit", wires=n))
        def circuit():
            for i in range(n):
                for j in range(i + 1):  # Note the +1, this is now an expression
                    qp.PauliZ(wires=j % 2)

            return qp.expval(qp.X(0))

        resources = qp.analyze(circuit, level=0)().resources

        # Expect a symbolic value: indirect dependency is not supported for concretization
        assert not isinstance(resources.quantum_operations["PauliZ"], (int, float))

    def test_loop_concretization_multi_dependency(self):
        """Test concretization with a loop that has 2 direct dependencies from inner loops."""
        n = 8

        @qp.qjit(autograph=True)
        @qp.qnode(qp.device("null.qubit", wires=n))
        def circuit():
            for i in range(n):
                for _ in range(i):
                    for k in range(i):  # Depends on outer-most loop
                        qp.PauliZ(wires=k % 2)

            return qp.expval(qp.X(0))

        resources = qp.analyze(circuit, level=0)().resources

        assert resources.quantum_operations.get("PauliZ", 0) == 140

    def test_loop_concretization_multi_level_dependency(self):
        """Test concretization with a loop that jumps back to an outer ancestor,
        skipping two enclosing loops."""
        n = 8

        @qp.qjit(autograph=True)
        @qp.qnode(qp.device("null.qubit", wires=n))
        def circuit():
            for i in range(n):
                for j in range(i):
                    for k in range(j):
                        for _ in range(i):  # Jumps back to the outer-most loop
                            qp.PauliZ(wires=k % 2)

            return qp.expval(qp.X(0))

        resources = qp.analyze(circuit, level=0)().resources

        assert resources.quantum_operations.get("PauliZ", 0) == 322

    def test_loop_concretization_combined(self):
        """Test concretization with all different complexities on loop bounds put together."""
        n = 8

        @qp.qjit(autograph=True)
        @qp.qnode(qp.device("null.qubit", wires=n))
        def circuit():
            for i in range(1, n, 2):
                for j in range(1, i):
                    for k in range(0, j, 2):
                        qp.PauliZ(wires=k % 2)

            return qp.expval(qp.X(0))

        resources = qp.analyze(circuit, level=0)().resources

        assert resources.quantum_operations["PauliZ"] == 20


def test_loop_concretization_no_iters():
    """Test concretization with a loop that has no iterations."""

    @qp.qjit(autograph=True)
    @qp.qnode(qp.device("null.qubit", wires=1))
    def circuit():
        for i in range(0):
            for j in range(i):
                qp.PauliZ(wires=j % 2)
        for i in range(2, 2):
            for j in range(i):
                qp.PauliX(wires=j % 2)

        return qp.expval(qp.X(0))

    resources = qp.analyze(circuit, level=0)().resources

    assert resources.quantum_operations.get("PauliZ", 0) == 0
    assert resources.quantum_operations.get("PauliX", 0) == 0


@pytest.mark.capture
class TestMarkerIntegration:
    """Tests the integration with qp.marker."""

    @pytest.fixture
    def simple_circuit(self):
        """Fixture for a circuit."""

        @qp.qnode(qp.device("lightning.qubit", wires=2))
        def circ():
            qp.RX(1.0, 0)
            qp.RX(2.0, 0)
            qp.RZ(3.0, 1)
            qp.RZ(4.0, 1)
            qp.Hadamard(0)
            qp.Hadamard(0)
            qp.CNOT([0, 1])
            qp.CNOT([0, 1])
            return qp.probs()

        return circ

    def test_multi_marker(self, simple_circuit):
        """Tests that markers work with level=<iterable>."""

        simple_circuit = qp.marker(simple_circuit, "before")
        simple_circuit = qp.transforms.cancel_inverses(simple_circuit)
        simple_circuit = qp.marker(simple_circuit, "between")
        simple_circuit = qp.transforms.merge_rotations(simple_circuit)
        simple_circuit = qp.marker(simple_circuit, "after")

        assert len(simple_circuit.compile_pipeline.markers) == 3

        qjit_circuit = qp.qjit(simple_circuit)

        expected = CircuitSpecs(
            device_name="lightning.qubit",
            num_device_wires=2,
            shots=Shots(None),
            level={0: "before", 1: "between", 2: "after"},
            resources={
                "before": SpecsResources(
                    counts={"RX": 2, "RZ": 2, "Hadamard": 2, "CNOT": 2},
                    measurement_processes={"probs(all wires)": 1},
                    num_wires=2,
                ),
                "between": SpecsResources(
                    counts={"RX": 2, "RZ": 2},
                    measurement_processes={"probs(all wires)": 1},
                    num_wires=2,
                ),
                "after": SpecsResources(
                    counts={"RX": 1, "RZ": 1},
                    measurement_processes={"probs(all wires)": 1},
                    num_wires=2,
                ),
            },
        )

        actual = qp.analyze(qjit_circuit, level=["before", "between", "after"])()

        assert actual == expected

    def test_multi_marker_all(self, simple_circuit):
        """Tests that markers work with level="all-user"."""

        simple_circuit = qp.marker(simple_circuit, "before")
        simple_circuit = qp.transforms.cancel_inverses(simple_circuit)
        simple_circuit = qp.marker(simple_circuit, "between")
        simple_circuit = qp.transforms.merge_rotations(simple_circuit)
        simple_circuit = qp.marker(simple_circuit, "after")

        assert len(simple_circuit.compile_pipeline.markers) == 3

        qjit_circuit = qp.qjit(simple_circuit)

        expected = CircuitSpecs(
            device_name="lightning.qubit",
            num_device_wires=2,
            shots=Shots(None),
            level={0: "before", 1: "between", 2: "after"},
            resources={
                "before": SpecsResources(
                    counts={"RX": 2, "RZ": 2, "Hadamard": 2, "CNOT": 2},
                    measurement_processes={"probs(all wires)": 1},
                    num_wires=2,
                ),
                "between": SpecsResources(
                    counts={"RX": 2, "RZ": 2},
                    measurement_processes={"probs(all wires)": 1},
                    num_wires=2,
                ),
                "after": SpecsResources(
                    counts={"RX": 1, "RZ": 1},
                    measurement_processes={"probs(all wires)": 1},
                    num_wires=2,
                ),
            },
        )

        actual = qp.analyze(qjit_circuit, level="all-user")()

        assert actual == expected

    def test_redundant_marker(self, simple_circuit):
        """Test that two markers on the same level generate the same specs."""

        simple_circuit = partial(qp.marker, label="m0")(simple_circuit)
        simple_circuit = qp.transforms.cancel_inverses(simple_circuit)
        simple_circuit = partial(qp.marker, label="m1")(simple_circuit)
        simple_circuit = partial(qp.marker, label="m1-duplicate")(simple_circuit)

        simple_circuit = qp.qjit(simple_circuit)

        expected = CircuitSpecs(
            device_name="lightning.qubit",
            num_device_wires=2,
            shots=Shots(None),
            level={0: "m0", 1: "m1, m1-duplicate"},
            resources={
                "m0": SpecsResources(
                    counts={"RX": 2, "RZ": 2, "Hadamard": 2, "CNOT": 2},
                    measurement_processes={"probs(all wires)": 1},
                    num_wires=2,
                ),
                "m1, m1-duplicate": SpecsResources(
                    counts={"RX": 2, "RZ": 2},
                    measurement_processes={"probs(all wires)": 1},
                    num_wires=2,
                ),
            },
        )

        with pytest.warns(
            UserWarning,
            match="The 'level' argument has been sorted to be "
            "in ascending order with no duplicate levels.",
        ):
            actual = qp.analyze(simple_circuit, level=["m0", "m1", "m1-duplicate"])()

        assert actual == expected

    def test_marker(self, simple_circuit):
        """Test that qp.marker can be used appropriately."""

        simple_circuit = partial(qp.marker, label="m0")(simple_circuit)
        simple_circuit = qp.transforms.cancel_inverses(simple_circuit)
        simple_circuit = partial(qp.marker, label="m1")(simple_circuit)
        simple_circuit = qp.transforms.merge_rotations(simple_circuit)
        simple_circuit = partial(qp.marker, label="m2")(simple_circuit)

        simple_circuit = qp.qjit(simple_circuit)

        expected = CircuitSpecs(
            device_name="lightning.qubit",
            num_device_wires=2,
            shots=Shots(None),
            level={0: "m0", 1: "m1", 2: "m2"},
            resources={
                "m0": SpecsResources(
                    counts={"RX": 2, "RZ": 2, "Hadamard": 2, "CNOT": 2},
                    measurement_processes={"probs(all wires)": 1},
                    num_wires=2,
                ),
                "m1": SpecsResources(
                    counts={"RX": 2, "RZ": 2},
                    measurement_processes={"probs(all wires)": 1},
                    num_wires=2,
                ),
                "m2": SpecsResources(
                    counts={"RX": 1, "RZ": 1},
                    measurement_processes={"probs(all wires)": 1},
                    num_wires=2,
                ),
            },
        )

        actual = qp.analyze(simple_circuit, level=["m0", "m1", "m2"])()

        assert actual == expected


@pytest.mark.capture
def test_abstract_array_inputs():
    """Test that AbstractArray and AbstractWires can be used with analyze when level!= device."""

    @qp.qjit
    @qp.qnode(qp.device("lightning.qubit", wires=4))
    def c(x, wires):
        @qp.for_loop(x.shape[0])
        def loop(i):
            qp.RX(x[i], wires[i])

        @qp.for_loop(wires.shape[0])
        def loop2(i):
            qp.X(i)

        loop()
        loop2()
        return qp.expval(qp.Z(0))

    s = qp.analyze(c, level=0)(qp.typing.AbstractArray((3,), float), qp.typing.Wire[3])
    assert s.resources.quantum_operations["PauliX"] == 3
    assert s.resources.quantum_operations["RX"] == 3


@pytest.mark.catalyst
class TestAnalyzeAbstractArrayIntegration:
    """Test integration of qjit analyze with abstract arrays."""

    def test_simple_float_arg(self):
        """Test analyze on an array with a simple float arg."""

        @qp.qjit(capture=True, target="mlir")
        @qp.qnode(qp.device("null.qubit", wires=3))
        def c():
            qp.RZ(qp.typing.Float, wires=0)
            return qp.probs(wires=0)

        specs = qp.analyze(c, level=0)()

        assert specs.resources.quantum_operations["RZ"] == 1

    def test_wire_arg(self):
        """Test that abstract wires can be passed in."""

        @qp.qjit(capture=True, target="mlir")
        @qp.qnode(qp.device("null.qubit", wires=3))
        def c():
            qp.CZ(qp.typing.Wire[2])
            return qp.probs(wires=0)

        specs = qp.analyze(c, level=0)()

        assert specs.resources.quantum_operations["CZ"] == 1

    def test_compilation(self):
        """Test that a transform can processed the abstract inputs."""

        @qp.qjit(capture=True, target="mlir")
        @qp.transforms.merge_rotations
        @qp.qnode(qp.device("null.qubit", wires=3))
        def c():
            qp.RZ(qp.typing.Float, wires=0)
            qp.RZ(qp.typing.Float, wires=0)
            return qp.probs(wires=0)

        assert qp.analyze(c, level=0)().resources.quantum_operations["RZ"] == 2
        assert qp.analyze(c, level=1)().resources.quantum_operations["RZ"] == 1

    def test_hybrid_op(self):
        """Test capturing a hybrid op."""

        class HybridOp(qp.core.Operator2):  # pylint: disable=too-few-public-methods

            hybrid_argnames = "op"
            wire_argnames = ()

            def __init__(self, op):
                super().__init__(op=op)

        @qp.qjit(capture=True, target="mlir")
        @qp.qnode(qp.device("null.qubit", wires=1))
        def c():
            HybridOp(qp.RZ(Float, Wire[1]))
            return qp.probs(wires=0)

        r = qp.analyze(c, level=0)().resources

        assert r.quantum_operations == {"HybridOp": 1}

    def test_pytree_input(self):
        """Test the input being in a pytree."""

        class PytreeOp(qp.core.Operator2):  # pylint: disable=too-few-public-methods

            hybrid_argnames = "a"

            def __init__(self, a, wires):  # pylint: disable=useless-parent-delegation
                super().__init__(a, wires)

        @qp.qjit(capture=True, target="mlir")
        @qp.qnode(qp.device("null.qubit", wires=2))
        def c():
            PytreeOp({"a": qp.typing.Float[4, 10], "b": qp.typing.Int[100]}, 0)
            return qp.probs(wires=0)

        assert qp.analyze(c, level=0)().resources.quantum_operations == {"PytreeOp": 1}
