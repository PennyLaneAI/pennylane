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

import pennylane2 as qp
from pennylane2.core.shots import Shots
from pennylane2.core.transforms import Transform
from pennylane2.devices.capabilities import DeviceCapabilities, OperatorProperties
from pennylane2.resource import CircuitSpecs, PBCSpecsResources, SpecsResources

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

        @qp.qjit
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

        @qp.qjit(autograph=True)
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

    def test_nested_symbolic_resources(self):
        """Test that analyze preserves independent symbolic variables for nested dynamic loops
        even when the QNode name sorts after the lifted loop names."""

        @qp.qjit
        @qp.qnode(qp.device("null.qubit", wires=1))
        def nested_circuit(n, m):
            @qp.for_loop(n)
            def outer(_):
                qp.Hadamard(0)

                @qp.for_loop(m)
                def inner(_):
                    qp.PauliX(0)

                inner()

            outer()
            return qp.expval(qp.Z(0))

        resources = qp.analyze(nested_circuit, level=0)(2, 3).resources

        assert resources.is_symbolic
        assert resources.vars == {"a", "b"}

        concrete = resources.subs(a=2, b=3)
        assert not concrete.is_symbolic
        assert concrete.counts == {"Hadamard": 2, "PauliX": 6}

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

        @qp.qjit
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

    @pytest.mark.parametrize(
        "keyword",
        [
            "func",
            "level",
            "original_qnode",
            "qjit",
            "level_to_markers",
            "level_to_name",
            "analysis_pass_name",
            "analysis_pass_kwargs",
        ],
    )
    @pytest.mark.parametrize("use_partial", [False, True])
    def test_keyword_name_clashes(self, keyword, use_partial):
        """Test circuit keywords and partial overrides that match analysis parameters."""

        @qp.qjit(capture=True)
        @qp.qnode(qp.device("null.qubit", wires=1))
        def circuit(angle, **kwargs):
            qp.RX(angle + kwargs[keyword], 0)
            return qp.probs()

        if use_partial:
            analyzed = qp.analyze(partial(circuit, 0.1, **{keyword: 0.2}))
            specs = analyzed(**{keyword: 0.3})
        else:
            specs = qp.analyze(circuit)(0.1, **{keyword: 0.3})

        assert specs.resources.quantum_operations == {"RX": 1}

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

        @Transform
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

        @Transform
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

        @qp.qjit
        @qp.qnode(qp.device("null.qubit", wires=1))
        def circuit():
            DummyOp(wires=0)
            return qp.expval(qp.Z(0))

        # Must not raise catalyst.utils.exceptions.CompileError
        specs = qp.analyze(circuit, level="user")()
        assert specs.resources.counts == {"DummyOp": 1}


@pytest.mark.parametrize("loop_type", ["for", "while"])
@pytest.mark.parametrize("hint_on_body", [False, True])
@pytest.mark.parametrize("resource_method", [qp.analyze, qp.estimate])
class TestLoopHintValidation:
    """Loop hints are validated before resource analysis reaches the compiler."""

    @staticmethod
    def make_circuit(loop_type, hint_on_body, num_iters, extra_hints=None):
        """Construct a circuit with a hint on either the loop or its body."""

        @qp.qjit
        @qp.qnode(qp.device("null.qubit", wires=1))
        def circuit(n):
            if loop_type == "for":
                decorator = qp.for_loop(n)

                def body(_, value):
                    qp.X(0)
                    return value + 1

            else:
                decorator = qp.while_loop(lambda value: value < n)

                def body(value):
                    qp.X(0)
                    return value + 1

            if hint_on_body:
                loop = decorator(qp.hint(body, {"num-iters": num_iters}))
            else:
                loop = qp.hint(decorator(body), {"num-iters": num_iters})
            if extra_hints is not None:
                loop = qp.hint(loop, extra_hints)
            loop(0)
            return qp.probs(wires=0)

        return circuit

    @pytest.mark.parametrize("num_iters", [float("nan"), float("inf"), float("-inf")])
    def test_nonfinite_hint(self, loop_type, hint_on_body, resource_method, num_iters):
        """Nonfinite hints report the hint name and value instead of a JSON error."""
        circuit = self.make_circuit(loop_type, hint_on_body, num_iters)

        with pytest.raises(ValueError, match=f"'num-iters' must be finite, but got {num_iters}"):
            resource_method(circuit)(2)

    @pytest.mark.parametrize("num_iters", [2, 2.5])
    def test_finite_hint(self, loop_type, hint_on_body, resource_method, num_iters):
        """Integer and fractional hints still determine resource counts."""
        circuit = self.make_circuit(loop_type, hint_on_body, num_iters)

        resources = resource_method(circuit)(2).resources

        assert resources.quantum_operations == {"PauliX": 2 if num_iters == 2 else 3}

    @pytest.mark.parametrize("hints", [{}, {"unknown_hint": 1}])
    def test_nonapplicable_hint_preserves_counts(
        self, loop_type, hint_on_body, resource_method, hints
    ):
        """Empty and unrelated hints preserve concrete resource estimates."""
        circuit = self.make_circuit(loop_type, hint_on_body, 7, extra_hints=hints)

        resources = resource_method(circuit)(2).resources

        assert resources.quantum_operations == {"PauliX": 7}
        assert not resources.is_symbolic


@pytest.mark.catalyst
class TestAnalyzeHintIntegration:
    """Test integration of hints with qp.analyze."""

    def test_for_loop_hint_outside(self):
        """Test for_loop hints."""

        @qp.qjit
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

        @qp.qjit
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

        @qp.qjit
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

        @qp.qjit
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

        @qp.qjit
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

        @qp.qjit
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

        @qp.qjit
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
        # pennylane2 fills unhinted with 0 -> (0.7, 0.0, 0.7); catalyst clamps total weight to 1
        assert r.resources.quantum_operations["PauliX"] == 7
        assert r.resources.quantum_operations["PauliZ"] == 0
        assert r.resources.quantum_operations["PauliY"] == 3
        assert r.resources.total_quantum_operations == 10

    def test_cond_low_branch_prob_rounds_resources_up(self):
        """Fractional resources from branch probabilities are rounded up."""

        @qp.qjit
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
