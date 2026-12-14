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
"""Unit tests for the JSON parsing helpers for the specs transform"""

import copy
import warnings

import pytest

from pennylane2.resource import PBCSpecsResources, SpecsResources
from pennylane2.resource.expression import Expression
from pennylane2.resource.parsing import (
    _convert_to_subclass,
    _generate_display_name_for_symbolic_var,
    _mlir_resources_to_specs_resources,
    parse_resources_json,
)


def _make_fn_entry(
    *,
    qnode: bool = False,
    ops: dict[str, int] | None = None,
    dynamic_calls: dict[str, str] | None = None,
    num_qubits: int = 0,
    **metadata,
) -> dict:
    """Create a minimal Catalyst analysis-pass JSON entry for testing."""
    return {
        "classical_instructions": {},
        "extended_fields": {},
        "function_calls": {"dynamic": dynamic_calls or {}, "static": {}},
        "measurement_processes": {},
        "metadata": {
            "auto_qubit_management": False,
            "device_name": "NullQubit" if qnode else "",
            "has_branches": False,
            "qnode": qnode,
            **metadata,
        },
        "num_qubits": {"alloc": num_qubits, "arg": 0, "total": num_qubits},
        "quantum_operations": {"1": ops} if ops else {},
    }


def test_generate_display_name_for_symbolic_var():
    display_names = {}

    assert _generate_display_name_for_symbolic_var("x", display_names) == "a"
    assert _generate_display_name_for_symbolic_var("y", display_names) == "b"
    assert _generate_display_name_for_symbolic_var("x", display_names) == "a"
    assert display_names == {"x": "a", "y": "b"}


class TestAnalysisPassConversion:
    @pytest.fixture
    def example_loop_analysis_pass_result(self) -> dict[str, dict]:
        """
        This test uses a snapshot from a real result of the resource analysis pass from the following snippet:

        :: code-block:: python

            @qp.qjit(autograph=True)
            @qp.qnode(qp.device("lightning.qubit", wires=10))
            def circuit(x):
                qp.Hadamard(wires=0)
                for _ in range(2):
                    qp.Hadamard(wires=0)
                    for _ in range(3):
                        qp.PauliZ(wires=0)
                    for _ in range(x):
                        qp.PauliX(wires=0)
                return qp.expval(qp.PauliZ(0))

            res = qp.analyze(circuit, level=0)(x=5)
        """

        return {
            "circuit": {
                "classical_instructions": {
                    "arith.constant": 5,
                    "func.return": 1,
                    "scf.for": 1,
                    "tensor.from_elements": 1,
                },
                "extended_fields": {},
                "function_calls": {"dynamic": {}, "static": {"for_loop_2": 2}},
                "measurement_processes": {"expval(PauliZ)": 1},
                "metadata": {
                    "auto_qubit_management": False,
                    "device_name": "LightningSimulator",
                    "has_branches": False,
                    "qnode": True,
                },
                "num_qubits": {"alloc": 10, "arg": 0, "total": 10},
                "quantum_operations": {"1": {"Hadamard": 1}},
            },
            "dyn_for_loop_1": {
                "classical_instructions": {"scf.yield": 1},
                "extended_fields": {},
                "function_calls": {"dynamic": {}, "static": {}},
                "measurement_processes": {},
                "metadata": {
                    "auto_qubit_management": None,
                    "device_name": "",
                    "has_branches": False,
                    "qnode": False,
                },
                "num_qubits": {"alloc": 0, "arg": 0, "total": 0},
                "quantum_operations": {"1": {"PauliX": 1}},
            },
            "for_loop_1": {
                "classical_instructions": {"scf.yield": 1},
                "extended_fields": {},
                "function_calls": {"dynamic": {}, "static": {}},
                "measurement_processes": {},
                "metadata": {
                    "auto_qubit_management": None,
                    "device_name": "",
                    "has_branches": False,
                    "qnode": False,
                },
                "num_qubits": {"alloc": 0, "arg": 0, "total": 0},
                "quantum_operations": {"1": {"PauliZ": 1}},
            },
            "for_loop_2": {
                "classical_instructions": {
                    "arith.index_cast": 1,
                    "scf.for": 2,
                    "scf.yield": 1,
                    "tensor.extract": 1,
                },
                "extended_fields": {},
                "function_calls": {
                    "dynamic": {"dyn_for_loop_1": "0xf30441eef5432233"},
                    "static": {"for_loop_1": 3},
                },
                "measurement_processes": {},
                "metadata": {
                    "auto_qubit_management": None,
                    "device_name": "",
                    "has_branches": False,
                    "qnode": False,
                },
                "num_qubits": {"alloc": 0, "arg": 0, "total": 0},
                "quantum_operations": {"1": {"Hadamard": 1}},
            },
        }

    def test_parse_resources_json(self, example_loop_analysis_pass_result):
        actual = parse_resources_json(example_loop_analysis_pass_result)

        var = _generate_display_name_for_symbolic_var("a", {})

        assert actual == [
            SpecsResources(
                counts={"Hadamard": 3, "PauliX": Expression({(var,): 2}), "PauliZ": 6},
                measurement_processes={"expval(PauliZ)": 1},
                num_wires=10,
                circuit_depth=None,
            ),
        ]

    @pytest.mark.parametrize("fn_name", ["circuit", "dyn_for_loop_1"])
    def test_parse_resources_json_warns_for_branches(
        self, example_loop_analysis_pass_result, fn_name
    ):
        example_loop_analysis_pass_result[fn_name]["metadata"]["has_branches"] = True

        with pytest.warns(UserWarning, match="branches"):
            parse_resources_json(example_loop_analysis_pass_result)

    def test_parse_resources_json_warns_for_self_recursion(self, example_loop_analysis_pass_result):
        example_loop_analysis_pass_result["circuit"]["function_calls"]["static"]["circuit"] = 1

        with pytest.warns(UserWarning, match="recursion"):
            parse_resources_json(example_loop_analysis_pass_result)

    def test_parse_resources_json_warns_for_paired_recursion(
        self, example_loop_analysis_pass_result
    ):
        example_loop_analysis_pass_result["for_loop_1"]["function_calls"]["static"][
            "for_loop_2"
        ] = 1
        example_loop_analysis_pass_result["for_loop_2"]["function_calls"]["static"][
            "for_loop_1"
        ] = 1

        with pytest.warns(UserWarning, match="recursion"):
            parse_resources_json(example_loop_analysis_pass_result)

    def test_parse_resources_json_warns_for_auto_management(
        self, example_loop_analysis_pass_result
    ):
        example_loop_analysis_pass_result["circuit"]["metadata"]["auto_qubit_management"] = True

        with pytest.warns(UserWarning, match="automatic qubit management"):
            parse_resources_json(example_loop_analysis_pass_result)

    def test_parse_resources_json_misc(self, example_loop_analysis_pass_result):
        """Extra tests for features that aren't tested in the main test"""

        # Force both a PPR and PPM to exist
        example_loop_analysis_pass_result["circuit"]["quantum_operations"]["3"] = {}
        example_loop_analysis_pass_result["circuit"]["quantum_operations"]["3"]["PPR-pi/2"] = 1
        example_loop_analysis_pass_result["circuit"]["quantum_operations"]["3"]["PPM"] = 1
        example_loop_analysis_pass_result["circuit"]["quantum_operations"]["1"]["PauliMeasure"] = 2

        # Force a measurement inside a subroutine
        example_loop_analysis_pass_result["dyn_for_loop_1"]["measurement_processes"] = {}
        example_loop_analysis_pass_result["dyn_for_loop_1"]["measurement_processes"][
            "expval(PauliZ)"
        ] = 1

        var = _generate_display_name_for_symbolic_var("a", {})
        actual = parse_resources_json(example_loop_analysis_pass_result)

        assert actual == [
            SpecsResources(
                counts={
                    "Hadamard": 3,
                    "PPM-w1": 2,
                    "PPM-w3": 1,
                    "PPR-pi/2-w3": 1,
                    "PauliX": Expression({(var,): 2}),
                    "PauliZ": 6,
                },
                measurement_processes={"expval(PauliZ)": Expression({(var,): 2, (): 1})},
                num_wires=10,
                circuit_depth=None,
            ),
        ]

    def test_same_op_name_multiple_widths(self):
        """A single op name at multiple qubit widths must accumulate in counts,
        not overwrite. Regression for the 'Inconsistent counts' ValueError."""
        actual = parse_resources_json(
            {
                "circuit": {
                    "classical_instructions": {},
                    "metadata": {
                        "auto_qubit_management": False,
                        "device_name": "NullQubit",
                        "has_branches": False,
                        "qnode": True,
                    },
                    "measurement_processes": {},
                    "num_qubits": {
                        "alloc": 4,
                        "arg": 0,
                        "total": 4,
                    },
                    "quantum_operations": {
                        "1": {"Hadamard": 2},
                        "2": {"MultiControlledX": 5},
                        "3": {"MultiControlledX": 7},
                    },
                    "function_calls": {"dynamic": {}, "static": {}},
                    "extended_fields": {},
                }
            }
        )

        assert actual == [
            SpecsResources(
                counts={"Hadamard": 2, "MultiControlledX": 12},
                measurement_processes={},
                num_wires=4,
                circuit_depth=None,
            )
        ]

    def test_mlir_resources_to_specs_resources(self, example_loop_analysis_pass_result):
        fn_resources = {}
        display_names = {}
        _mlir_resources_to_specs_resources(
            example_loop_analysis_pass_result,
            focus="dyn_for_loop_1",
            fn_resources=fn_resources,
            display_names=display_names,
        )
        assert fn_resources["dyn_for_loop_1"] == SpecsResources(
            counts={"PauliX": 1},
            measurement_processes={},
            num_wires=0,
            circuit_depth=None,
        )

        # This should should also resolve the recursive call to for_loop_1
        _mlir_resources_to_specs_resources(
            example_loop_analysis_pass_result,
            focus="for_loop_2",
            fn_resources=fn_resources,
            display_names=display_names,
        )

        assert fn_resources["for_loop_1"] == SpecsResources(
            counts={"PauliZ": 1},
            measurement_processes={},
            num_wires=0,
            circuit_depth=None,
        )

        assert len(display_names) == 1
        var_name = next(iter(display_names.values()))

        a = fn_resources["for_loop_2"]
        b = SpecsResources(
            counts={"PauliZ": 3, "Hadamard": 1, "PauliX": Expression({(var_name,): 1})},
            measurement_processes={},
            num_wires=0,
            circuit_depth=None,
        )

        assert a == b

    def test_extra_depth_info(self, example_loop_analysis_pass_result):
        """Test that PBC depth information is correctly extracted from the analysis pass result."""
        example_loop_analysis_pass_result["for_loop_2"]["extended_fields"]["pbc_depth"] = {
            "any_commuting_depth": 5,
            "qubit_disjoint_depth": 0,
        }
        example_loop_analysis_pass_result["for_loop_1"]["extended_fields"]["pbc_depth"] = {
            "any_commuting_depth": 2,
            "qubit_disjoint_depth": 3,
        }

        actual = parse_resources_json(example_loop_analysis_pass_result)

        var = _generate_display_name_for_symbolic_var("a", {})

        expected = [
            PBCSpecsResources(
                counts={"Hadamard": 3, "PauliX": Expression({(var,): 2}), "PauliZ": 6},
                measurement_processes={"expval(PauliZ)": 1},
                num_wires=10,
                any_commuting_depth=22,
                qubit_disjoint_depth=18,
            ),
        ]

        assert actual == expected

    def test_unknown_extended_fields(self, example_loop_analysis_pass_result):
        """Test that unknown extended fields are ignored with a warning."""
        example_loop_analysis_pass_result["for_loop_2"]["extended_fields"]["unknown_field"] = {
            "some_key": 42
        }
        example_loop_analysis_pass_result["circuit"]["extended_fields"]["unknown_field"] = {
            "foo": 15
        }

        with pytest.warns(
            UserWarning,
            match="Resource analysis detected unknown extended fields in the resource data:",
        ):
            res = parse_resources_json(example_loop_analysis_pass_result)

        assert "unknown_field" in res[0].extra

        # The sub-function call is not expected to propagate since how to do this is undefined
        assert "some_key" not in res[0].extra["unknown_field"]

        # The top-level unknown field should be preserved
        assert "foo" in res[0].extra["unknown_field"]
        assert res[0].extra["unknown_field"]["foo"] == 15

    @pytest.mark.parametrize("qnode_first", [False, True])
    def test_nested_dynamic_loops_preserve_independent_symbols(self, qnode_first):
        """Nested dynamic loops must preserve independent symbolic variables regardless of JSON key order."""
        entries = [
            ("dyn_for_loop_1", _make_fn_entry(ops={"PauliX": 1})),
            (
                "dyn_for_loop_2",
                _make_fn_entry(
                    ops={"Hadamard": 1},
                    dynamic_calls={"dyn_for_loop_1": "0x1111111111111111"},
                ),
            ),
            (
                "nested_circuit",
                _make_fn_entry(
                    qnode=True,
                    num_qubits=1,
                    dynamic_calls={"dyn_for_loop_2": "0x2222222222222222"},
                ),
            ),
        ]
        if qnode_first:
            entries = [entries[2], entries[0], entries[1]]

        (res,) = parse_resources_json(dict(entries))

        assert res.vars == frozenset({"a", "b"})
        assert res.quantum_operations == {
            "Hadamard": Expression({("a",): 1}),
            "PauliX": Expression({("a", "b"): 1}),
        }
        assert res.subs(a=2, b=3).quantum_operations == {"Hadamard": 2, "PauliX": 6}

    @pytest.mark.parametrize("main_first", [False, True])
    def test_qnode_calling_qnode_preserves_independent_symbols(self, main_first):
        """A QNode dynamically calling another QNode keeps distinct symbols regardless of top-level key order."""
        entries = [
            (
                "a_helper",
                _make_fn_entry(
                    qnode=True,
                    ops={"Hadamard": 1},
                    dynamic_calls={"dyn_for_loop_1": "0x1111111111111111"},
                ),
            ),
            ("dyn_for_loop_1", _make_fn_entry(ops={"PauliX": 1})),
            (
                "z_main",
                _make_fn_entry(
                    qnode=True,
                    num_qubits=1,
                    dynamic_calls={"a_helper": "0x2222222222222222"},
                ),
            ),
        ]
        if main_first:
            entries.reverse()
            main_res, helper_res = parse_resources_json(dict(entries))
        else:
            helper_res, main_res = parse_resources_json(dict(entries))

        assert helper_res.vars == frozenset({"a"})
        assert helper_res.quantum_operations == {
            "Hadamard": 1,
            "PauliX": Expression({("a",): 1}),
        }
        assert main_res.vars == frozenset({"a", "b"})
        assert main_res.quantum_operations == {
            "Hadamard": Expression({("a",): 1}),
            "PauliX": Expression({("a", "b"): 1}),
        }

    def test_independent_qnodes_start_symbols_independently(self):
        """Independent QNodes in the same JSON each start their symbolic variables at 'a'."""
        data = {
            "dyn_for_loop_1": _make_fn_entry(ops={"PauliX": 1}),
            "dyn_for_loop_2": _make_fn_entry(ops={"PauliZ": 1}),
            "qnode_1": _make_fn_entry(
                qnode=True,
                num_qubits=1,
                dynamic_calls={"dyn_for_loop_1": "0x1111111111111111"},
            ),
            "qnode_2": _make_fn_entry(
                qnode=True,
                num_qubits=1,
                dynamic_calls={"dyn_for_loop_2": "0x2222222222222222"},
            ),
        }

        res1, res2 = parse_resources_json(data)

        assert res1.vars == frozenset({"a"})
        assert res2.vars == frozenset({"a"})
        assert res1.subs(a=5).quantum_operations == {"PauliX": 5}
        assert res2.subs(a=5).quantum_operations == {"PauliZ": 5}

    def test_unreachable_non_qnode_ignored(self):
        """Unreachable non-QNode entries must not consume symbolic names or trigger warnings."""
        data = {
            "a_unused": _make_fn_entry(
                dynamic_calls={"a_unused_loop": "0x9999999999999999"},
                has_branches=True,
                auto_qubit_management=True,
            ),
            "a_unused_loop": _make_fn_entry(ops={"PauliZ": 1}),
            "circuit": _make_fn_entry(
                qnode=True,
                num_qubits=1,
                dynamic_calls={"dyn_for_loop_1": "0x1111111111111111"},
            ),
            "dyn_for_loop_1": _make_fn_entry(ops={"PauliX": 1}),
        }
        data["a_unused"]["function_calls"]["static"]["a_unused"] = 1

        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            (res,) = parse_resources_json(data)

        assert res.vars == frozenset({"a"})
        assert res.quantum_operations == {"PauliX": Expression({("a",): 1})}


class TestConvertToSubclass:
    """Unit tests for the _convert_to_subclass function."""

    def test_convert_to_pbc(self):
        """Test that _convert_to_subclass correctly converts a SpecsResources to a PBCSpecsResources."""
        pbc_data = {"pbc_depth": {"any_commuting_depth": 22, "qubit_disjoint_depth": 18}}

        res = SpecsResources(
            counts={"Hadamard": 3, "PauliX": 2, "PauliZ": 6},
            measurement_processes={"expval(PauliZ)": 1},
            num_wires=10,
            circuit_depth=5,
            extra=copy.deepcopy(pbc_data),
        )

        converted = _convert_to_subclass(res)

        assert isinstance(converted, PBCSpecsResources)
        assert converted.counts == res.counts
        assert converted.measurement_processes == res.measurement_processes
        assert converted.num_wires == res.num_wires
        assert converted.circuit_depth == res.circuit_depth
        assert converted.any_commuting_depth == pbc_data["pbc_depth"]["any_commuting_depth"]
        assert converted.qubit_disjoint_depth == pbc_data["pbc_depth"]["qubit_disjoint_depth"]
        assert "any_commuting_depth" not in converted.extra
        assert "qubit_disjoint_depth" not in converted.extra

        assert res.extra == pbc_data  # Ensure the original extra data is unchanged

    def test_convert_rounds_floats(self):
        """Test that _convert_to_subclass rounds float counts and measurement processes to integers."""
        res = SpecsResources(
            counts={"Hadamard": Expression({("x",): 1.2, (): 1.5}), "PauliX": 2.2, "PauliZ": 6.9},
            measurement_processes={"expval(PauliZ)": 1.5},
            num_wires=10.00000000000001,  # Test that precision errors don't ceil
            circuit_depth=5.9,
        )

        converted = _convert_to_subclass(res)

        assert isinstance(converted, SpecsResources)
        assert converted.counts == {
            "Hadamard": Expression({("x",): 1.2, (): 2}),
            "PauliX": 3,
            "PauliZ": 7,
        }
        assert converted.measurement_processes == {"expval(PauliZ)": 2}
        assert converted.num_wires == 10
        assert converted.circuit_depth == 6
