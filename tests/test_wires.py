# Copyright 2018-2020 Xanadu Quantum Technologies Inc.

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
Unit tests for :mod:`pennylane2.wires`.
"""

import re
from types import ModuleType

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import pennylane2 as qp
from pennylane2.allocation import DynamicRegister
from pennylane2.exceptions import WireError
from pennylane2.typing import Wire
from pennylane2.wires import Wires, concatenate_wires


@pytest.fixture(name="array_module", params=["numpy", pytest.param("jax", marks=pytest.mark.jax)])
def array_module_fixture(request: pytest.FixtureRequest) -> ModuleType:
    """Exercise concrete-array behavior consistently across NumPy and JAX."""
    return np if request.param == "numpy" else jnp


class TestWiresConstruction:
    """Normalization and reuse of concrete wire labels."""

    @pytest.mark.parametrize("iterable", [[0, 1, 2], (0, 1, 2), range(3)])
    def test_creation_from_common_iterables(self, iterable):
        """Tests that a Wires object can be created from standard iterable inputs."""

        wires = Wires(iterable)
        assert wires.labels == (0, 1, 2)

    def test_creation_from_wires_object(self):
        """Tests that a Wires object can be created from another Wires object."""

        original = Wires([0, 1, 2])
        wires = Wires(original)
        assert wires is original
        assert wires.labels == (0, 1, 2)

    def test_creation_from_wires_lists(self):
        """Tests that a Wires object can be created from a list of Wires."""

        wires = Wires([Wires([0]), Wires([1]), Wires([2])])
        assert wires.labels == (0, 1, 2)

    @pytest.mark.parametrize("wire", [0, 1, 2, 3, np.int32(4), np.uint32(5), np.array(6)])
    def test_creation_from_single_object(self, wire):
        """Non-negative Python and NumPy integer scalars produce one wire label."""

        wires = Wires(wire)
        assert wires.labels == (int(wire),)
        assert isinstance(wires[0], int)

    @pytest.mark.parametrize("labels", [[], [3, 0, 7]])
    def test_creation_from_generator(self, labels):
        """Single-use iterables retain their labels and order."""
        wires = Wires(label for label in labels)

        assert wires.labels == tuple(labels)

    def test_large_unsigned_integer(self):
        """Unsigned NumPy scalars normalize without signed overflow."""
        label = np.uint64(np.iinfo(np.uint64).max)

        wires = Wires(label)

        assert wires.labels == (int(label),)
        assert isinstance(wires[0], int)


class TestWiresValidation:
    """Invalid scalar, sequence, and nested wire labels."""

    def test_error_if_wires_none(self):
        """Tests that a TypeError is raised if None is given as wires."""
        with pytest.raises(TypeError, match="Must specify a set of wires."):
            Wires(None)

    @pytest.mark.parametrize("nested_wires", [Wires([]), Wires([0, 1])])
    def test_error_for_nested_wires_with_multiple_or_no_labels(self, nested_wires):
        """Only single-label Wires objects can be unwrapped inside a sequence."""
        with pytest.raises(WireError, match="Only Wires of length 1"):
            Wires([nested_wires])

    @pytest.mark.parametrize("wire", [-1, np.int32(-1), np.array(-1), [-1], (0, -1), range(-1, 2)])
    def test_error_for_negative_wire_labels(self, wire):
        """Negative scalar and sequence labels are rejected."""
        with pytest.raises(WireError, match="non-negative integers"):
            Wires(wire)

    @pytest.mark.parametrize("wire", [1.0, "a", "0", object(), [0, "a"], [0, None]])
    def test_error_for_non_integer_wire_labels(self, wire):
        """Arbitrary hashable labels are no longer accepted as wire labels."""
        with pytest.raises(WireError, match="non-negative integers"):
            Wires(wire)

    def test_error_for_nested_sequences(self):
        """A sequence cannot be used as an individual wire label."""
        with pytest.raises(WireError, match="non-negative integers"):
            Wires([[0, 1, 2], [3, 4]])

    @pytest.mark.parametrize("iterable", [[4, 1, 1, 3], (4, 1, 1, 3)])
    def test_error_for_repeated_wires(self, iterable):
        """Tests that a Wires object cannot be created from iterables with repeated indices."""

        with pytest.raises(WireError, match="Wires must be unique"):
            Wires(iterable)

    def test_duplicate_labels_in_generator(self):
        """Uniqueness is checked after a single-use iterable is consumed."""
        with pytest.raises(WireError, match="Wires must be unique"):
            Wires(label for label in [3, 0, 3])

    def test_invalid_label_in_generator(self):
        """An invalid late element cannot escape validation in an iterator."""
        with pytest.raises(WireError, match="non-negative integers"):
            Wires(label for label in [3, 0, -1])


class TestWiresArrays:
    """Concrete array inputs and scalar-array labels."""

    @pytest.mark.parametrize("labels", [0, [], [0], [3, 0, 7]])
    @pytest.mark.parametrize("dtype", ["int32", "uint32"])
    def test_integer_arrays(self, array_module, labels, dtype):
        """Scalar, empty, signed, and unsigned arrays normalize to Python integers."""
        wires = Wires(array_module.array(labels, dtype=dtype))
        expected = (labels,) if isinstance(labels, int) else tuple(labels)

        assert wires.labels == expected
        assert all(isinstance(label, int) for label in wires)
        assert hash(wires) == hash(Wires(expected))

    @pytest.mark.parametrize("dtype", [None, "float32", "complex64", "bool"])
    def test_empty_array_with_non_integer_dtype(self, array_module, dtype):
        """An empty array represents no wires even when its dtype is not integral."""
        assert Wires(array_module.array([], dtype=dtype)) == Wires([])

    def test_mixed_scalar_labels(self, array_module):
        """Scalar arrays inside a Python sequence use the same integer identity."""
        wires = Wires([array_module.array(3), 0, array_module.array(7)])

        assert wires.labels == (3, 0, 7)
        assert all(isinstance(label, int) for label in wires)
        assert hash(wires) == hash(Wires([3, 0, 7]))

    @pytest.mark.parametrize("labels", [-1, [-1], [-1, 0], [0, -1], [0, 1, -1]])
    def test_negative_arrays(self, array_module, labels):
        """Negative scalar and vector labels are rejected at any position."""
        with pytest.raises(WireError, match="non-negative"):
            Wires(array_module.array(labels, dtype="int32"))

    def test_negative_scalar_label_in_sequence(self, array_module):
        """Wrapping a scalar array in a sequence cannot bypass negativity checks."""
        with pytest.raises(WireError, match="non-negative integers"):
            Wires([0, array_module.array(-1)])

    @pytest.mark.parametrize("labels", [0, [0, 1]])
    @pytest.mark.parametrize("dtype", ["float32", "complex64", "bool"])
    def test_non_integer_arrays(self, array_module, labels, dtype):
        """Scalar and vector arrays require an integer dtype."""
        with pytest.raises(WireError, match="Got dtype"):
            Wires(array_module.array(labels, dtype=dtype))

    @pytest.mark.parametrize("dtype", ["float32", "complex64", "bool"])
    def test_non_integer_scalar_label_in_sequence(self, array_module, dtype):
        """Scalar arrays inside sequences must also have integer dtype."""
        with pytest.raises(WireError, match="non-negative integers"):
            Wires([array_module.array(0, dtype=dtype)])

    @pytest.mark.parametrize("shape", [(0, 2), (1, 2), (1, 1, 2), (1, 1, 1, 1)])
    def test_multidimensional_arrays(self, array_module, shape):
        """Only scalar and one-dimensional arrays can specify wire labels."""
        with pytest.raises(WireError, match="single scalar or a 1D vector"):
            Wires(array_module.zeros(shape, dtype=int))

    @pytest.mark.parametrize("multiple_arrays", [False, True])
    def test_non_scalar_label_in_sequence(self, array_module, multiple_arrays):
        """A vector cannot serve as one label in a Python sequence."""
        other = array_module.array([3, 4]) if multiple_arrays else 3

        with pytest.raises(WireError, match="non-negative integers"):
            Wires([array_module.array([0, 1, 2]), other])

    @pytest.mark.parametrize("labels", [[4, 1, 1, 3], [0, 0]])
    def test_repeated_array_labels(self, array_module, labels):
        """Concrete integer arrays must contain unique labels."""
        with pytest.raises(WireError, match="Wires must be unique"):
            Wires(array_module.array(labels))

    @pytest.mark.parametrize("nested_wire", [False, True])
    def test_duplicates_after_normalization(self, array_module, nested_wire):
        """Scalar arrays and unwrapped Wires share ordinary integer identity."""
        first = Wires([0]) if nested_wire else 0

        with pytest.raises(WireError, match="Wires must be unique"):
            Wires([first, array_module.array(0)])


class TestDynamicWires:
    """Dynamic-label identity, mixed inputs, and uniqueness."""

    def test_creation_from_dynamic_wire(self):
        """A single dynamic wire retains its identity."""
        wire = qp.wires.DynamicWire()

        wires = Wires(wire)

        assert wires.labels == (wire,)
        assert wires[0] is wire

    def test_creation_from_dynamic_register(self):
        """Tests that a DynamicRegister is copied into a hashable Wires."""

        reg = DynamicRegister([qp.wires.DynamicWire(), qp.wires.DynamicWire()])
        wires = Wires(reg)
        assert isinstance(wires, Wires)
        assert not isinstance(wires, DynamicRegister)
        assert wires.labels == reg.labels
        _ = hash(wires)

    @pytest.mark.parametrize("container", [list, tuple])
    def test_mixed_labels(self, container):
        """Integer, dynamic, scalar-array, and nested labels retain their order."""
        dynamic = qp.wires.DynamicWire()
        wires = Wires(container([0, dynamic, np.array(3), Wires([7])]))

        assert wires.labels == (0, dynamic, 3, 7)
        assert wires[1] is dynamic

    @pytest.mark.parametrize("same_object", [False, True])
    def test_duplicate_dynamic_labels(self, same_object):
        """Repeated objects and separate objects with the same key are duplicates."""
        wire = qp.wires.DynamicWire()
        other = wire if same_object else qp.wires.DynamicWire(key=wire.key)

        with pytest.raises(WireError, match="Wires must be unique"):
            Wires([wire, other])


@pytest.mark.jax
class TestTracedWires:
    """Trace-time validation and preservation of dynamic labels."""

    @pytest.mark.parametrize("labels", [2, [2, 0]])
    def test_traced_integer_labels(self, labels):
        """Scalar and vector labels can change without Python concretization."""

        def labels_as_array(wire_labels):
            return jnp.stack(Wires(wire_labels).labels)

        compiled = jax.jit(labels_as_array)
        labels = jnp.array(labels, dtype="int32")

        np.testing.assert_array_equal(compiled(labels), labels.reshape(-1))
        np.testing.assert_array_equal(compiled(labels + 1), (labels + 1).reshape(-1))

    @pytest.mark.parametrize("in_sequence", [False, True])
    def test_scalar_tracer_identity(self, in_sequence):
        """Wrapping scalar tracers preserves identity without adding primitives."""

        def identity(wire):
            wires = Wires([wire] if in_sequence else wire)
            assert wires[0] is wire
            return wires[0]

        program = jax.make_jaxpr(identity)(jnp.array(2))

        assert program.jaxpr.eqns == []

    @pytest.mark.parametrize("in_sequence", [False, True])
    @pytest.mark.parametrize("dtype", ["float32", "complex64", "bool"])
    def test_non_integer_scalar_tracers(self, in_sequence, dtype):
        """Dtype validation also applies to tracers wrapped in Python sequences."""

        def labels(wire):
            return Wires([wire] if in_sequence else wire).labels

        with pytest.raises(WireError, match="non-negative integers"):
            jax.make_jaxpr(labels)(jnp.array(0, dtype=dtype))

    def test_multidimensional_tracers(self):
        """A traced array still needs scalar or vector shape."""
        with pytest.raises(WireError, match="single scalar or a 1D vector"):
            jax.make_jaxpr(lambda labels: Wires(labels).labels)(jnp.zeros((1, 2), dtype=int))

    def test_repeated_scalar_tracer(self):
        """Using the same scalar tracer twice violates uniqueness during tracing."""
        with pytest.raises(WireError, match="Wires must be unique"):
            jax.make_jaxpr(lambda wire: Wires([wire, wire]).labels)(jnp.array(0))

    @pytest.mark.capture
    def test_allocated_qubit_tracer(self):
        """An allocated qubit tracer is a single wire label."""

        def circuit():
            with qp.allocate(1) as allocated:
                wire = allocated[0]
                assert Wires(wire)[0] is wire

        jax.make_jaxpr(circuit)()


class TestWiresSequence:
    """Ordered sequence access and label comparisons."""

    def test_indexing_and_slicing(self):
        """Tests the indexing and slicing of Wires objects."""

        iterable = [4, 1, 0, 3]
        wires = Wires(iterable)

        # check single index
        for wire, item in zip(wires, iterable):
            assert wire == item
        # check slicing
        assert wires[:2] == Wires(iterable[:2])

    @pytest.mark.parametrize("iterable", [[4, 1, 0, 3], [9, 10, 11]])
    def test_length(self, iterable):
        """Tests that a Wires object returns the correct length."""

        wires = Wires(iterable)
        assert len(wires) == len(iterable)

    def test_label_property(self):
        """Tests the labels property."""

        labels = [0, 3, 16]
        wires = Wires(labels)

        assert wires.labels == tuple(labels)
        assert wires.labels[1] == 3
        assert wires.labels[2] == 16

    def test_equality(self):
        """Tests that we can compare Wires objects with the '==' and '!=' operators."""

        wires1 = Wires([1, 2, 3])
        wires2 = Wires([3, 2, 1])
        wires3 = Wires([1, 2, 3])
        assert wires1 != wires2
        assert wires1 == wires3

    def test_equal_to_tuple(self):
        assert Wires([1, 2, 3]) == (1, 2, 3)
        assert Wires([1, 2, 3]) != (1, 5, 3)
        assert (1, 5, 3) != Wires([1, 2, 3])

    def test_contains(self):
        """Tests the __contains__() method."""

        wires = Wires([0, 1, 2, 3, Wires([5])])

        assert 0 in wires
        assert 5 in wires
        assert None not in wires
        assert Wires([1]) not in wires
        assert Wires([0, 3]) not in wires
        assert Wires([0, 4]) not in wires

        assert [0, 4] not in wires
        assert [4] not in wires

    def test_contains_wires(self):
        """Tests the dedicated contains_wires() method."""

        wires = Wires([0, 1, 2, 3, 4])

        assert wires.contains_wires(Wires([0, 3]))
        assert wires.contains_wires(Wires([1, 2]))

        assert not wires.contains_wires(0)  # wrong type
        assert not wires.contains_wires([0, 1])  # wrong type
        assert not wires.contains_wires(Wires([4, 5]))  # missing label

    def test_index_method(self):
        """Tests the ``index()`` method."""

        iterable = [4, 1, 0, 3]
        wires = Wires(iterable)
        element = iterable[1]
        # check for non-Wires inputs
        assert wires.index(element) == 1
        # check for Wires inputs
        assert wires.index(Wires([element])) == 1
        # check that Wires of length >1 produce an error
        with pytest.raises(WireError, match="Can only retrieve index"):
            wires.index(Wires([1, 2]))
        # check that error raised when wire does not exist
        with pytest.raises(WireError, match="Wire with label 10 not found"):
            wires.index(Wires([10]))

    def test_indices_method(self):
        """Tests the ``indices()`` method."""

        wires = Wires([4, 0, 1])
        # for Wires inputs
        assert wires.indices(Wires([1, 4])) == [2, 0]
        # for non-Wires inputs
        assert wires.indices([1, 4]) == [2, 0]
        # for integer
        assert wires.indices(1) == [2]


class TestWiresRepresentation:
    """Conversions, representations, and hash caching."""

    def test_representation_and_string(self):
        """Tests the string representation via both __str__ and __repr__."""

        wires_str = str(Wires([1, 2, 3]))
        wires_repr = repr(Wires([1, 2, 3]))
        assert wires_str == "[1, 2, 3]"
        assert wires_repr == "Wires([1, 2, 3])"

    def test_array_representation(self):
        """Tests that Wires object has an array representation."""

        wires = Wires([4, 0, 1])
        array = np.array(wires)
        assert isinstance(array, np.ndarray)
        assert array.shape == (3,)
        for w1, w2 in zip(array, np.array([4, 0, 1])):
            assert w1 == w2

    def test_convert_to_numpy_array(self):
        """Tests that Wires object can be converted to a numpy array."""

        wires = Wires([4, 0, 1])
        array = wires.toarray()
        assert isinstance(array, np.ndarray)
        assert array.shape == (3,)
        for w1, w2 in zip(array, np.array([4, 0, 1])):
            assert w1 == w2

    def test_convert_to_list(self):
        """Tests that Wires object can be converted to a list."""

        wires = Wires([4, 0, 1])
        list_ = wires.tolist()
        assert isinstance(list_, list)
        assert list_ == [4, 0, 1]

    def test_hash_cached(self):
        """Test that the hash of a Wires object is being cached."""
        wires = Wires([0, 1])
        assert wires._hash is None  # pylint: disable=protected-access
        h = hash(wires)
        assert wires._hash == h  # pylint: disable=protected-access

    def test_array_protocol(self, array_module):
        """NumPy and JAX array conversion preserve label order and vector shape."""
        wires = Wires([4, 0, 1])

        array = array_module.asarray(wires)

        assert isinstance(array, array_module.ndarray)
        assert array.shape == (3,)
        np.testing.assert_array_equal(array, [4, 0, 1])


class TestWiresMappingAndSelection:
    """Relabeling, deterministic selection, and subsets."""

    @pytest.mark.parametrize(
        "wires, wire_map, expected",
        [
            (Wires([1, 2]), {1: 4, 2: 5, 3: 3}, Wires([4, 5])),
            (Wires([4, 1]), {4: 0, 1: 3, 7: 9}, Wires([0, 3])),
        ],
    )
    def test_map_method(self, wires, wire_map, expected):
        """Tests the ``map()`` method."""

        assert wires.map(wire_map) == expected

    def test_map_missing_label(self):
        """Every source label must be included in the mapping."""
        with pytest.raises(WireError, match="No mapping for wire label 1"):
            Wires([0, 1]).map({0: 3})

    def test_map_duplicate_targets(self):
        """Distinct source labels cannot map to the same valid integer label."""
        with pytest.raises(WireError, match="Failed to implement wire map"):
            Wires([0, 1]).map({0: 4, 1: 4})

    @pytest.mark.parametrize("label", [-1, "a", 1.5])
    def test_map_rejects_invalid_labels(self, label):
        """Mapping targets must be valid non-negative integer labels."""
        with pytest.raises(WireError, match="Failed to implement wire map"):
            Wires([0]).map({0: label})

    def test_select_random_method(self):
        """Tests the ``select_random()`` method."""

        wires = Wires([4, 0, 1, 5, 6])

        selected = wires.select_random(2)
        assert len(selected) == 2
        assert len(set(selected)) == 2
        assert wires.contains_wires(selected)
        # check that seed makes call deterministic
        assert wires.select_random(4, seed=1) == wires.select_random(4, seed=1)

        with pytest.raises(WireError, match="Cannot sample"):
            wires.select_random(6)

    def test_subset_method(self):
        """Tests the ``subset()`` method."""

        wires = Wires([4, 0, 1, 5, 6])

        assert wires.subset([2, 3, 0]) == Wires([1, 5, 4])
        assert wires.subset(1) == Wires([0])
        assert wires.subset([4, 5, 7], periodic_boundary=True) == Wires([6, 4, 1])
        # if index does not exist
        with pytest.raises(WireError, match="Cannot subset wire at index"):
            wires.subset([10])


class TestWiresSetOperations:
    """Ordered combinations and set-like operations."""

    @pytest.mark.parametrize(
        "method, expected",
        [
            ("union", (0, 2, 3)),
            ("intersection", (2,)),
            ("difference", (0,)),
            ("symmetric_difference", (0, 3)),
        ],
    )
    def test_scalar_array_operands(self, array_module, method, expected):
        """Set operands normalize scalar-array labels before comparing them."""
        wires = Wires([0, 2])
        other = [array_module.array(2), array_module.array(3)]

        result = getattr(wires, method)(other)

        assert result.labels == expected

    @pytest.mark.parametrize(
        "method", ["union", "intersection", "difference", "symmetric_difference"]
    )
    @pytest.mark.parametrize("label", [-1, "3", 1.5])
    def test_invalid_operand_labels(self, method, label):
        """Even labels that would disappear from a set result must be validated."""
        with pytest.raises(WireError, match="non-negative integers"):
            getattr(Wires([0, 2]), method)([label])

    def test_all_wires_normalizes_labels(self, array_module):
        """Combining registers deduplicates labels using their normalized identity."""
        registers = [[0, array_module.array(2)], [Wires([2]), array_module.array(3)]]

        assert Wires.all_wires(registers).labels == (0, 2, 3)

    def test_add_two_wires_objects(self):
        """Tests that wires objects add correctly."""
        wires1 = Wires([4, 0, 1])
        wires2 = Wires([1, 2])
        assert wires1 + wires2 == Wires([4, 0, 1, 2])

    def test_add_wires_object_with_iterable(self):
        """Tests that wires objects add correctly."""
        wires1 = [4, 0, 1]
        wires2 = Wires([1, 2])
        assert wires1 + wires2 == Wires([4, 0, 1, 2])
        assert wires2 + wires1 == Wires([1, 2, 4, 0])

    def test_add_wires_with_inbuilt_sum(self):
        """Tests that wires objects add correctly using sum()."""
        wires1 = [4, 0, 1]
        wires2 = Wires([1, 2])
        assert sum([wires1, wires2], Wires([])) == Wires([4, 0, 1, 2])

    @pytest.mark.jax
    def test_concatenate_empty_wires_with_jax_array(self):
        """An empty Wires operand keeps a concatenated JAX wire array integral."""
        for array_wires in ([], [0, 1]):
            jax_wires = jnp.array(array_wires, dtype=int)
            for result in (
                concatenate_wires(Wires([]), jax_wires),
                concatenate_wires(jax_wires, Wires([])),
            ):
                assert jnp.issubdtype(result.dtype, jnp.integer)
                assert Wires(result) == Wires(array_wires)

    def test_set_of_wires(self):
        """Tests that a set() of wires is formed correctly."""

        wires = Wires([0, 1, 2])
        list_of_wires = [Wires([1]), Wires([1]), Wires([1, 2, 3]), Wires([4])]

        assert set(wires) == {0, 1, 2}
        assert set(list_of_wires) == {Wires([1]), Wires([1, 2, 3]), Wires([4])}

    def test_all_wires_method(self):
        """Tests the ``all_wires()`` method."""

        wires1 = Wires([2, 1, 3])
        wires2 = Wires([1, 4, 5, 2])
        wires3 = Wires([6, 5])

        new_wires = Wires.all_wires([wires1, wires2, wires3])
        assert new_wires.labels == (2, 1, 3, 4, 5, 6)

        new_wires = Wires.all_wires([wires1, wires2, wires3], sort=True)
        assert new_wires.labels == (1, 2, 3, 4, 5, 6)
        assert Wires.all_wires([[3, 4], [8, 5]]).labels == (3, 4, 8, 5)
        assert Wires.all_wires(w for w in ([3, 4], [8, 5])).labels == (3, 4, 8, 5)

    def test_shared_wires_method(self):
        """Tests the ``shared_wires()`` method."""

        wires1 = Wires([4, 0, 1])
        wires2 = Wires([3, 0, 4])
        wires3 = Wires([4, 0])
        res = Wires.shared_wires([wires1, wires2, wires3])
        assert res == Wires([4, 0])

        res = Wires.shared_wires([wires2, wires1, wires3])
        assert res == Wires([0, 4])

        with pytest.raises(WireError, match="Expected a Wires object"):
            Wires.shared_wires([[3, 4], [8, 5]])

    def test_unique_wires_method(self):
        """Tests the ``unique_wires()`` method."""

        wires1 = Wires([4, 0, 1])
        wires2 = Wires([3, 0, 4])
        wires3 = Wires([4, 0])
        res = Wires.unique_wires([wires1, wires2, wires3])
        assert res == Wires([1, 3])

        res = Wires.unique_wires([wires2, wires1, wires3])
        assert res == Wires([3, 1])

        with pytest.raises(WireError, match="Expected a Wires object"):
            Wires.unique_wires([[2, 1], [8, 5]])

    @pytest.mark.parametrize(
        "wire_a, wire_b, expected",
        [
            (Wires([0, 1]), Wires([2, 3]), Wires([0, 1, 2, 3])),
            (Wires([0, 1]), [2, 3], Wires([0, 1, 2, 3])),
            ([], Wires([1, 2, 3]), Wires([1, 2, 3])),
            ({4, 5}, Wires([1, 2, 3]), Wires([1, 2, 3, 4, 5])),
            (Wires([1, 2]), Wires([1, 2, 3]), Wires([1, 2, 3])),
        ],
    )
    def test_union(self, wire_a, wire_b, expected):
        """
        Test the union operation (|) between two Wires objects.
        """
        assert wire_a | wire_b == expected
        assert wire_b | wire_a == expected

    @pytest.mark.parametrize(
        "wire_a, wire_b, expected",
        [
            (Wires([0, 1, 2]), Wires([2, 3, 4]), Wires([2])),
            (Wires([1, 2, 3]), Wires([]), Wires([])),
            (Wires([1, 2, 3]), [], Wires([])),
            (Wires([1, 2, 3]), 4, Wires([])),
            (Wires([1, 2, 3]), {3}, Wires([3])),
            (Wires([1, 2, 3]), Wires([1, 2, 3, 4]), Wires([1, 2, 3])),
        ],
    )
    def test_intersection(self, wire_a, wire_b, expected):
        """
        Test the intersection operation (&) between two Wires objects.
        """
        assert wire_a & wire_b == expected
        assert wire_b & wire_a == expected

    @pytest.mark.parametrize(
        "wire_a, wire_b, expected",
        [
            (Wires([0, 1, 2, 3]), Wires([2, 3, 4]), Wires([0, 1])),
            (Wires([1, 2, 3]), Wires([]), Wires([1, 2, 3])),
            (Wires([1, 2, 3]), Wires([1, 2, 3, 4]), Wires([])),
            (Wires([1, 2, 3]), [], Wires([1, 2, 3])),
            ([1, 2, 3], Wires([]), Wires([1, 2, 3])),
            ([], Wires([]), Wires([])),
            (Wires([]), [], Wires([])),
        ],
    )
    def test_difference(self, wire_a, wire_b, expected):
        """
        Test the difference operation (-) between two Wires objects.
        """
        assert wire_a - wire_b == expected

    @pytest.mark.parametrize(
        "wire_a, wire_b, expected",
        [
            (Wires([0, 1, 2]), Wires([2, 3, 4]), Wires([0, 1, 3, 4])),
            ([0, 1, 2], Wires([2, 3, 4]), Wires([0, 1, 3, 4])),
            (Wires([0, 1, 2]), [2, 3, 4], Wires([0, 1, 3, 4])),
            (Wires([]), Wires([1, 2, 3]), Wires([1, 2, 3])),
            (Wires([1, 2, 3]), Wires([1, 2, 3]), Wires([])),
        ],
    )
    def test_symmetric_difference(self, wire_a, wire_b, expected):
        """
        Test the symmetric difference operation (^) between two Wires objects.
        """
        assert wire_a ^ wire_b == expected

    @pytest.mark.parametrize(
        "wire_a, wire_b, wire_c, wire_d, expected",
        [
            (
                Wires([0, 1]),
                Wires([2, 3]),
                Wires([4, 5]),
                Wires([6, 7]),
                Wires([0, 1, 2, 3, 4, 5, 6, 7]),
            ),
            (Wires([0, 1]), Wires([1, 2]), Wires([2, 3]), Wires([3, 4]), Wires([0, 1, 2, 3, 4])),
            (Wires([]), Wires([1, 2]), Wires([2, 3]), Wires([3, 4, 5]), Wires([1, 2, 3, 4, 5])),
        ],
    )
    def test_multiple_union(self, wire_a, wire_b, wire_c, wire_d, expected):
        """
        Test the union operation (|) with multiple Wires objects.
        """
        result = wire_a | wire_b | wire_c | wire_d
        assert result == expected
        assert wire_a.union(wire_b.union(wire_c.union(wire_d))) == expected

    def test_complex_operation(self):
        """
        Test a complex operation involving multiple set operations.
        This test combines union, intersection, difference, and symmetric difference operations.
        """
        wire_a = Wires([0, 1, 2, 3])
        wire_b = Wires([2, 3, 4, 5])
        wire_c = Wires([4, 5, 6, 7])
        wire_d = Wires([6, 7, 8, 9])

        # ((A ∪ B) ∩ (C ∪ D)) ^ ((A - D) ∪ (C - B))
        result = ((wire_a | wire_b) & (wire_c | wire_d)) ^ ((wire_a - wire_d) | (wire_c - wire_b))
        assert (wire_a | wire_b) & (wire_c | wire_d) == Wires([4, 5])
        assert (wire_a - wire_d) | (wire_c - wire_b) == Wires([0, 1, 2, 3, 6, 7])

        expected = Wires([0, 1, 2, 3, 4, 5, 6, 7])
        assert result == expected


@pytest.mark.jax
class TestWiresPytrees:
    """Serialization of native, array, and dynamic labels."""

    @pytest.mark.parametrize("source", [1, np.array([0, 1, 2]), [0, 1, 2], (0, 1, 2), range(3)])
    def test_wires_pytree(self, source):
        """Test that Wires class supports the PyTree flattening interface"""
        wires = Wires(source)
        wires_flat, tree = jax.tree_util.tree_flatten(wires)
        wires2 = jax.tree_util.tree_unflatten(tree, wires_flat)
        assert isinstance(wires2, Wires), f"{wires2} is not Wires"
        assert wires == wires2, f"{wires} != {wires2}"

    @pytest.mark.parametrize("array_indices", [(), (0,), (1,), (0, 1, 2, 3)])
    @pytest.mark.parametrize("pytree_library", ["jax", "pennylane2"])
    def test_wires_pytree_with_array_leaves(self, array_indices, pytree_library):
        """Test that unflattening wire pytrees with leaves containing scalar arrays
        is possible and correct."""
        pytrees = jax.tree if pytree_library == "jax" else qp.pytrees

        wires = Wires([0, 1, 2, 3])
        leaves, structure = pytrees.flatten(wires)
        inner_arr_leaves = [
            jnp.array(label, dtype=int) if index in array_indices else label
            for index, label in enumerate(leaves)
        ]
        if pytree_library == "jax":
            unflattened_wires = pytrees.unflatten(structure, inner_arr_leaves)
        else:
            unflattened_wires = pytrees.unflatten(inner_arr_leaves, structure)

        assert wires == unflattened_wires
        assert Wires.all_wires([unflattened_wires]) == wires

    @pytest.mark.parametrize("labels", [0, [], [0], [0, 1, 2]])
    def test_array_input_round_trip(self, array_module, labels):
        """Concrete scalar and vector arrays round-trip after normalization."""
        wires = Wires(array_module.array(labels, dtype=int))

        leaves, structure = jax.tree_util.tree_flatten(wires)
        restored = jax.tree_util.tree_unflatten(structure, leaves)

        assert isinstance(restored, Wires)
        assert restored.labels == wires.labels

    @pytest.mark.parametrize("library", ["jax", "pennylane2"])
    def test_dynamic_label_round_trip(self, library):
        """Pytree reconstruction keeps the identity of dynamic wire labels."""
        dynamic = qp.wires.DynamicWire()
        wires = Wires([0, dynamic])
        if library == "jax":
            leaves, structure = jax.tree_util.tree_flatten(wires)
            restored = jax.tree_util.tree_unflatten(structure, leaves)
        else:
            leaves, structure = qp.pytrees.flatten(wires)
            restored = qp.pytrees.unflatten(leaves, structure)

        assert restored == wires
        assert restored[1] is dynamic
        assert hash(restored) == hash(wires)


class TestAbstractWiresIntegration:
    """Abstract wire counts and concrete-label integration."""

    def test_AbstractWires_handled(self):
        """Test that AbstractWires are left untouched."""

        aw = qp.typing.AbstractWires(3)
        assert Wires(aw) == aw

    def test_pass_in_abstract_wires(self):
        """Test that if AbstractWires is passed to Wires, it is returned unchanged."""

        assert Wires(qp.typing.Wire[4]) == qp.typing.Wire[4]

    def test_unsubscripted_wire_raises(self):
        """Test that unsubscripted ``Wire`` cannot be used as a wire argument."""

        with pytest.raises(TypeError, match="'Wire' cannot be used on its own"):
            _ = Wires(Wire)

    def test_all_wires_with_abstract(self):
        """Tests that ``all_wires`` unions concrete and abstract wires."""
        assert Wires.all_wires([Wires([0, 1]), Wire[3]]) == Wire[5]
        assert Wires.all_wires([Wire[2], Wire[4]]) == Wire[6]
        assert Wires.all_wires([Wires([0, 1]), Wires([1, 2]), Wire[3]]) == Wire[6]
        assert Wires.all_wires([Wire[2], Wires([0, 2, 6]), Wire[3]]) == Wire[8]
        assert Wires.all_wires([Wires([0]), Wire[-1]]) == Wire[-1]
        assert Wires.all_wires([Wire[6], Wire[-1]]) == Wire[-1]

    def test_addition(self):
        """Test for addition with AbstractWires."""

        assert Wires([0]) + Wire[-1] == Wire[-1]
        assert Wire[-1] + Wires([0]) == Wire[-1]

        assert Wires([0]) + Wire[4] == Wire[5]
        assert Wire[10] + Wires([0, 1]) == Wire[12]

        assert Wire[-1] + Wire[2] == Wire[-1]

    def test_class_index(self):
        """Test that indexing the class raises."""
        with pytest.raises(
            TypeError,
            match=re.escape("Wires[3]' is not supported syntax. Did you mean"),
        ):
            _ = Wires[3]

        with pytest.raises(
            TypeError,
            match=re.escape("Wires[Ellipsis]' is not supported syntax. Did you mean"),
        ):
            _ = Wires[...]
