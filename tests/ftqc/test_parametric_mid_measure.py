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
"""Unit tests for parametric mid-circuit measurements"""

from functools import partial

import numpy as np
import pytest

import pennylane2 as qp
from pennylane2.devices.qubit import measure as apply_qubit_measurement
from pennylane2.exceptions import QuantumFunctionError
from pennylane2.ftqc import (
    ParametricMidMeasure,
    XMidMeasure,
    YMidMeasure,
    cond_measure,
    diagonalize_mcms,
    measure_arbitrary_basis,
    measure_x,
    measure_y,
)
from pennylane2.ops import MeasurementValue, MidMeasure
from pennylane2.wires import Wires

pytestmark = pytest.mark.pl2do(
    reason="Parametric mid-circuit measurements have not yet been migrated to Operator2 [sc-130033]."
)


class TestParametricMidMeasure:
    """Tests for the parametric mid-circuit measurement class in an arbitrary basis"""

    def test_hash(self):
        """Test that the hash for `ParametricMidMeasure` is defined correctly."""
        m1 = ParametricMidMeasure(Wires(0), angle=1.23, meas_uid="m1", plane="XY")
        m2 = ParametricMidMeasure(Wires(1), angle=1.23, meas_uid="m1", plane="XY")
        m3 = ParametricMidMeasure(Wires(0), angle=2.45, meas_uid="m1", plane="XY")
        m4 = ParametricMidMeasure(Wires(0), angle=1.23, meas_uid="m2", plane="XY")
        m5 = ParametricMidMeasure(Wires(0), angle=1.23, meas_uid="m1", plane="YZ")
        m6 = ParametricMidMeasure(Wires(0), angle=1.23, meas_uid="m1", plane="ZX")
        m7 = ParametricMidMeasure(Wires(0), angle=1.23, meas_uid="m1", plane="XY")

        assert hash(m1) != hash(m2)
        assert hash(m1) != hash(m3)
        assert hash(m1) != hash(m4)
        assert hash(m1) != hash(m5)
        assert hash(m1) != hash(m6)
        assert hash(m1) == hash(m7)

    def test_flatten_unflatten(self):
        """Test that we can flatten and unflatten the ParametricMidMeasure"""

        op = ParametricMidMeasure(Wires(0), angle=1.23, meas_uid="m1", plane="XY")
        data, metadata = op._flatten()  # pylint: disable=protected-access

        assert hash(metadata)  # metadata must be hashable

        # pylint: disable-next=protected-access
        unflattened_op = ParametricMidMeasure._unflatten(data, metadata)
        assert hash(op) == hash(unflattened_op)

    @pytest.mark.jax
    def test_flatten_unflatten_jax(self):
        """Test that jax.tree_util can flatten and unflatten the ParametricMidMeasure"""

        import jax

        op = ParametricMidMeasure(Wires(0), angle=1.23, meas_uid="m1", plane="XY")

        leaves, struct = jax.tree_util.tree_flatten(op)
        unflattened_op = jax.tree_util.tree_unflatten(struct, leaves)

        assert hash(op) == hash(unflattened_op)

    @pytest.mark.parametrize(
        "plane, angle, wire, expected",
        [
            ("XY", 1.2, 0, "measure_xy(wires=[0], angle=1.2)"),
            ("ZX", 1.2, 0, "measure_zx(wires=[0], angle=1.2)"),
            ("YZ", 1.2, 0, "measure_yz(wires=[0], angle=1.2)"),
            ("XY", np.pi, 0, "measure_xy(wires=[0], angle=3.141592653589793)"),
            ("XY", 2.345, 1, "measure_xy(wires=[1], angle=2.345)"),
        ],
    )
    def test_repr(self, plane, angle, wire, expected):
        """Test the repr for ParametricMidMeasure is correct"""
        mp = ParametricMidMeasure(wires=Wires([wire]), angle=angle, plane=plane)
        assert repr(mp) == expected

    @pytest.mark.parametrize(
        "plane, postselect, reset, expected",
        [
            ("XY", None, False, "┤↗ˣʸ├"),
            ("XY", None, True, "┤↗ˣʸ│  │0⟩"),
            ("XY", 0, False, "┤↗ˣʸ₀├"),
            ("XY", 0, True, "┤↗ˣʸ₀│  │0⟩"),
            ("XY", 1, False, "┤↗ˣʸ₁├"),
            ("XY", 1, True, "┤↗ˣʸ₁│  │0⟩"),
            ("ZX", None, False, "┤↗ᶻˣ├"),
            ("ZX", None, True, "┤↗ᶻˣ│  │0⟩"),
            ("ZX", 0, False, "┤↗ᶻˣ₀├"),
            ("ZX", 0, True, "┤↗ᶻˣ₀│  │0⟩"),
            ("ZX", 1, False, "┤↗ᶻˣ₁├"),
            ("ZX", 1, True, "┤↗ᶻˣ₁│  │0⟩"),
            ("YZ", None, False, "┤↗ʸᶻ├"),
            ("YZ", None, True, "┤↗ʸᶻ│  │0⟩"),
            ("YZ", 0, False, "┤↗ʸᶻ₀├"),
            ("YZ", 0, True, "┤↗ʸᶻ₀│  │0⟩"),
            ("YZ", 1, False, "┤↗ʸᶻ₁├"),
            ("YZ", 1, True, "┤↗ʸᶻ₁│  │0⟩"),
        ],
    )
    def test_label_no_decimals(self, plane, postselect, reset, expected):
        """Test that the label for a ParametricMidMeasure is correct"""
        mp = ParametricMidMeasure(
            Wires([0]), angle=1.23, postselect=postselect, reset=reset, plane=plane
        )

        label = mp.label()
        assert label == expected

    @pytest.mark.parametrize(
        "decimals, postselect, expected",
        [
            (2, None, "┤↗ˣʸ(0.79)├"),
            (2, 0, "┤↗ˣʸ(0.79)₀├"),
            (4, None, "┤↗ˣʸ(0.7854)├"),
            (4, 0, "┤↗ˣʸ(0.7854)₀├"),
        ],
    )
    def test_label_with_decimals(self, decimals, postselect, expected):
        """Test that the label for a ParametricMidMeasure is correct when
        decimals are specified in the label function"""
        mp = ParametricMidMeasure(Wires([0]), angle=np.pi / 4, postselect=postselect, plane="XY")

        label = mp.label(decimals=decimals)
        assert label == expected

    @pytest.mark.parametrize(
        "plane, measurement_angle, corresponding_obs",
        [
            # XY measurements
            ("XY", 0, qp.X(0)),
            ("XY", np.pi / 4, qp.X(0) + qp.Y(0)),
            ("XY", np.pi / 2, qp.Y(0)),
            ("XY", 3 * np.pi / 4, qp.Y(0) - qp.X(0)),
            ("XY", np.pi, -qp.X(0)),
            ("XY", 5 * np.pi / 4, -qp.X(0) - qp.Y(0)),
            ("XY", -3 * np.pi / 4, -qp.X(0) - qp.Y(0)),
            # ZX measurements
            ("ZX", 0, qp.Z(0)),
            ("ZX", np.pi / 4, qp.X(0) + qp.Z(0)),
            ("ZX", np.pi / 2, qp.X(0)),
            ("ZX", 3 * np.pi / 4, qp.X(0) - qp.Z(0)),
            ("ZX", np.pi, -qp.Z(0)),
            ("ZX", 5 * np.pi / 4, -qp.X(0) - qp.Z(0)),
            ("ZX", -3 * np.pi / 4, -qp.X(0) - qp.Z(0)),
            # YZ measurements
            ("YZ", 0, qp.Z(0)),
            ("YZ", np.pi / 4, -qp.Y(0) + qp.Z(0)),
            ("YZ", np.pi / 2, -qp.Y(0)),
            ("YZ", 3 * np.pi / 4, -qp.Y(0) - qp.Z(0)),
            ("YZ", np.pi, -qp.Z(0)),
            ("YZ", 5 * np.pi / 4, qp.Y(0) - qp.Z(0)),
            ("YZ", -3 * np.pi / 4, qp.Y(0) - qp.Z(0)),
        ],
    )
    def test_diagonalizing_gates(self, plane, measurement_angle, corresponding_obs):
        """Test that diagonalizing a parametrized mid-circuit measurement and measuring
        in the computational basis corresponds to the expected observable"""

        dev = qp.device("default.qubit")

        @diagonalize_mcms
        @qp.qnode(dev, mcm_method="tree-traversal")
        def circ(state, angle):
            qp.StatePrep(state, wires=0)
            mp = ParametricMidMeasure([0], angle=angle, plane=plane)
            assert mp.has_diagonalizing_gates
            return qp.expval(qp.Z(0))

        input_state = np.random.random(2) + 1j * np.random.random(2)
        input_state = input_state / np.linalg.norm(input_state)

        res = circ(input_state, measurement_angle)

        expected_res = apply_qubit_measurement(qp.expval(corresponding_obs), input_state)
        if isinstance(corresponding_obs, qp.ops.Sum):
            expected_res = expected_res / np.sqrt(2)

        assert np.allclose(res, expected_res)

    def test_invalid_plane_raises_error(self):
        """Test that an error is raised at diagonalization if a plane other than
        XY, YZ, or ZX are passed."""

        mp = ParametricMidMeasure([0], angle=1.23, plane="AB")

        with pytest.raises(NotImplementedError, match="plane not implemented"):
            mp.diagonalizing_gates()


class TestMidMeasureXAndY:
    """Tests for the mid-circuit measurement class in the X and Y basis"""

    @pytest.mark.parametrize("mp_class, angle", [(XMidMeasure, 0), (YMidMeasure, np.pi / 2)])
    def test_attributes(self, mp_class, angle):
        """Test that the XMidMeasure and YMidMeasure have the expected attributes for a ParametricMidMeasure"""

        mp = mp_class(Wires(0))

        assert isinstance(mp, ParametricMidMeasure)
        assert mp.angle == angle
        assert mp.plane == "XY"

    @pytest.mark.parametrize("mp_class, angle", [(XMidMeasure, 0), (YMidMeasure, np.pi / 2)])
    def test_hash(self, mp_class, angle):
        """Test that the hash for XMidMeasure and YMidMeasure are defined correctly."""
        m1 = mp_class(Wires(0), meas_uid="m1")
        m2 = mp_class(Wires(2), meas_uid="m1")
        m3 = mp_class(Wires(0), meas_uid="m2")
        m4 = ParametricMidMeasure(Wires(0), angle=angle, meas_uid="m1", plane="XY")
        m5 = mp_class(Wires(0), meas_uid="m1")

        assert hash(m1) != hash(m2)
        assert hash(m1) != hash(m3)
        assert hash(m1) != hash(m4)
        assert hash(m1) == hash(m5)

    @pytest.mark.parametrize("mp_class", [XMidMeasure, YMidMeasure])
    def test_flatten_unflatten(self, mp_class):
        """Test that we can flatten and unflatten the ParametricMidMeasure"""

        op = mp_class(Wires(0), meas_uid="m1")
        data, metadata = op._flatten()  # pylint: disable=protected-access

        assert hash(metadata)  # metadata must be hashable

        unflattened_op = mp_class._unflatten(data, metadata)  # pylint: disable=protected-access
        assert hash(op) == hash(unflattened_op)

    @pytest.mark.jax
    @pytest.mark.parametrize("mp_class", [XMidMeasure, YMidMeasure])
    def test_flatten_unflatten_jax(self, mp_class):
        """Test that jax.tree_util can flatten and unflatten the ParametricMidMeasure"""

        import jax

        op = mp_class(Wires(0), meas_uid="m1")

        leaves, struct = jax.tree_util.tree_flatten(op)
        unflattened_op = jax.tree_util.tree_unflatten(struct, leaves)

        assert hash(op) == hash(unflattened_op)

    @pytest.mark.parametrize(
        "wire, expected",
        [(0, "measure_x(wires=[0])"), (1, "measure_x(wires=[1])"), (8, "measure_x(wires=[8])")],
    )
    def test_repr_x(self, wire, expected):
        """Test the repr for XMidMeasure is correct"""
        mp = XMidMeasure(wires=Wires([wire]))
        assert repr(mp) == expected

    @pytest.mark.parametrize(
        "wire, expected",
        [(0, "measure_y(wires=[0])"), (1, "measure_y(wires=[1])"), (8, "measure_y(wires=[8])")],
    )
    def test_repr_y(self, wire, expected):
        """Test the repr for YMidMeasure is correct"""
        mp = YMidMeasure(wires=Wires([wire]))
        assert repr(mp) == expected

    @pytest.mark.parametrize(
        "postselect, reset, expected",
        [
            (None, False, "┤↗ˣ├"),
            (None, True, "┤↗ˣ│  │0⟩"),
            (0, False, "┤↗ˣ₀├"),
            (0, True, "┤↗ˣ₀│  │0⟩"),
            (1, False, "┤↗ˣ₁├"),
            (1, True, "┤↗ˣ₁│  │0⟩"),
        ],
    )
    def test_label_x(self, postselect, reset, expected):
        """Test that the label for a XMidMeasure is correct"""
        mp = XMidMeasure(Wires([0]), postselect=postselect, reset=reset)
        label = mp.label()
        assert label == expected

    @pytest.mark.parametrize(
        "postselect, reset, expected",
        [
            (None, False, "┤↗ʸ├"),
            (None, True, "┤↗ʸ│  │0⟩"),
            (0, False, "┤↗ʸ₀├"),
            (0, True, "┤↗ʸ₀│  │0⟩"),
            (1, False, "┤↗ʸ₁├"),
            (1, True, "┤↗ʸ₁│  │0⟩"),
        ],
    )
    def test_label_y(self, postselect, reset, expected):
        """Test that the label for a YMidMeasure is correct"""
        mp = YMidMeasure(Wires([0]), postselect=postselect, reset=reset)
        label = mp.label()
        assert label == expected

    def test_diagonalizing_gates_x(self):
        """Test that diagonalizing a XMidMeasure and measuring in the computational
        basis corresponds to the expected observable"""

        dev = qp.device("default.qubit")

        @diagonalize_mcms
        @qp.qnode(dev, mcm_method="tree-traversal")
        def circ(state):
            qp.StatePrep(state, wires=0)
            mp = XMidMeasure([0])
            assert mp.has_diagonalizing_gates
            return qp.expval(qp.Z(0))

        rng = np.random.default_rng(seed=111)
        input_state = rng.random(2) + 1j * rng.random(2)
        input_state = input_state / np.linalg.norm(input_state)

        res = circ(input_state)

        expected_res = apply_qubit_measurement(qp.expval(qp.X(0)), input_state)

        assert np.allclose(res, expected_res)
        assert XMidMeasure([0]).diagonalizing_gates() == [qp.H(0)]

    def test_diagonalizing_gates_y(self):
        """Test that diagonalizing a YMidMeasure and measuring in the computational
        basis corresponds to the expected observable"""

        dev = qp.device("default.qubit")

        @diagonalize_mcms
        @qp.qnode(dev, mcm_method="tree-traversal")
        def circ(state):
            qp.StatePrep(state, wires=0)
            mp = YMidMeasure([0])
            assert mp.has_diagonalizing_gates
            return qp.expval(qp.Z(0))

        rng = np.random.default_rng(seed=111)
        input_state = rng.random(2) + 1j * rng.random(2)
        input_state = input_state / np.linalg.norm(input_state)

        res = circ(input_state)

        expected_res = apply_qubit_measurement(qp.expval(qp.Y(0)), input_state)

        assert np.allclose(res, expected_res)
        assert YMidMeasure([0]).diagonalizing_gates() == [qp.adjoint(qp.S(0)), qp.H(0)]


class TestMeasureFunctions:
    """Test that the measure functions (measure_arbitrary_basis, measure_x, and
    measure_y) behave as expected"""

    @pytest.mark.parametrize("wire", [0, 2])
    @pytest.mark.parametrize("angle", [1.2, -0.4])
    @pytest.mark.parametrize("plane", ["XY", "YZ", "XZ"])
    @pytest.mark.parametrize("reset", [True, False])
    @pytest.mark.parametrize("postselect", [None, 0, 1])
    def test_measure_arbitrary_basis(self, wire, angle, plane, reset, postselect):
        """Test that measure_arbitrary_basis queues the expected ParametricMidMeasure
        and returns a linked MeasurementValue"""

        with qp.queuing.AnnotatedQueue() as q:
            m = measure_arbitrary_basis(
                wire, angle=angle, plane=plane, reset=reset, postselect=postselect
            )

        # a single op is queued
        tape = qp.tape.QuantumScript.from_queue(q)
        assert len(tape.operations) == 1
        op = tape.operations[0]

        # that op is stored as the measurement on the returned MeasurementValue
        assert isinstance(m, MeasurementValue)
        assert m.measurements == [op]

        # the op is the expected ParametricMidMeasure
        assert isinstance(op, ParametricMidMeasure)
        assert op.angle == angle
        assert op.wires == Wires([wire])
        assert op.plane == plane
        assert op.reset == reset
        assert op.postselect == postselect

    @pytest.mark.parametrize("wire", [0, 2])
    @pytest.mark.parametrize("reset", [True, False])
    @pytest.mark.parametrize("postselect", [None, 0, 1])
    def test_measure_x(self, wire, reset, postselect):
        """Test that measure_arbitrary_basis queues the expected XMidMeasure
        and returns a linked MeasurementValue"""

        with qp.queuing.AnnotatedQueue() as q:
            m = measure_x(wire, reset=reset, postselect=postselect)

        # a single op is queued
        tape = qp.tape.QuantumScript.from_queue(q)
        assert len(tape.operations) == 1
        op = tape.operations[0]

        # that op is stored as the measurement on the returned MeasurementValue
        assert isinstance(m, MeasurementValue)
        assert m.measurements == [op]

        # the op is the expected ParametricMidMeasure
        assert isinstance(op, XMidMeasure)
        assert op.wires == Wires([wire])
        assert op.reset == reset
        assert op.postselect == postselect

    @pytest.mark.parametrize("wire", [0, 2])
    @pytest.mark.parametrize("reset", [True, False])
    @pytest.mark.parametrize("postselect", [None, 0, 1])
    def test_measure_y(self, wire, reset, postselect):
        """Test that measure_arbitrary_basis queues the expected YMidMeasure
        and returns a linked MeasurementValue"""

        with qp.queuing.AnnotatedQueue() as q:
            m = measure_y(wire, reset=reset, postselect=postselect)

        # a single op is queued
        tape = qp.tape.QuantumScript.from_queue(q)
        assert len(tape.operations) == 1
        op = tape.operations[0]

        # that op is stored as the measurement on the returned MeasurementValue
        assert isinstance(m, MeasurementValue)
        assert m.measurements == [op]

        # the op is the expected ParametricMidMeasure
        assert isinstance(op, YMidMeasure)
        assert op.wires == Wires([wire])
        assert op.reset == reset
        assert op.postselect == postselect

    @pytest.mark.parametrize(
        "func", [partial(measure_arbitrary_basis, angle=-0.8, plane="XY"), measure_x, measure_y]
    )
    def test_error_is_raised_if_too_many_wires(self, func):
        """Test that a QuanutmFunctionError is raised if too many wires are passed"""

        with pytest.raises(
            QuantumFunctionError,
            match="Only a single qubit can be measured in the middle of the circuit",
        ):
            func([0, 1])

    @pytest.mark.capture
    @pytest.mark.parametrize(
        "func", [partial(measure_arbitrary_basis, angle=-0.8, plane="XY"), measure_x, measure_y]
    )
    def test_error_is_raised_if_too_many_wires_capture(self, func):
        """Test that a QuanutmFunctionError is raised if too many wires are passed when using capture"""

        with pytest.raises(
            QuantumFunctionError,
            match="Only a single qubit can be measured in the middle of the circuit",
        ):
            func([0, 1])

    @pytest.mark.parametrize("reset", [True, False])
    @pytest.mark.parametrize("postselect", [0, 1, None])
    def test_measure_z_dispatches_to_measure(self, reset, postselect):
        """Test that the measurement in the computational basis calls the standard
        PennyLane MCM class, and passes through the arguments"""

        m = qp.ftqc.measure_z(0, reset=reset, postselect=postselect)

        assert isinstance(m, MeasurementValue)

        assert len(m.measurements) == 1

        mp = m.measurements[0]
        assert mp.reset == reset
        assert mp.postselect == postselect
        assert isinstance(mp, MidMeasure)

    @pytest.mark.capture
    @pytest.mark.parametrize(
        "meas_func, angle, plane", [(measure_x, 0.0, "XY"), (measure_y, np.pi / 2, "XY")]
    )
    @pytest.mark.parametrize(
        "wire, reset, postselect", ((2, True, None), (3, False, 0), (0, True, 1))
    )
    # pylint: disable-next=too-many-arguments
    def test_x_and_y_with_program_capture(self, meas_func, angle, plane, wire, reset, postselect):
        """Test that the measure_ functions are captured as expected"""
        import jax

        def circ():
            m = meas_func(wire, reset=reset, postselect=postselect)
            qp.cond(m, qp.X, qp.Y)(0)
            return qp.expval(qp.Z(2))

        plxpr = jax.make_jaxpr(circ)()

        # measurement is captured as epxected
        assert plxpr.eqns[0].primitive.name == "measure_in_basis"
        assert plxpr.eqns[0].params["plane"] == plane
        assert plxpr.eqns[0].params["postselect"] == postselect
        assert plxpr.eqns[0].params["reset"] == reset

        # parameters held in invars
        assert jax.numpy.isclose(angle, plxpr.eqns[0].invars[0].val)
        assert jax.numpy.isclose(wire, plxpr.eqns[0].invars[1].val)

        # measurement value is assigned and passed forward
        assert plxpr.eqns[1].primitive.name == "cond"
        assert plxpr.eqns[1].invars[0] == plxpr.eqns[0].outvars[0]
        invar_aval = plxpr.eqns[1].params["jaxpr_branches"][0].invars[0].aval
        assert invar_aval.dtype == jax.numpy.int64
        assert invar_aval.shape == ()

    @pytest.mark.capture
    @pytest.mark.parametrize("angle, plane", [(1.23, "XY"), (1.5707, "YZ"), (-0.34, "ZX")])
    @pytest.mark.parametrize(
        "wire, reset, postselect", ((2, True, None), (3, False, 0), (0, True, 1))
    )
    @pytest.mark.parametrize("angle_type", ["float", "numpy", "jax"])
    def test_arbitrary_basis_with_program_capture(  # pylint: disable=too-many-arguments
        self, angle, plane, wire, reset, postselect, angle_type
    ):
        """Test that the measure_ functions are captured as expected"""
        import jax
        import networkx as nx

        if angle_type == "numpy":
            angle = np.array(angle)
        elif angle_type == "jax":
            angle = jax.numpy.array(angle)

        def circ():
            m = measure_arbitrary_basis(
                wire, angle=angle, plane=plane, reset=reset, postselect=postselect
            )
            qp.cond(m, qp.X, qp.Y)(0)
            qp.ftqc.make_graph_state(nx.grid_graph((4,)), [0, 1, 2, 3])
            return qp.expval(qp.Z(2))

        plxpr = jax.make_jaxpr(circ)()
        assert plxpr.eqns[0].primitive.name == "measure_in_basis"
        assert plxpr.eqns[0].params["plane"] == plane
        assert plxpr.eqns[0].params["postselect"] == postselect
        assert plxpr.eqns[0].params["reset"] == reset
        outvar_aval = plxpr.eqns[0].outvars[0].aval
        assert outvar_aval.shape == ()
        assert outvar_aval.dtype == jax.numpy.bool

        # dynamic parameters held in invars for numpy, and consts for jax
        if "jax" in angle_type:
            assert jax.numpy.isclose(angle, plxpr.consts[0])
        else:
            assert jax.numpy.isclose(angle, plxpr.eqns[0].invars[0].val)

        # Wires captured as invars
        assert jax.numpy.allclose(wire, plxpr.eqns[0].invars[1].val)

        assert plxpr.eqns[1].primitive.name == "cond"
        invar_aval = plxpr.eqns[1].params["jaxpr_branches"][0].invars[0].aval
        assert invar_aval.shape == ()
        assert invar_aval.dtype == jax.numpy.int64

    @pytest.mark.capture
    @pytest.mark.parametrize(
        "func, kwargs",
        [
            (measure_x, {"wires": 2}),
            (measure_y, {"wires": 2}),
            (measure_arbitrary_basis, {"wires": 2, "angle": 1.2, "plane": "XY"}),
        ],
    )
    def test_calling_functions_with_capture_enabled(self, func, kwargs):
        """Test that the functions can still be called and return a measurement value
        with capture enabled."""

        m = func(**kwargs)
        assert isinstance(m, MeasurementValue)


class TestDrawParametricMidMeasure:
    @pytest.mark.parametrize(
        "mp_class, expected_label",
        [(ParametricMidMeasure, "XY"), (XMidMeasure, "X"), (YMidMeasure, "Y")],
    )
    def test_draw_mpl_label(self, mp_class, expected_label):
        """Test that the plane label is added to the MCM in a mpl drawing"""

        from matplotlib import pyplot as plt

        dev = qp.device("default.qubit", wires=2)

        if mp_class == ParametricMidMeasure:
            args = {"wires": Wires([0]), "angle": np.pi / 4, "plane": "XY"}
        else:
            args = {"wires": Wires([0])}

        @qp.qnode(dev)
        def circ():
            mp_class(**args)
            return qp.expval(qp.Z(0))

        _, ax = qp.draw_mpl(circ)()
        assert len(ax.texts) == 2  # one wire label, 1 box label on the MCM
        assert ax.texts[0].get_text() == "0"
        assert ax.texts[1].get_text() == expected_label

        plt.close()

    @pytest.mark.parametrize(
        "mp_class, expected_label",
        [(ParametricMidMeasure, "XY"), (XMidMeasure, "X"), (YMidMeasure, "Y")],
    )
    def test_draw_mpl_reset(self, mp_class, expected_label):
        """Test that the reset is added after the MCM as expected in a mpl drawing"""

        from matplotlib import pyplot as plt

        dev = qp.device("default.qubit", wires=2)

        if mp_class == ParametricMidMeasure:
            args = {"wires": Wires([0]), "angle": np.pi / 4, "plane": "XY"}
        else:
            args = {"wires": Wires([0])}

        @qp.qnode(dev)
        def circ():
            mp_class(**args, reset=True)
            return qp.expval(qp.Z(0))

        _, ax = qp.draw_mpl(circ)()
        assert len(ax.texts) == 3  # one wire label, 1 box label on the MCM, one reset box

        assert ax.texts[0].get_text() == "0"
        assert ax.texts[1].get_text() == expected_label
        assert ax.texts[2].get_text() == "|0⟩"

        plt.close()

    @pytest.mark.parametrize(
        "mp_class, expected_string",
        [
            (ParametricMidMeasure, "0: ──┤↗ˣʸ(0.79)├─┤  <Z>"),
            (XMidMeasure, "0: ──┤↗ˣ├─┤  <Z>"),
            (YMidMeasure, "0: ──┤↗ʸ├─┤  <Z>"),
        ],
    )
    def test_text_drawer(self, mp_class, expected_string):
        """Test that the text drawer works as expected"""

        dev = qp.device("default.qubit", wires=2)

        if mp_class == ParametricMidMeasure:
            args = {"wires": Wires([0]), "angle": np.pi / 4, "plane": "XY"}
        else:
            args = {"wires": Wires([0])}

        @qp.qnode(dev, mcm_method="tree-traversal")
        def circ():
            mp_class(**args)
            return qp.expval(qp.Z(0))

        assert qp.draw(circ)() == expected_string


class TestDiagonalizeMCMs:
    def test_diagonalize_mcm_with_no_parametrized_mcms(self):
        """Test that the diagonalize_mcms transform leaves standard operations
        and MidMeasure on the tape untouched"""

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(1.2, 0)
            m = qp.measure(0)
            qp.cond(m, qp.RY, qp.RX)(1.2, 0)

        original_tape = qp.tape.QuantumScript.from_queue(q)
        (new_tape,), _ = diagonalize_mcms(qp.tape.QuantumScript.from_queue(q))
        assert qp.equal(original_tape, new_tape)

    def test_diagonalize_mcm_transform(self):
        """Test that the diagonalize_mcm transform works as expected on a tape
        containing ParametricMidMeasures"""

        tape = qp.tape.QuantumScript(
            [qp.RY(np.pi / 4, 0), ParametricMidMeasure(Wires([0]), angle=np.pi, plane="XY")]
        )
        diagonalizing_gates = tape.operations[1].diagonalizing_gates()

        (new_tape,), _ = diagonalize_mcms(tape)
        assert len(new_tape.operations) == 4

        assert new_tape.operations[1] == diagonalizing_gates[0]
        assert new_tape.operations[2] == diagonalizing_gates[1]

        assert isinstance(new_tape.operations[3], MidMeasure)
        assert not isinstance(new_tape.operations[3], ParametricMidMeasure)
        assert new_tape.operations[3].wires == tape.operations[1].wires

    @pytest.mark.parametrize("postselect", [None, 0, 1])
    def test_diagonalize_mcm_transform_preserves_postselect(self, postselect):
        """Test that the diagonalize_mcm transform preserves postselet on a diagonalized MCM"""

        op = ParametricMidMeasure(Wires([0]), angle=np.pi, plane="XY", postselect=postselect)
        tape = qp.tape.QuantumScript([op])
        (new_tape,), _ = diagonalize_mcms(tape)

        assert isinstance(new_tape.operations[-1], MidMeasure)
        assert new_tape.operations[-1].postselect == postselect

    @pytest.mark.parametrize("reset", [True, False])
    def test_diagonalize_mcm_transform_preserves_reset(self, reset):
        """Test that the diagonalize_mcm transform preserves reset on a diagonalized MCM"""

        op = ParametricMidMeasure(Wires([0]), angle=np.pi, plane="XY", reset=reset)
        tape = qp.tape.QuantumScript([op])
        (new_tape,), _ = diagonalize_mcms(tape)

        assert isinstance(new_tape.operations[-1], MidMeasure)
        assert new_tape.operations[-1].reset == reset

    def test_diagonalize_conditional_mcms(self):
        """Test that the diagonalize_mcm transform works as expected on a tape
        conditionally applying two ParametricMidMeasures as the true and false
        condition respectively"""

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(1.2, 0)
            m = qp.measure(0)
            cond_measure(
                m == 1,
                partial(measure_arbitrary_basis, angle=1.2),
                partial(measure_arbitrary_basis, angle=-1.2),
            )(wires=2, plane="XY")

        original_tape = qp.tape.QuantumScript.from_queue(q)
        diag_gates_true = ParametricMidMeasure(
            Wires([2]), angle=1.2, plane="XY"
        ).diagonalizing_gates()
        diag_gates_false = ParametricMidMeasure(
            Wires([2]), angle=-1.2, plane="XY"
        ).diagonalizing_gates()

        (new_tape,), _ = diagonalize_mcms(qp.tape.QuantumScript.from_queue(q))
        assert len(new_tape.operations) == 7
        measurement = new_tape.operations[6]

        # conditional diagonalizing gates for the true_cond measurement
        original_meas = original_tape.operations[2]
        for gate, expected_base in zip(new_tape.operations[2:4], diag_gates_true):
            assert isinstance(gate, qp.ops.Conditional)
            assert gate.base == expected_base
            assert gate.wires == original_meas.wires
            assert gate.meas_val.measurements == original_meas.meas_val.measurements
            assert gate.meas_val.processing_fn == original_meas.meas_val.processing_fn

        # conditional diagonalizing gates for the false_cond measurement
        original_meas = original_tape.operations[3]
        for gate, expected_base in zip(new_tape.operations[4:6], diag_gates_false):
            assert isinstance(gate, qp.ops.Conditional)
            assert gate.base == expected_base
            assert gate.wires == original_meas.wires
            assert gate.meas_val.measurements == original_meas.meas_val.measurements
            assert gate.meas_val.processing_fn == original_meas.meas_val.processing_fn

        # diagonalized ParametricMidMeasure
        assert isinstance(measurement, MidMeasure)
        assert not isinstance(measurement, ParametricMidMeasure)

    def test_diagonalizing_mcm_used_as_cond(self):
        """Test that the measurements in a ``MeasurementValue`` passed to
        qp.cond are updated when those measurements are replaced by the
        diagonalize_mcms transform."""

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(1.2, 0)
            mp = ParametricMidMeasure(0, angle=1.2, plane="YZ")
            mv = MeasurementValue([mp], processing_fn=lambda v: v)
            # using qp.cond and conditionally applying a gate
            qp.cond(mv == 0, partial(qp.RX, 1.2), partial(qp.RX, 2.4))(wires=2)

        original_tape = qp.tape.QuantumScript.from_queue(q)
        old_mp = original_tape.operations[1]
        assert isinstance(old_mp, ParametricMidMeasure)

        # expected ops: RX, diagonalizing gate, new_mp, conditional RX, conditional RX
        (new_tape,), _ = diagonalize_mcms(original_tape)
        assert len(new_tape.operations) == 5

        new_mp = new_tape.operations[2]
        assert not isinstance(new_mp, ParametricMidMeasure)
        assert isinstance(new_mp, MidMeasure)

        # the conditionals' MeasurementValues are mapped to the new, diagonalized mp
        processing_fns = []
        for op in new_tape.operations[3:]:
            assert isinstance(op, qp.ops.Conditional)
            assert op.meas_val.measurements == [new_mp]
            processing_fns.append(op.meas_val.processing_fn)

        # true and false processing fns are preserved on the conditionals
        assert [fn(0) for fn in processing_fns] == [True, False]
        assert [fn(1) for fn in processing_fns] == [False, True]

    def test_diagonalizing_mcm_used_as_cond_and_op(self):
        """Test diagonalization behaviour when all arguments of cond_measure
        require diagonalization. This test confirms that
            1. the measurements in a ``MeasurementValue`` passed to cond_measure
            are updated when those measurements are replaced by the diagonalize_mcms transform.
            2. the applied MCMs in cond_measure are diagonalized as expected
        """

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(1.2, 0)
            mp = ParametricMidMeasure(0, angle=1.2, plane="YZ")
            mv = MeasurementValue([mp], processing_fn=lambda v: v)
            # using cond_measure and conditionally applying measurements
            cond_measure(mv == 0, measure_x, measure_y)(2)

        original_tape = qp.tape.QuantumScript.from_queue(q)
        old_mp = original_tape.operations[1]
        assert isinstance(old_mp, ParametricMidMeasure)

        # ops are: RX, diag_gate, mp, conditional(H), conditional(H), conditional(adjoint(S)), mp
        (new_tape,), _ = diagonalize_mcms(original_tape)
        assert len(new_tape.operations) == 7

        new_mp = new_tape.operations[2]
        assert not isinstance(new_mp, ParametricMidMeasure)
        assert isinstance(new_mp, MidMeasure)

        # the conditionals' MeasurementValues are mapped to the new, diagonalized mp
        processing_fns = []
        for op in new_tape.operations[3:6]:
            assert isinstance(op, qp.ops.Conditional)
            assert op.meas_val.measurements == [new_mp]
            processing_fns.append(op.meas_val.processing_fn)

        # true and false processing fns are preserved on the conditionals
        assert [fn(0) for fn in processing_fns] == [True, False, False]
        assert [fn(1) for fn in processing_fns] == [False, True, True]

    def test_diagonalize_mcms_does_not_modify_terminal_measurement_values(self):
        """Test that the measurement values of the terminal measurements are mapped to the
        diagonalized mps without modifying the input tape or measurement values combined from
        them"""

        with qp.queuing.AnnotatedQueue() as q:
            m0 = measure_x(0)
            m1 = measure_y(1)
            combined = m0 ^ m1
            qp.cond(combined, qp.X)(2)
            qp.sample(m0)
            qp.probs(op=[m0, m1])

        tape = qp.tape.QuantumScript.from_queue(q)
        old_mps = tape.operations[:2]
        (new_tape,), _ = diagonalize_mcms(tape)

        # the input tape is unchanged
        assert tape.measurements[0].mv.measurements[0] is old_mps[0]
        assert tape.measurements[1].mv[0].measurements[0] is old_mps[0]
        assert tape.measurements[1].mv[1].measurements[0] is old_mps[1]

        # the combined measurement value can still be evaluated
        branches = [(0, 0), (0, 1), (1, 0), (1, 1)]
        assert [combined.processing_fn(*b) for b in branches] == [0, 1, 1, 0]

        # the measurement values on the new tape refer to the diagonalized mps
        new_mps = [op for op in new_tape.operations if isinstance(op, MidMeasure)]
        assert new_tape.measurements[0].mv.measurements[0] is new_mps[0]
        assert new_tape.measurements[1].mv[0].measurements[0] is new_mps[0]
        assert new_tape.measurements[1].mv[1].measurements[0] is new_mps[1]


class TestWorkflows:
    @pytest.mark.parametrize(
        "rot_gate, measurement_fn",
        [
            (partial(qp.RX, 2.345), measure_y),
            (partial(qp.RY, -2.345), measure_x),
            (partial(qp.RX, 2.345), partial(measure_arbitrary_basis, angle=np.pi / 2, plane="XY")),
        ],
    )
    @pytest.mark.parametrize("mcm_method, shots", [("tree-traversal", None), ("one-shot", 10000)])
    def test_simple_execution(self, rot_gate, measurement_fn, mcm_method, shots):
        """Test that we can execute a QNode with a ParametricMidMeasure and produce
        an accurate result"""

        dev = qp.device("default.qubit")

        @diagonalize_mcms
        @qp.set_shots(shots)
        @qp.qnode(dev, mcm_method=mcm_method)
        def circ():
            rot_gate(0)
            measurement_fn(0)
            return qp.expval(qp.Z(0))

        if shots:
            # the result is on the order of 1 (-0.7), and an uncertainty ~1.5-2 orders of magnitude
            # smaller than the result is sufficiently accurate for a shots-based measurement
            assert np.isclose(circ(), -np.sin(2.345), atol=0.03)
        else:
            assert np.isclose(circ(), -np.sin(2.345))

    @pytest.mark.parametrize(
        "rot_gate, measurement_fn",
        [
            (partial(qp.RX, np.pi / 2), measure_y),
            (partial(qp.RY, -np.pi / 2), measure_x),
            (
                partial(qp.RX, np.pi / 2),
                partial(measure_arbitrary_basis, angle=np.pi / 2, plane="XY"),
            ),
        ],
    )
    @pytest.mark.parametrize("mcm_method, shots", [("tree-traversal", None), ("one-shot", 10000)])
    def test_condition_of_cond(self, rot_gate, measurement_fn, mcm_method, shots):
        """Test that we can execute a QNode with a ParametricMidMeasure as the condition of a conditional,
        and produce an accurate result"""

        dev = qp.device("default.qubit")

        @diagonalize_mcms
        @qp.set_shots(shots)
        @qp.qnode(dev, mcm_method=mcm_method)
        def circ():
            rot_gate(0)
            m = measurement_fn(0)  # always 1

            qp.cond(m, qp.RX)(2.345, 1)
            return qp.expval(qp.Z(1)), qp.expval(qp.Z(0))

        if shots:
            # both results are on the order of 1 (-0.7, -1), and an uncertainty ~1.5-2 orders
            # of magnitude smaller than the result is sufficiently accurate for a shots-based measurement
            assert np.allclose(circ(), [np.cos(2.345), -1], atol=0.03)
        else:
            assert np.allclose(circ(), [np.cos(2.345), -1])

    @pytest.mark.parametrize("mcm_method", ["one-shot", "tree-traversal", "deferred"])
    def test_sample_mcm_used_in_combined_condition(self, mcm_method):
        """Test that a ParametricMidMeasure can be sampled at the end of the circuit when it
        is also part of a combined condition"""

        dev = qp.device("default.qubit")

        @diagonalize_mcms
        @qp.set_shots(20)
        @qp.qnode(dev, mcm_method=mcm_method)
        def circ():
            qp.H(0)
            qp.H(1)
            m0 = measure_x(0)
            m1 = measure_y(1)
            qp.cond(m0 ^ m1, qp.X)(2)
            return qp.sample(wires=[2]), qp.sample(m0), qp.sample(m1)

        res_2, res_m0, res_m1 = circ()
        assert np.array_equal(np.ravel(res_2), np.ravel(res_m0) ^ np.ravel(res_m1))

    @pytest.mark.parametrize("mcm_method, shots", [("tree-traversal", None), ("one-shot", 10000)])
    @pytest.mark.parametrize("angle", [0.1234, np.array([-0.4321])])
    @pytest.mark.parametrize("angle_type", ["float", "numpy", "jax"])
    @pytest.mark.parametrize("use_jit", [False, True])
    def test_diagonalize_mcms_returns_parametrized_mcms(
        self, mcm_method, shots, angle, angle_type, use_jit
    ):
        """Test that when diagonalizing, parametrized mid-circuit measurements can be returned
        by the QNode"""

        if "jax" in angle_type or use_jit:
            jax = pytest.importorskip("jax")
            array_fn = jax.numpy.array
        else:
            array_fn = np.array

        if mcm_method == "tree-traversal" and use_jit:
            # https://docs.pennylane.ai/en/stable/introduction/dynamic_quantum_circuits.html#tree-traversal-algorithm
            pytest.skip("TT & jax.jit are incompatible")

        dev = qp.device("default.qubit")

        if angle_type == "numpy":
            angle = array_fn(angle)
        elif angle_type == "jax":
            angle = array_fn(angle)

        def jit_wrapper(func):
            if use_jit:
                import jax

                return jax.jit(func)
            return func

        @jit_wrapper
        @diagonalize_mcms
        @qp.set_shots(shots)
        @qp.qnode(dev, mcm_method=mcm_method)
        def circ(angle):
            m0 = measure_x(0)
            m1 = measure_y(1)
            m2 = measure_arbitrary_basis(2, angle=angle, plane="XY")

            return qp.expval(m0), qp.expval(m1), qp.expval(m2)

        circ(angle)

    @pytest.mark.parametrize("mcm_method, shots", [("tree-traversal", None), ("one-shot", 10000)])
    def test_diagonalize_mcms_returns_cond_measure_result(self, mcm_method, shots):
        """Test that when diagonalizing, the MeasurementValue output by cond_measure can be returned
        by the QNode"""

        if mcm_method == "one-shot":
            pytest.xfail(reason="not implemented yet")  # sc-90607

        dev = qp.device("default.qubit")

        @diagonalize_mcms
        @qp.set_shots(shots)
        @qp.qnode(dev, mcm_method=mcm_method)
        def circ():
            qp.H(0)
            m0 = measure_x(0)
            m1 = cond_measure(m0, measure_x, measure_y)(1)
            return qp.expval(m1)

        circ()
