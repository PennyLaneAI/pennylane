# Copyright 2018-2021 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for the gradients.gradient_transform module."""

import inspect

import pytest

import pennylane2 as qp
from pennylane2 import numpy as np
from pennylane2.core.transforms import Transform
from pennylane2.gradients.gradient_transform import (
    SUPPORTED_GRADIENT_KWARGS,
    _find_gradient_methods,
    _influencing_indices,
    _validate_gradient_methods,
    choose_trainable_param_indices,
)
from pennylane2.ops import MeasurementValue
from pennylane2.wires import Wires


def test_supported_gradient_kwargs():
    """Test that all keyword arguments of gradient transforms are
    registered as supported gradient kwargs, and no others."""
    # Collect all gradient transforms

    # Non-diff_methods to skip
    methods_to_skip = ("metric_tensor", "classical_fisher", "quantum_fisher")

    grad_transforms = []
    for attr in dir(qp.gradients):
        if attr in methods_to_skip:
            continue
        obj = getattr(qp.gradients, attr)
        if isinstance(obj, Transform):
            grad_transforms.append(obj)

    # Collect arguments of all gradient transforms
    grad_kwargs = set()
    for tr in grad_transforms:
        grad_kwargs |= set(inspect.signature(tr).parameters)

    # Remove arguments that are not keyword arguments
    grad_kwargs -= {"tape"}

    # Check equality of required and supported gradient kwargs
    assert grad_kwargs == SUPPORTED_GRADIENT_KWARGS
    # Shots should never be used as a gradient kwarg
    assert "shots" not in grad_kwargs


def test_repr():
    """Test the repr method of gradient transforms."""
    assert repr(qp.gradients.param_shift) == "<transform: param_shift>"
    assert repr(qp.gradients.spsa_grad) == "<transform: spsa_grad>"
    assert repr(qp.gradients.finite_diff) == "<transform: finite_diff>"


class TestInfluencingIndices:
    """Tests for ``_influencing_indices``, which finds the operations that can affect a
    measurement so that the other parameters get a zero gradient."""

    def test_unconnected_operations_excluded(self):
        """Operations that cannot reach a measurement through shared wires are excluded."""
        ops = [qp.RX(0.1, 0), qp.RY(0.2, 1), qp.CNOT([0, 2]), qp.RZ(0.3, 1)]
        meas = [qp.expval(qp.Z(0))]
        assert _influencing_indices(ops, meas, Wires([0, 1, 2])) == {0, 2, 4}

    def test_dependency_propagates_backwards(self):
        """An operation is included if it feeds a later operation that reaches a measurement."""
        ops = [qp.RY(0.2, 1), qp.CNOT([1, 0]), qp.RZ(0.3, 1)]
        meas = [qp.expval(qp.Z(0))]
        assert _influencing_indices(ops, meas, Wires([0, 1])) == {0, 1, 3}

    @pytest.mark.parametrize(
        "mcm", [qp.ops.MidMeasure(1), qp.ops.PauliMeasure("Z", wires=1)], ids=["mid", "pauli"]
    )
    def test_mid_circuit_measurement_dependency(self, mcm):
        """Operations before a mid-circuit measurement that controls a measured wire are
        included."""
        ops = [
            qp.RY(0.2, 1),
            mcm,
            qp.ops.Conditional(MeasurementValue([mcm]), qp.X(0)),
            qp.RZ(0.3, 2),
        ]
        meas = [qp.expval(qp.Z(0))]
        assert _influencing_indices(ops, meas, Wires([0, 1, 2])) == {0, 1, 2, 4}

    def test_unused_mid_circuit_measurement_excluded(self):
        """A mid-circuit measurement whose result is not used by a relevant operation is
        excluded."""
        mcm = qp.ops.MidMeasure(1)
        ops = [qp.RY(0.2, 1), mcm, qp.ops.Conditional(MeasurementValue([mcm]), qp.X(2))]
        meas = [qp.expval(qp.Z(0))]
        assert _influencing_indices(ops, meas, Wires([0, 1, 2])) == {3}

    def test_multiple_measurements(self):
        """Measurements are indexed after the operations, and each contributes its wires."""
        ops = [qp.RX(0.1, 0), qp.RY(0.2, 1), qp.RZ(0.3, 2)]
        meas = [qp.expval(qp.Z(0)), qp.var(qp.X(2))]
        assert _influencing_indices(ops, meas, Wires([0, 1, 2])) == {0, 2, 3, 4}

    def test_wireless_measurement(self):
        """A measurement without wires depends on all operations."""
        ops = [qp.RX(0.1, 0), qp.RY(0.2, 1)]
        assert _influencing_indices(ops, [qp.state()], Wires([0, 1])) == {0, 1, 2}

    def test_wireless_operation(self):
        """An operation without wires connects all wires."""
        ops = [qp.RX(0.1, 1), qp.GlobalPhase(0.2), qp.RY(0.3, 1)]
        meas = [qp.expval(qp.Z(0))]
        assert _influencing_indices(ops, meas, Wires([0, 1])) == {0, 1, 3}


class TestGradAnalysis:
    """Tests for parameter gradient methods"""

    def test_non_differentiable(self):
        """Test that a non-differentiable parameter is correctly marked"""

        psi = np.array([1, 0, 1, 0]) / np.sqrt(2)

        with qp.queuing.AnnotatedQueue() as q:
            qp.StatePrep(psi, wires=[0, 1])
            qp.RX(0.543, wires=[0])
            qp.RY(-0.654, wires=[1])
            qp.CNOT(wires=[0, 1])
            qp.probs(wires=[0, 1])

        tape = qp.tape.QuantumScript.from_queue(q)
        trainable_params = choose_trainable_param_indices(tape, None)
        diff_methods = _find_gradient_methods(tape, trainable_params)

        assert diff_methods[0] is None
        assert diff_methods[1] == "A"
        assert diff_methods[2] == "A"

    def test_independent(self):
        """Test that an independent variable is properly marked
        as having a zero gradient"""

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(0.543, wires=[0])
            qp.RY(-0.654, wires=[1])
            qp.expval(qp.PauliY(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        trainable_params = choose_trainable_param_indices(tape, None)
        diff_methods = _find_gradient_methods(tape, trainable_params)

        assert diff_methods[0] == "A"
        assert diff_methods[1] == "0"

    def test_independent_no_graph_mode(self):
        """In non-graph mode, it is impossible to determine
        if a parameter is independent or not"""

        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(0.543, wires=[0])
            qp.RY(-0.654, wires=[1])
            qp.expval(qp.PauliY(0))

        tape = qp.tape.QuantumScript.from_queue(q)
        trainable_params = choose_trainable_param_indices(tape, None)
        diff_methods = _find_gradient_methods(tape, trainable_params, use_graph=False)

        assert diff_methods[0] == "A"
        assert diff_methods[1] == "A"

    def test_finite_diff(self, monkeypatch):
        """If an op has grad_method=F, this should be respected"""

        monkeypatch.setattr(qp.RX, "grad_method", "F")

        psi = np.array([1, 0, 1, 0]) / np.sqrt(2)

        with qp.queuing.AnnotatedQueue() as q:
            qp.StatePrep(psi, wires=[0, 1])
            qp.RX(0.543, wires=[0])
            qp.RY(-0.654, wires=[1])
            qp.CNOT(wires=[0, 1])
            qp.probs(wires=[0, 1])

        tape = qp.tape.QuantumScript.from_queue(q)
        trainable_params = choose_trainable_param_indices(tape, None)
        diff_methods = _find_gradient_methods(tape, trainable_params)

        assert diff_methods[0] is None
        assert diff_methods[1] == "F"
        assert diff_methods[2] == "A"


class TestGradMethodValidation:
    """Test the helper function _grad_method_validation."""

    @pytest.mark.parametrize("method", ["analytic", "best"])
    def test_with_nondiff_parameters(self, method):
        """Test that trainable parameters without grad_method
        are detected correctly, raising an exception."""
        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(np.array(0.1, requires_grad=True), wires=0)
            qp.RX(np.array(0.1, requires_grad=True), wires=0)
            qp.expval(qp.PauliZ(0))
        tape = qp.tape.QuantumScript.from_queue(q)
        diff_methods = {0: "A", 1: None}
        with pytest.raises(ValueError, match="Cannot differentiate with respect"):
            _validate_gradient_methods(tape, method, diff_methods)

    def test_with_numdiff_parameters_and_analytic(self):
        """Test that trainable parameters with numerical grad_method ``"F"``
        together with ``method="analytic"`` raises an exception."""
        with qp.queuing.AnnotatedQueue() as q:
            qp.RX(np.array(0.1, requires_grad=True), wires=0)
            qp.RX(np.array(0.1, requires_grad=True), wires=0)
            qp.expval(qp.PauliZ(0))
        tape = qp.tape.QuantumScript.from_queue(q)
        diff_methods = {
            0: "A",
            1: "F",
        }
        with pytest.raises(ValueError, match="The analytic gradient method cannot be used"):
            _validate_gradient_methods(tape, "analytic", diff_methods)


class TestChooseParams:
    """Test the helper function choose_trainable_param_indices."""

    def test_without_argnum(self):
        """Test that the method returns all params when used with ``argnum=None``."""
        tape = qp.tape.QuantumScript(
            [qp.RX(1.2, wires=0), qp.RY(2.3, wires=0), qp.RZ(3.4, wires=0)],
            [qp.expval(qp.PauliZ(0))],
            trainable_params=[1, 2],
        )
        chosen = choose_trainable_param_indices(tape, None)
        assert chosen == [0, 1]

    def test_with_integer_argnum(self):
        """Test that the method returns the correct single param when
        used with an integer ``argnum``."""
        tape = qp.tape.QuantumScript(
            [qp.RX(1.2, wires=0), qp.RY(2.3, wires=0), qp.RZ(3.4, wires=0)],
            [qp.expval(qp.PauliZ(0))],
            trainable_params=[1, 2],
        )
        chosen = choose_trainable_param_indices(tape, argnum=1)
        assert chosen == [1]

    def test_warning_with_empty_argnum(self):
        """Test that the method raises a warning when an empty iterable
        is passed as ``argnum``."""
        tape = qp.tape.QuantumScript(
            [qp.RX(1.2, wires=0), qp.RY(2.3, wires=0), qp.RZ(3.4, wires=0)],
            [qp.expval(qp.PauliZ(0))],
            trainable_params=[1, 2],
        )
        with pytest.warns(UserWarning, match="No trainable parameters were specified"):
            chosen = choose_trainable_param_indices(tape, [])
        assert chosen == []


def _torch_array(value, requires_grad=True, dtype=None):
    """Create trainable native parameters for transform integration checks."""
    pytest.importorskip("torch")
    return qp.math.asarray(
        value, like="torch", dtype=dtype or "float64", requires_grad=requires_grad
    )


def _allclose(actual, expected, **kwargs):
    """Compare values after detaching their native differentiation graphs."""
    return qp.math.allclose(qp.math.unwrap(actual), qp.math.unwrap(expected), **kwargs)


class TestGradientTransformIntegration:
    """Test integration of the gradient transform decorator"""

    @pytest.mark.torch
    @pytest.mark.parametrize("shots, atol", [(None, 1e-6), (1000, 1e-1), ([1000, 500], 3e-1)])
    @pytest.mark.parametrize("slicing", [False, True])
    @pytest.mark.parametrize("prefactor", [1.0, 2.0])
    def test_acting_on_qnodes_single_param(self, shots, slicing, prefactor, atol):
        """Test that a gradient transform acts on QNodes with a single parameter correctly"""
        dev = qp.device("default.qubit", wires=2)

        @qp.set_shots(shots)
        @qp.qnode(dev)
        def circuit(weights):
            if slicing:
                qp.RX(prefactor * weights[0], wires=[0])
            else:
                qp.RX(prefactor * weights, wires=[0])
            return qp.expval(qp.PauliZ(0)), qp.var(qp.PauliX(1))

        grad_fn = qp.gradients.param_shift(circuit)

        w = _torch_array([0.543] if slicing else 0.543, requires_grad=True)
        res = grad_fn(w)
        assert circuit.interface == "auto"

        # Need to multiply 0 with w to get the right output shape for non-scalar w
        expected = (-prefactor * qp.math.sin(prefactor * w), w * 0)

        if isinstance(shots, list):
            assert all(_allclose(r, expected, atol=atol, rtol=0) for r in res)
        else:
            assert _allclose(res, expected, atol=atol, rtol=0)

    @pytest.mark.torch
    @pytest.mark.local_salt(1)
    @pytest.mark.parametrize("shots, atol", [(None, 1e-6), (1000, 2e-1), ([1000, 1500], 2e-1)])
    @pytest.mark.parametrize("prefactor", [1.0, 2.0])
    def test_acting_on_qnodes_multi_param(self, shots, prefactor, atol, seed):
        """Test that a gradient transform acts on QNodes with multiple parameters correctly"""

        dev = qp.device("default.qubit", wires=2, seed=seed)

        @qp.set_shots(shots)
        @qp.qnode(dev)
        def circuit(weights):
            qp.RX(weights[0], wires=[0])
            qp.RY(prefactor * weights[1], wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0)), qp.var(qp.PauliZ(1))

        grad_fn = qp.gradients.param_shift(circuit)

        w = _torch_array([0.543, -0.654], requires_grad=True)
        res = grad_fn(w)
        assert circuit.interface == "auto"
        x, y = w
        y = y * prefactor
        expected = _torch_array(
            [
                [-qp.math.sin(x), 0],
                [
                    2 * qp.math.cos(x) * qp.math.sin(x) * qp.math.cos(y) ** 2,
                    2 * prefactor * qp.math.cos(y) * qp.math.sin(y) * qp.math.cos(x) ** 2,
                ],
            ]
        )
        if isinstance(shots, list):
            assert all(_allclose(r, expected, atol=atol) for r in res)
        else:
            assert _allclose(res, expected, atol=atol)

    @pytest.mark.torch
    @pytest.mark.xfail(reason="Gradient transforms are not compatible with shots and mixed shapes")
    @pytest.mark.parametrize("shots, atol", [(None, 1e-6), (1000, 1e-1), ([1000, 100], 2e-1)])
    def test_acting_on_qnodes_multi_param_multi_arg(self, shots, atol):
        """Test that a gradient transform acts on QNodes with multiple parameters
        in both the tape and the QNode correctly"""
        dev = qp.device("default.qubit", wires=2)

        @qp.set_shots(shots)
        @qp.qnode(dev)
        def circuit(weight0, weight1):
            qp.RX(weight0, wires=[0])
            qp.RY(weight1[0], wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0)), qp.var(qp.PauliX(1))

        grad_fn = qp.gradients.param_shift(circuit)

        w = [_torch_array(0.543, requires_grad=True), _torch_array([-0.654], requires_grad=True)]
        res = grad_fn(*w)
        assert circuit.interface == "auto"
        x, (y,) = w
        expected = (
            _torch_array([-qp.math.sin(x), 0]),
            _torch_array([[0], [-2 * qp.math.cos(y) * qp.math.sin(y)]]),
        )
        if isinstance(shots, list):
            assert isinstance(res, tuple) and len(res) == len(shots)
            for _res in res:
                assert isinstance(_res, tuple) and len(_res) == 2
                assert all(_allclose(r, e, atol=atol, rtol=0) for r, e in zip(_res, expected))
        else:
            assert isinstance(res, tuple) and len(res) == 2
            assert all(_allclose(r, e, atol=atol, rtol=0) for r, e in zip(res, expected))

    @pytest.mark.torch
    def test_decorator(self, tol):
        """Test that a gradient transform decorating a QNode
        acts correctly"""
        dev = qp.device("default.qubit", wires=2)

        @qp.gradients.param_shift
        @qp.qnode(dev)
        def circuit(weights):
            qp.RX(weights[0], wires=[0])
            qp.RY(weights[1], wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0)), qp.var(qp.PauliX(1))

        w = _torch_array([0.543, -0.654], requires_grad=True)
        res = circuit(w)

        x, y = w
        expected = _torch_array([[-qp.math.sin(x), 0], [0, -2 * qp.math.cos(y) * qp.math.sin(y)]])
        assert _allclose(res, expected, atol=tol, rtol=0)

    @pytest.mark.torch
    def test_passing_arguments(self, mocker, tol):
        """Test that a gradient transform correctly
        passes arguments"""
        dev = qp.device("default.qubit", wires=2)
        spy = mocker.spy(qp.gradients.parameter_shift, "expval_param_shift")

        @qp.qnode(dev)
        def circuit(weights):
            qp.RX(weights[0], wires=[0])
            qp.RY(weights[1], wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0)), qp.var(qp.PauliX(1))

        shifts = [(np.pi / 4,), (np.pi / 3,)]
        grad_fn = qp.gradients.param_shift(circuit, shifts=shifts)

        w = _torch_array([0.543, -0.654], requires_grad=True)
        res = grad_fn(w)

        x, y = w
        expected = _torch_array([[-qp.math.sin(x), 0], [0, -2 * qp.math.cos(y) * qp.math.sin(y)]])
        assert _allclose(res, expected, atol=tol, rtol=0)

        assert spy.call_args[0][2] == shifts

    @pytest.mark.torch
    def test_expansion(self, mocker, tol):
        """Test that a gradient transform correctly
        expands gates with no gradient recipe"""
        dev = qp.device("default.qubit", wires=2)
        spy = mocker.spy(qp.gradients.parameter_shift, "expval_param_shift")

        class NonDiffRXGate(qp.RX):  # pylint: disable=too-few-public-methods
            """A non-differentiable gate that decomposes into RX."""

            grad_method = None

            # hard coded false in rx
            has_decomposition = True

            @staticmethod
            def compute_decomposition(phi, wires):
                """Decompose into a qp.RX gate."""
                return [qp.RX(phi, wires=wires)]

        @qp.register_resources({qp.RX: 1}, name="decomp")
        def _decomp(phi, wires):
            qp.RX(phi, wires)

        @qp.qnode(dev)
        def circuit(weights):
            """A quantum circuit using the above non-differentiable RX gate."""
            NonDiffRXGate(weights[0], wires=[0])
            qp.RY(weights[1], wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0)), qp.var(qp.PauliX(1))

        grad_fn = qp.gradients.param_shift(circuit)

        w = _torch_array([0.543, -0.654], requires_grad=True)

        qp.add_decomps(NonDiffRXGate, _decomp)
        res = grad_fn(w)

        x, y = w
        expected = _torch_array([[-qp.math.sin(x), 0], [0, -2 * qp.math.cos(y) * qp.math.sin(y)]])
        assert _allclose(res, expected, atol=tol, rtol=0)
        assert spy.call_args[0][0].operations[0].name == "RX"

    @pytest.mark.torch
    def test_permuted_arguments(self, tol):
        """Test that a gradient transform acts on QNodes
        correctly when the QNode arguments are permuted"""
        from torch.autograd.functional import jacobian as torch_jacobian

        dev = qp.device("default.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(weights):
            qp.RX(weights[1], wires=[0])
            qp.RY(weights[0], wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0)), qp.var(qp.PauliX(1))

        def cost(w):
            return qp.math.stack(circuit(w))

        w = _torch_array([-0.654, 0.543], requires_grad=True)
        res = qp.gradients.param_shift(circuit)(w)

        expected = torch_jacobian(cost, w)
        assert _allclose(res, expected, atol=tol, rtol=0)

    @pytest.mark.torch
    def test_multiple_tensor_arguments(self, tol):
        """Test that a gradient transform acts on QNodes
        correctly when multiple tensor QNode arguments are present"""
        from torch.autograd.functional import jacobian as torch_jacobian

        dev = qp.device("default.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(x, y):
            qp.RX(x[0, 0], wires=0)
            qp.RY(y[0, 0], wires=0)
            qp.RZ(x[1, 0], wires=0)
            return qp.probs(wires=[0, 1])

        x = _torch_array([[0.1, 0.3], [0.2, -0.1]], requires_grad=True)
        y = _torch_array([[0.2, 0.2], [0.3, 0.5]], requires_grad=True)

        expected = torch_jacobian(circuit, (x, y))
        res = qp.gradients.param_shift(circuit)(x, y)
        assert isinstance(res, tuple) and len(res) == 2
        assert all(_allclose(_r, _e, atol=tol, rtol=0) for _r, _e in zip(res, expected))

    @pytest.mark.torch
    def test_multiple_tensor_arguments_old_version(self, tol):
        """Test that a gradient transform acts on QNodes
        correctly when multiple tensor QNode arguments are present"""
        from torch.autograd.functional import jacobian as torch_jacobian

        dev = qp.device("default.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(x, y):
            qp.RX(x[0, 0], wires=0)
            qp.RY(y[0, 0], wires=0)
            qp.RZ(x[1, 0], wires=0)
            return qp.probs(wires=[0, 1])

        x = _torch_array([[0.1], [0.2]], requires_grad=True)
        y = _torch_array([[0.2], [0.3]], requires_grad=True)

        expected = torch_jacobian(circuit, (x, y))
        res = qp.gradients.param_shift(circuit)(x, y)
        assert isinstance(res, tuple) and len(res) == 2
        for _r, _e in zip(res, expected):
            assert qp.math.allclose(_r, _e, atol=tol, rtol=0)

    @pytest.mark.torch
    def test_high_dimensional_single_parameter_arg(self, tol):
        """Test that a gradient transform acts on QNodes correctly
        when a single high-dimensional tensor QNode arguments is used"""
        from torch.autograd.functional import jacobian as torch_jacobian

        dev = qp.device("default.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(x):
            qp.RX(x[0, 0] / 2, wires=0)
            qp.RX(x[0, 0] / 2, wires=0)
            return qp.probs(wires=[0, 1])

        x = _torch_array([[0.1, 0.1], [0.1, 0.1]], requires_grad=True)

        expected = torch_jacobian(circuit, x)
        res = qp.gradients.param_shift(circuit)(x)
        assert _allclose(res, expected, atol=tol, rtol=0)

    @pytest.mark.torch
    def test_high_dimensional_single_parameter_arg_and_single_gate(self, tol):
        """Test that a gradient transform acts on QNodes correctly
        when a single high-dimensional tensor QNode arguments is used"""
        from torch.autograd.functional import jacobian as torch_jacobian

        dev = qp.device("default.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(x):
            qp.RX(x[0, 0], wires=0)
            return qp.probs(wires=[0, 1])

        x = _torch_array([[0.1]], requires_grad=True)

        expected = torch_jacobian(circuit, x)
        res = qp.gradients.param_shift(circuit)(x)
        assert _allclose(res, expected, atol=tol, rtol=0)

    @pytest.mark.torch
    def test_single_gate_arg(self, tol):
        """Test that a gradient transform acts on QNodes correctly
        when a single QNode argument and gate are present"""
        from torch.autograd.functional import jacobian as torch_jacobian

        dev = qp.device("default.qubit", wires=2)

        @qp.qnode(dev, interface="torch")
        def circuit(x):
            qp.RX(x[0], wires=0)
            return qp.probs(wires=[0, 1])

        x = _torch_array([0.1, 0.2], requires_grad=True)

        expected = torch_jacobian(circuit, x)
        res = qp.gradients.param_shift(circuit)(x)
        assert _allclose(res, expected, atol=tol, rtol=0)

    @pytest.mark.torch
    def test_first_non_trainable_argument(self, tol):
        """Test that a gradient transform acts on QNodes
        correctly when the first argument is non-trainable"""
        from torch.autograd.functional import jacobian as torch_jacobian

        dev = qp.device("default.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(x, y):  # pylint: disable=unused-argument
            """A quantum circuit that does not use its first parameter."""
            qp.RX(y[0], wires=0)
            qp.RY(y[0], wires=0)
            qp.RZ(y[1], wires=0)
            return qp.probs(wires=[0, 1])

        x = _torch_array([0.1], requires_grad=False)
        y = _torch_array([0.2, 0.3], requires_grad=True)

        expected = torch_jacobian(lambda y_: circuit(x, y_), y)
        res = qp.gradients.param_shift(circuit)(x, y)

        assert _allclose(res, expected, atol=tol, rtol=0)

    @pytest.mark.torch
    def test_classical_processing_arguments(self, tol):
        """Test that a gradient transform acts on QNodes
        correctly when the QNode arguments are classically processed"""
        dev = qp.device("default.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(weights):
            qp.RX(weights[0] ** 2, wires=[0])
            qp.RY(weights[1], wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0))

        w = _torch_array([0.543, -0.654], requires_grad=True)
        res = qp.gradients.param_shift(circuit)(w)

        x, _ = w
        expected = [-2 * x * qp.math.sin(x**2), 0]
        assert _allclose(res, expected, atol=tol, rtol=0)

    @pytest.mark.torch
    def test_classical_processing_multiple_arguments(self, tol):
        """Test that a gradient transform acts on QNodes
        correctly when multiple QNode arguments are classically processed"""
        dev = qp.device("default.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(data, weights):
            qp.RY(qp.math.cos(data), wires=0)
            qp.RX(weights[0] ** 2, wires=[0])
            qp.RY(weights[1], wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.expval(qp.PauliZ(0))

        # set d as non-differentiable
        d = _torch_array(0.56, requires_grad=False)
        w = _torch_array([0.543, -0.654], requires_grad=True)
        x, _ = w

        res = qp.gradients.param_shift(circuit)(d, w)

        expected = _torch_array([-2 * x * qp.math.cos(qp.math.cos(d)) * qp.math.sin(x**2), 0])
        assert _allclose(res, expected, atol=tol, rtol=0)

        # set d as differentiable
        d = _torch_array(0.56, requires_grad=True)
        w = _torch_array([0.543, -0.654], requires_grad=True)

        res = qp.gradients.param_shift(circuit)(d, w)

        expected_dd = qp.math.cos(x**2) * qp.math.sin(d) * qp.math.sin(qp.math.cos(d))
        expected_dw = _torch_array([-2 * x * qp.math.cos(qp.math.cos(d)) * qp.math.sin(x**2), 0])
        assert _allclose(res[0], expected_dd, atol=tol, rtol=0)
        assert _allclose(res[1], expected_dw, atol=tol, rtol=0)

    @pytest.mark.torch
    def test_advanced_classical_processing_arguments(self, tol):
        """Test that a gradient transform acts on QNodes
        correctly when the QNode arguments are classically processed,
        and the input weights and the output weights have weird shape."""
        from torch.autograd.functional import jacobian as torch_jacobian

        dev = qp.device("default.qubit", wires=2)

        @qp.qnode(dev)
        def circuit(weights):
            qp.RX(weights[0, 0] ** 2, wires=[0])
            qp.RY(weights[0, 1], wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.probs(wires=[0, 1])

        w = _torch_array([[0.543, -0.654], [0.0, 0.0]], requires_grad=True)
        res = qp.gradients.param_shift(circuit)(w)
        assert res.shape == (4, 2, 2)

        expected = torch_jacobian(circuit, w)
        assert _allclose(res, expected, atol=tol, rtol=0)

        @qp.qnode(dev)
        def circuit1(weights):
            qp.RX(weights[0], wires=[0])
            qp.RY(weights[1], wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.probs(wires=[0, 1])

        w = _torch_array([0.543**2, -0.654], requires_grad=True)
        expected = torch_jacobian(circuit1, w)

        assert _allclose(res[0][0], expected[0], atol=10e-2, rtol=0)
        assert _allclose(res[1][0], expected[1], atol=10e-2, rtol=0)

    @pytest.mark.torch
    def test_template_integration(self, tol):
        """Test that the gradient transform acts on QNodes
        correctly when the QNode contains a template"""
        from torch.autograd.functional import jacobian as torch_jacobian

        dev = qp.device("default.qubit", wires=3)

        @qp.qnode(dev)
        def circuit(weights):
            qp.templates.StronglyEntanglingLayers(weights, wires=[0, 1, 2])
            return qp.probs(wires=[0, 1])

        weights = _torch_array(np.ones([2, 3, 3], dtype=np.float64))
        res = qp.gradients.param_shift(circuit)(weights)
        assert res.shape == (4, 2, 3, 3)

        expected = torch_jacobian(circuit, weights)
        assert _allclose(res, expected, atol=tol, rtol=0)

    @pytest.mark.torch
    def test_setting_shots(self):
        """Test that setting the number of shots works correctly for
        a gradient transform"""

        dev = qp.device("default.qubit", wires=1)

        @qp.set_shots(shots=1000)
        @qp.qnode(dev)
        def circuit(x):
            qp.RX(x, wires=0)
            return qp.expval(qp.PauliZ(0))

        x = _torch_array(0.543, requires_grad=True)

        # the gradient function can be called with different shot values
        grad_fn = qp.gradients.param_shift(circuit)
        assert grad_fn(x).shape == ()

        assert len(qp.set_shots(shots=[(1, 1000)])(grad_fn)(x)) == 1000

        # the original QNode is unaffected
        assert circuit(x).shape == tuple()
        assert qp.set_shots(shots=1000)(circuit)(x).shape == tuple()

    @pytest.mark.parametrize(
        "interface",
        (
            pytest.param("jax", marks=pytest.mark.jax),
            pytest.param("torch", marks=pytest.mark.torch),
        ),
    )
    def test_use_with_batch_transform(self, interface):
        """Test that a gradient transform can be chained with a batch transform."""

        dev = qp.device("default.qubit")

        # @qp.transforms.split_non_commuting
        @qp.qnode(dev)
        def c(x):
            qp.RX(x**2, 0)
            return qp.expval(qp.Z(0)), qp.expval(qp.Y(0)), qp.expval(qp.X(0))

        x = qp.math.asarray(0.5, like=interface, requires_grad=True)

        grad_z, grad_y, grad_x = qp.gradients.param_shift(c)(x)

        expected_z = -2 * x * qp.math.sin(x**2)
        expected_y = -2 * x * qp.math.cos(x**2)
        assert qp.math.allclose(expected_z, grad_z)
        assert qp.math.allclose(grad_y, expected_y)
        assert qp.math.allclose(grad_x, 0)


class TestInterfaceIntegration:
    """Test that the gradient transforms are differentiable
    using each interface"""

    @pytest.mark.torch
    def test_torch(self, tol):
        """Test that a gradient transform remains differentiable
        with PyTorch"""
        import torch

        dev = qp.device("default.qubit", wires=2)

        @qp.gradients.param_shift
        @qp.qnode(dev, interface="torch")
        def circuit(x):
            qp.RY(x, wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.var(qp.PauliX(1))

        x_ = -0.654
        x = torch.tensor(x_, dtype=torch.float64, requires_grad=True)
        res = circuit(x)

        expected = -2 * np.cos(x_) * np.sin(x_)
        assert np.allclose(res.detach(), expected, atol=tol, rtol=0)

        res.backward()
        expected = -2 * np.cos(2 * x_)
        assert np.allclose(x.grad.detach(), expected, atol=tol, rtol=0)

    @pytest.mark.jax
    def test_jax(self, tol):
        """Test that a gradient transform remains differentiable
        with JAX"""
        import jax

        jnp = jax.numpy
        dev = qp.device("default.qubit", wires=2)

        @qp.gradients.param_shift
        @qp.qnode(dev, interface="jax")
        def circuit(x):
            qp.RY(x**2, wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.var(qp.PauliX(1))

        x = jnp.array(-0.654)

        res = circuit(x)
        expected = -4 * x * np.cos(x**2) * np.sin(x**2)
        assert np.allclose(res, expected, atol=tol, rtol=0)

        res = jax.grad(circuit)(x)
        expected = -2 * (4 * x**2 * np.cos(2 * x**2) + np.sin(2 * x**2))
        assert np.allclose(res, expected, atol=tol, rtol=0)
