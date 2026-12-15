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
from pennylane2.exceptions import TransformError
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

    grad_transforms = []
    for attr in dir(qp.gradients):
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


@pytest.mark.parametrize(
    "gradient, method",
    [(qp.gradients.param_shift, "parameter-shift"), (qp.gradients.finite_diff, "finite-diff")],
)
def test_reject_qnode(gradient, method):
    """QNode transforms must direct users to the corresponding differentiation method."""

    @qp.qnode(qp.device("default.qubit"))
    def circuit(x):
        qp.RX(x, 0)
        return qp.expval(qp.Z(0))

    for transform in (gradient, gradient(argnum=0), qp.transforms.merge_rotations + gradient):
        with pytest.raises(TransformError, match=f'diff_method="{method}"'):
            transform(circuit)

    with pytest.raises(TransformError, match=f'diff_method="{method}"'):

        @gradient
        @qp.qnode(qp.device("default.qubit"))
        def decorated(x):
            qp.RX(x, 0)
            return qp.expval(qp.Z(0))


@pytest.mark.parametrize("gradient", [qp.gradients.param_shift, qp.gradients.finite_diff])
def test_tape_gradient_selects_trainable_parameter(gradient):
    """The tape's trainable indices and argnum determine which angle to differentiate."""
    tape = qp.tape.QuantumScript(
        [qp.RX(0.2, 0), qp.RY(0.4, 0), qp.RX(0.6, 0)],
        [qp.expval(qp.Z(0))],
        trainable_params=[0, 2],
    )
    tapes, postprocess = gradient(tape, argnum=1)
    result = postprocess(qp.device("default.qubit").execute(tapes))
    expected = -np.cos(0.2) * np.cos(0.4) * np.sin(0.6) - np.sin(0.2) * np.cos(0.6)
    assert np.allclose(result, [0.0, expected], atol=1e-6)


@pytest.mark.jax
@pytest.mark.parametrize(
    "method", ["parameter-shift", "finite-diff", qp.gradients.param_shift, qp.gradients.finite_diff]
)
def test_classical_preprocessing(method):
    """The interface differentiates shared gate parameters and nonlinear preprocessing."""
    import jax

    @qp.qnode(qp.device("default.qubit"), interface="jax", diff_method=method)
    def circuit(x, y):
        qp.RX(x**2, 0)
        qp.RX(x * y, 0)
        return qp.expval(qp.Z(0))

    x, y = jax.numpy.array(0.4), jax.numpy.array(-0.2)
    expected = -jax.numpy.sin(x**2 + x * y) * jax.numpy.array([2 * x + y, x])
    gradient = jax.grad(circuit, argnums=(0, 1))
    assert qp.math.allclose(gradient(x, y), expected, atol=1e-6)
    assert qp.math.allclose(jax.jit(gradient)(x, y), expected, atol=1e-6)
    assert qp.math.allclose(jax.grad(circuit, argnums=1)(x, y), expected[1], atol=1e-6)


@pytest.mark.jax
@pytest.mark.parametrize(
    "method, kwargs",
    [
        ("parameter-shift", {}),
        ("finite-diff", {"strategy": "center", "approx_order": 2, "h": 1e-3}),
    ],
)
def test_second_derivative(method, kwargs):
    """Higher derivatives include the second derivative of the classical preprocessing."""
    import jax

    @qp.qnode(
        qp.device("default.qubit"),
        interface="jax",
        diff_method=method,
        gradient_kwargs=kwargs,
        max_diff=2,
    )
    def circuit(x):
        qp.RY(x**2, 0)
        return qp.expval(qp.Z(0))

    x = jax.numpy.array(0.6)
    expected = -2 * jax.numpy.sin(x**2) - 4 * x**2 * jax.numpy.cos(x**2)
    assert qp.math.allclose(jax.grad(jax.grad(circuit))(x), expected, atol=1e-6)


class TestInterfaceIntegration:
    """Test that the gradient transforms are differentiable
    using each interface"""

    @pytest.mark.autograd
    def test_autograd(self, tol):
        """Test that a gradient transform remains differentiable
        with autograd"""
        dev = qp.device("default.qubit", wires=2)

        @qp.qnode(dev, diff_method="parameter-shift", max_diff=2)
        def circuit(x):
            qp.RY(x**2, wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.var(qp.PauliX(1))

        x = np.array(-0.654, requires_grad=True)

        res = qp.grad(circuit)(x)
        expected = -4 * x * np.cos(x**2) * np.sin(x**2)
        assert np.allclose(res, expected, atol=tol, rtol=0)

        res = qp.grad(qp.grad(circuit))(x)
        expected = -2 * (4 * x**2 * np.cos(2 * x**2) + np.sin(2 * x**2))
        assert np.allclose(res, expected, atol=tol, rtol=0)

    @pytest.mark.torch
    def test_torch(self, tol):
        """Test that a gradient transform remains differentiable
        with PyTorch"""
        import torch

        dev = qp.device("default.qubit", wires=2)

        @qp.qnode(dev, diff_method="parameter-shift", max_diff=2, interface="torch")
        def circuit(x):
            qp.RY(x, wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.var(qp.PauliX(1))

        x_ = -0.654
        x = torch.tensor(x_, dtype=torch.float64, requires_grad=True)
        res = torch.autograd.grad(circuit(x), x, create_graph=True)[0]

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

        @qp.qnode(dev, diff_method="parameter-shift", max_diff=2, interface="jax")
        def circuit(x):
            qp.RY(x**2, wires=[1])
            qp.CNOT(wires=[0, 1])
            return qp.var(qp.PauliX(1))

        x = jnp.array(-0.654)

        res = jax.grad(circuit)(x)
        expected = -4 * x * np.cos(x**2) * np.sin(x**2)
        assert np.allclose(res, expected, atol=tol, rtol=0)

        res = jax.grad(jax.grad(circuit))(x)
        expected = -2 * (4 * x**2 * np.cos(2 * x**2) + np.sin(2 * x**2))
        assert np.allclose(res, expected, atol=tol, rtol=0)
