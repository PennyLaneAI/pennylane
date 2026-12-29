# Copyright 2018-2024 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for the `get_best_diff_method` function"""

import pytest

import pennylane2 as qp
from pennylane2.core.transforms import Transform
from pennylane2.workflow import get_best_diff_method


def dummyfunc():
    """dummy func."""
    return None


class CustomDevice(qp.devices.Device):
    """A null device that just returns 0."""

    def __repr__(self):
        return "CustomDevice"

    def execute(self, circuits, execution_config=None):  # pylint: disable=unused-argument
        return (0,)


class CustomDeviceWithDiffMethod(qp.devices.Device):
    """A device that defines a derivative."""

    def execute(self, circuits, execution_config=None):  # pylint: disable=unused-argument
        return 0

    # pylint: disable-next=unused-argument
    def compute_derivatives(self, circuits, execution_config=None):
        """Device defines its own method to compute derivatives"""
        return 0


class TestValidation:
    """Tests for QNode creation and validation"""

    @pytest.mark.jax
    def test_best_method_is_device(self):
        """Test that the method for determining the best diff method
        for a device that is a child of qp.devices.Device and has a
        compute_derivatives method defined returns 'device'"""

        dev = CustomDeviceWithDiffMethod()
        qn_jax = qp.QNode(dummyfunc, dev, "jax")
        qn_none = qp.QNode(dummyfunc, dev)

        res = get_best_diff_method(qn_jax)()
        assert res == "device"

        res = get_best_diff_method(qn_none)()
        assert res == "device"

    @pytest.mark.all_interfaces
    @pytest.mark.parametrize("interface", ["jax", "torch"])
    def test_best_method_is_backprop(self, interface):
        """Test that the method for determining the best diff method
        for the default.qubit device and a valid interface returns back-propagation"""

        dev = qp.device("default.qubit", wires=1)
        qn = qp.QNode(dummyfunc, dev, interface)

        # backprop is returned when the interface is an allowed interface for the device and Jacobian is not provided
        res = get_best_diff_method(qn)()
        assert res == "backprop"

    def test_best_method_is_param_shift(self):
        """Test that the method for determining the best diff method
        for a given device and interface returns the parameter shift rule if
        'device' and 'backprop' don't work"""

        # null device has no info - fall back on parameter-shift
        dev = CustomDevice()
        qn = qp.QNode(dummyfunc, dev)

        res = get_best_diff_method(qn)()
        assert res == "parameter-shift"

        # no interface - fall back on parameter-shift
        dev2 = qp.device("default.qubit", wires=1)
        qn = qp.QNode(dummyfunc, dev2)
        res2 = get_best_diff_method(qp.set_shots(qn, shots=50))()
        assert res2 == "parameter-shift"

    @pytest.mark.torch
    def test_best_method_with_transforms(self):
        """Test that transforms and execution parameters affect the supported differentiation method."""
        import torch

        @qp.qnode(qp.device("lightning.qubit", wires=2))
        def circuit(x):
            qp.RX(x, 0)
            return qp.expval(qp.Z(0))

        x = torch.tensor(0.5, requires_grad=True)

        original_method = get_best_diff_method(circuit)(x)

        @Transform
        def finite_shots(tape):
            return [tape.copy(shots=100)], lambda results: results[0]

        transformed_method = get_best_diff_method(finite_shots(circuit))(x)

        assert original_method == "adjoint"
        assert transformed_method == "parameter-shift"
