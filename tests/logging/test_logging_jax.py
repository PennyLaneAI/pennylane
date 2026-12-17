# Copyright 2018-2023 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for the the logging module"""

import logging

import jax.numpy as jnp
import numpy as np
import pytest

import pennylane2 as qp

_grad_log_map = {
    "adjoint": "diff_method=adjoint, interface=auto, grad_on_execution=best, gradient_kwargs={}",
    "backprop": "diff_method=backprop, interface=auto, grad_on_execution=best, gradient_kwargs={}",
    "parameter-shift": "diff_method=parameter-shift, interface=auto, grad_on_execution=best, gradient_kwargs={}",
}


@pytest.mark.logging
class TestLogging:
    """Tests for logging integration"""

    def test_qd_dev_creation(self, caplog):
        "Test logging of device creation"

        with caplog.at_level(logging.DEBUG):
            qp.device("default.qubit", wires=2)

        assert len(caplog.records) == 1
        assert "Calling <__init__(self=<default.qubit device" in caplog.text

    def test_qd_qnode_creation(self, caplog):
        "Test logging of QNode creation"

        dev = qp.device("default.qubit", wires=2)

        # Single log entry, QNode creation
        with caplog.at_level(logging.DEBUG):

            @qp.qnode(dev, diff_method=None)
            def circuit():
                qp.PauliX(wires=0)
                return qp.expval(qp.PauliZ(0)), qp.var(qp.PauliZ(0))

        assert len(caplog.records) == 1
        assert "Creating QNode" in caplog.text

    def test_dq_qnode_execution(self, caplog):
        "Test logging of QNode forward pass"

        dev = qp.device("default.qubit", wires=2)

        with caplog.at_level(logging.DEBUG):
            params = np.array(0.1234)

            @qp.qnode(dev, diff_method=None)
            def circuit(params):
                qp.RX(params, wires=0)
                return qp.expval(qp.PauliZ(0))

            circuit(params)
        assert len(caplog.records) == 10
        log_records_expected = [
            (
                "pennylane2.workflow.qnode",
                ["Creating QNode(func=<function TestLogging.test_dq_qnode_execution"],
            ),
            (
                "pennylane2.workflow.qnode",
                ["Calling <construct(self=<QNode: device='<default.qubit device"],
            ),
            (
                "pennylane2.workflow.execution",
                [
                    "device=<default.qubit device (wires=2)",
                    "diff_method=None, interface=auto",
                ],
            ),
            (
                "pennylane2.workflow.resolution",
                ["Calling <_resolve_diff_method("],
            ),
            (
                "pennylane2.devices.default_qubit",
                ["Calling <setup_execution_config(self=<default.qubit device (wires=2)"],
            ),
            (
                "pennylane2.devices.default_qubit",
                ["Calling <preprocess_transforms(self=<default.qubit device (wires=2)"],
            ),
        ]

        for expected, actual in zip(log_records_expected, caplog.records):
            assert expected[0] in actual.name
            for msg in expected[1]:
                assert msg in actual.getMessage()

    @pytest.mark.jax
    @pytest.mark.parametrize(
        "diff_method,num_records", [("parameter-shift", 21), ("backprop", 13), ("adjoint", 15)]
    )
    def test_dq_qnode_execution_grad(self, caplog, diff_method, num_records):
        "Test logging of QNode with parametrized gradients"

        dev = qp.device("default.qubit", wires=2)
        params = jnp.array(0.1234)

        # Single log entry, QNode creation
        with caplog.at_level(logging.DEBUG):

            @qp.qnode(dev, diff_method=diff_method)
            def circuit(params):
                qp.RX(params, wires=0)
                return qp.expval(qp.PauliZ(0))

            qp.grad(circuit)(params)

        records = [record for record in caplog.records if record.name.startswith("pennylane2.")]
        assert len(records) == num_records

        log_records_expected = [
            (
                "pennylane2.workflow.qnode",
                [
                    "Creating QNode(func=<function TestLogging.test_dq_qnode_execution_grad",
                    "device=<default.qubit device (wires=2)",
                    f"interface=Interface.AUTO, diff_method={diff_method}, grad_on_execution=best,",
                ],
            ),
            (
                "pennylane2.workflow.execution",
                [
                    "Entry with args=(tapes=(<QuantumScript: wires=[0], params=1>,)",
                    _grad_log_map[diff_method],
                ],
            ),
        ]

        for expected, actual in zip(log_records_expected, (records[0], records[3])):
            assert expected[0] in actual.name
            for exp_msg in expected[1]:
                assert exp_msg in actual.getMessage()
