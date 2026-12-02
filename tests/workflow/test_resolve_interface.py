# Copyright 2018-2024 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for the `qp.workflow.resolution._resolve_interface` helper function"""

import pytest

import pennylane2 as qp
from pennylane2 import numpy as pnp
from pennylane2.core.qscript import QuantumScript
from pennylane2.math import Interface
from pennylane2.workflow import _resolve_interface


def test_auto_with_numpy():
    """Test that 'auto' interface resolves to numpy correctly."""
    tapes = [
        QuantumScript([qp.RX(0.5, wires=0)], [qp.expval(qp.PauliZ(0))]),
    ]
    resolved_interface = _resolve_interface("auto", tapes)
    assert resolved_interface == Interface.NUMPY


@pytest.mark.parametrize("requires_grad", [True, False])
def test_auto_rejects_autograd(requires_grad):
    """Test that 'auto' rejects the removed Autograd interface."""

    x = pnp.array([0.5], requires_grad=requires_grad)
    tapes = [
        QuantumScript([qp.RX(x, wires=0)], [qp.expval(qp.PauliZ(0))]),
    ]
    with pytest.raises(ValueError, match="'autograd' is not a valid Interface."):
        _resolve_interface("auto", tapes)


@pytest.mark.parametrize("interface", ["numpy", None])
@pytest.mark.parametrize("requires_grad", [True, False])
def test_explicit_numpy_with_legacy_parameters(interface, requires_grad):
    """Explicit forward execution accepts legacy arrays without selecting Autograd."""

    @qp.qnode(qp.device("default.qubit"), interface=interface)
    def circuit(angle):
        qp.RX(angle, 0)
        return qp.expval(qp.Z(0))

    result = circuit(pnp.array(0.4, requires_grad=requires_grad))

    assert qp.math.allclose(result, qp.math.cos(0.4))
    assert circuit.interface == "numpy"


@pytest.mark.jax
def test_auto_with_jax():
    """Test that 'auto' interface resolves to 'jax' correctly.."""
    try:
        import jax.numpy as jnp
    except ImportError:
        pytest.skip("JAX not installed.")

    tapes = [
        QuantumScript([qp.RX(jnp.array(0.5), wires=0)], [qp.expval(qp.PauliZ(0))]),
    ]
    resolved_interface = _resolve_interface("auto", tapes)
    assert resolved_interface == Interface.JAX


def test_auto_with_unsupported_interface():
    """Test that 'auto' interface resolves to None correctly."""
    import networkx as nx

    class DummyCustomGraphOp(qp.operation.Operation):  # pylint: disable=too-few-public-methods
        """Dummy custom operation for testing purposes."""

        def __init__(self, graph: nx.Graph):
            super().__init__(graph, wires=graph.nodes)

        def decomposition(self) -> list:
            return []

    graph = nx.complete_graph(3)
    tape = qp.tape.QuantumScript([DummyCustomGraphOp(graph)], [qp.expval(qp.PauliZ(0))])

    assert _resolve_interface("auto", [tape]) == Interface.NUMPY


@pytest.mark.jax
def test_jax():
    """Test that non-abstract JAX parameters in tapes resolve to 'jax'."""
    try:
        import jax.numpy as jnp
    except ImportError:
        pytest.skip("JAX not installed.")

    x = jnp.pi / 2
    tapes = [
        QuantumScript([qp.RX(x, wires=0)], [qp.expval(qp.PauliZ(0))]),
    ]
    assert not qp.math.is_tracer(x)

    resolved_interface_abstract = _resolve_interface("jax", tapes)
    assert resolved_interface_abstract == Interface.JAX


@pytest.mark.jax
def test_jax_jit():
    """Test that abstract JAX parameters in tapes resolve to 'jax-jit'."""
    try:
        import jax
        import jax.numpy as jnp
    except ImportError:
        pytest.skip("JAX not installed.")

    param = jnp.array(0.5)
    assert not qp.math.is_tracer(param)

    @jax.jit
    def abstract_func(x):
        assert qp.math.is_tracer(x)
        tapes = [
            QuantumScript([qp.RX(x, wires=0)], [qp.expval(qp.PauliZ(0))]),
        ]
        assert _resolve_interface("jax", tapes) == Interface.JAX_JIT

    abstract_func(param)


@pytest.mark.parametrize("interface", ["unsupported_interface", "autograd"])
def test_unsupported(interface):
    """Test that an unsupported interface raises an error."""
    tapes = [
        QuantumScript([qp.RX(0.5, wires=0)], [qp.expval(qp.PauliZ(0))]),
    ]
    with pytest.raises(ValueError, match="'.*' is not a valid Interface."):
        _resolve_interface(interface, tapes)
