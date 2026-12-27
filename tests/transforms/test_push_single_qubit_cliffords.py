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
"""Tests for push_single_qubit_cliffords (not implemented in tape)."""

import pytest

import pennylane2 as qp
from pennylane2.transforms import push_single_qubit_cliffords


def test_pass_name():
    """Test the pass name is set on the push_single_qubit_cliffords transform."""
    assert push_single_qubit_cliffords.pass_name == "push-single-qubit-cliffords"


def test_not_implemented():
    """Test that NotImplementedError is raised when trying to use the transform on a tape."""

    tape = qp.tape.QuantumScript([qp.H(0), qp.T(0)])

    with pytest.raises(NotImplementedError, match="has no defined tape implementation"):
        push_single_qubit_cliffords(tape)


@pytest.mark.catalyst
def test_conversion_to_mlir():
    """Test that the pass is scheduled in the MLIR generated for a qjit-compiled QNode."""

    pytest.importorskip("catalyst")

    @qp.qjit(target="mlir")
    @push_single_qubit_cliffords
    @qp.transforms.to_ppr
    @qp.qnode(qp.device("null.qubit", wires=2))
    def circuit():
        qp.H(0)
        qp.T(0)
        qp.CNOT([0, 1])
        return qp.expval(qp.Z(0))

    assert 'transform.apply_registered_pass "push-single-qubit-cliffords"' in circuit.mlir
