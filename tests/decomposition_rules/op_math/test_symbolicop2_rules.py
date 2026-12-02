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
"""Tests for the Operator2 symbolic-operator decomposition rules."""

import pytest

import pennylane2 as qp
from pennylane2.decomposition_rules.op_math.symbolicop2 import self_adjoint
from pennylane2.testing import decomp_rule_to_tape
from tests.core.operator.operator2_utils import OneWireDynOp
from tests.decomposition.conftest import to_resources


@pytest.mark.unit
def test_self_adjoint():
    """Tests the self_adjoint decomposition."""

    op = qp.adjoint(OneWireDynOp(0.5, wires=[0]))
    tape = decomp_rule_to_tape(op, self_adjoint)

    assert tape.operations == [OneWireDynOp(0.5, wires=[0])]
    assert self_adjoint.compute_resources(**op.arguments) == to_resources({OneWireDynOp: 1})
