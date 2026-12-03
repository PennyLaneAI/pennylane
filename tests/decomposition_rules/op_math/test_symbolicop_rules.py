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
"""Tests for the legacy symbolic-operator decomposition rules."""

# pylint: disable=too-few-public-methods

import pytest

import pennylane2 as qp
from pennylane2.decomposition.resources import Resources, resource_rep
from pennylane2.decomposition_rules.op_math.symbolicop import self_adjoint_legacy
from pennylane2.testing import decomp_rule_to_tape


class CustomOp(qp.operation.LegacyOperator):
    resource_keys = {"key"}

    @property
    def resource_params(self):
        return {"key": 0}


@pytest.mark.unit
def test_self_adjoint_legacy():
    """Tests the self_adjoint decomposition."""

    op = qp.adjoint(CustomOp(0.5, wires=[0, 1, 2]))
    tape = decomp_rule_to_tape(op, self_adjoint_legacy)

    assert tape.operations == [CustomOp(0.5, wires=[0, 1, 2])]
    assert self_adjoint_legacy.compute_resources(**op.resource_params) == Resources(
        {resource_rep(CustomOp, key=0): 1}
    )
