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
"""Shared ``Operator`` subclasses used across the ``tests/core/`` suite."""

# pylint: disable=too-few-public-methods,useless-parent-delegation


import pennylane2 as qp
from pennylane2.core.operator import Operator
from pennylane2.typing import Float, Wire
from pennylane2.wires import Wires


class NonParametricOp(Operator):
    """Non parametric operator2."""

    def __init__(self, wires):
        super().__init__(wires)


class DynOp(Operator):
    """LegacyOperator with one dynamic parameter and wires."""

    dynamic_argnames = ("phi",)

    def __init__(self, phi, wires):
        super().__init__(phi, wires=wires)


class OneWireDynOp(Operator):
    """LegacyOperator with one dynamic parameter and wires."""

    dynamic_argnames = ("phi",)

    arg_specs = {"phi": Float, "wires": Wire[1]}

    def __init__(self, phi, wires):
        super().__init__(phi, wires=wires)


class TwoDynOp(Operator):
    """LegacyOperator with two dynamic parameters."""

    dynamic_argnames = ("phi", "theta")

    def __init__(self, phi, theta, wires):
        super().__init__(phi, theta, wires=wires)


class DynOpWithMatrix(Operator):
    """LegacyOperator with a matrix defined."""

    dynamic_argnames = ("phi", "theta", "omega")

    def __init__(self, phi, theta, omega, wires):
        super().__init__(phi, theta, omega, wires=wires)

    @staticmethod
    def compute_matrix(phi, theta, omega, wires):  # pylint: disable=unused-argument
        return qp.Rot.compute_matrix(phi, theta, omega)


class StaticOp(Operator):
    """LegacyOperator with a static argument."""

    static_argnames = ("label",)

    def __init__(self, label, wires):
        super().__init__(label, wires=wires)


class CompilableOp(Operator):
    """LegacyOperator with a compilable static argument."""

    compilable_argnames = ("n",)

    def __init__(self, n, wires):
        super().__init__(n, wires=wires)


class CompilableDynOp(Operator):
    """LegacyOperator with a dynamic parameter, wires, and a compilable static argument."""

    dynamic_argnames = ("phi",)
    compilable_argnames = ("word",)

    arg_specs = {"phi": Float, "wires": Wire[1]}

    def __init__(self, phi, word, wires):
        super().__init__(phi, word, wires=wires)


class MultiWireOp(Operator):
    """LegacyOperator with two wire arguments."""

    wire_argnames = ("wires", "ctrl_wires")

    def __init__(self, wires, ctrl_wires):
        super().__init__(wires=wires, ctrl_wires=ctrl_wires)


class HybridOp(Operator):
    """LegacyOperator with a hybrid argument that can contain Operator leaves."""

    hybrid_argnames = ("ops",)

    def __init__(self, ops, wires):
        super().__init__(ops, wires=wires)


class ParametrizedHybridOp(Operator):

    dynamic_argnames = ("params",)

    wire_argnames = ("wires",)

    hybrid_argnames = ("op",)

    arg_specs = {"params": Float[-1], "wires": Wire[-1]}

    def __init__(self, params, wires, op):
        super().__init__(params, wires, op)


class HybridWireOp(Operator):
    """LegacyOperator with a wire argument that is also a hybrid argument."""

    wire_argnames = ("pytree_wires",)
    hybrid_argnames = ("pytree_wires",)

    def __init__(self, pytree_wires):
        super().__init__([Wires(w) for w in pytree_wires])


class MixedHybridOp(Operator):
    """LegacyOperator with dynamic, non-hybrid wires, hybrid wires, and hybrid ops."""

    dynamic_argnames = ("phi",)
    wire_argnames = ("wires", "pytree_wires")
    hybrid_argnames = ("ops", "pytree_wires")

    def __init__(self, phi, ops, pytree_wires, wires):
        super().__init__(phi, ops, [Wires(w) for w in pytree_wires], wires=wires)


class FullOp(Operator):
    """LegacyOperator using dynamic, static, and hybrid argument groups."""

    dynamic_argnames = ("phi",)
    static_argnames = ("static",)
    hybrid_argnames = ("hybrid",)

    def __init__(self, phi, static, hybrid, wires):
        super().__init__(phi, static, hybrid, wires=wires)


class OpBuildsNestedOp(Operator):
    """LegacyOperator that builds a sub-operator based on input wires."""

    def __init__(self, wires):
        _ = NonParametricOp(wires[1])
        super().__init__(wires)
