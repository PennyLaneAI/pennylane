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
"""
This module contains tests for class needed to map PennyLane operations to their associated resource
operator.
"""

import numpy as np
import pytest

import pennylane2 as qp
import pennylane2.estimator as re_ops
import pennylane2.estimator.templates as re_temps
import pennylane2.ops as qops
import pennylane2.templates as qtemps
from pennylane2.core.operator import Operation
from pennylane2.estimator.resource_mapping import _map_term_trotter, _map_to_resource_op
from tests.core.operator.operator2_utils import OneWireDynOp


class TestMapToResourceOp:
    """Test the class for mapping PennyLane operations to their resource operators."""

    def test_all_operators_with_resource_ops_mapped(self):
        """Test that everything with both an Operator and a ResourceOperator version
        have a registered mapping.  Bypasses Qubitization for the moment."""

        special_cases = {"Qubitization", "QSVT"}

        for estimator_entry in dir(qp.estimator):
            estimator_val = getattr(qp.estimator, estimator_entry)

            if (
                estimator_entry not in special_cases
                and isinstance(estimator_val, type)
                and issubclass(estimator_val, re_ops.ResourceOperator)
                and estimator_entry in dir(qp)
            ):
                qp_val = getattr(qp, estimator_entry)

                if (
                    isinstance(qp_val, type)
                    and issubclass(qp_val, qp.operation.Operator)
                    and qp_val not in _map_to_resource_op.registry
                ):
                    raise ValueError(
                        f"{estimator_entry} has both a estimator rep {estimator_val} and"
                        f"an operator rep {qp_val} but no mapping in _map_to_resource_op"
                    )

    def test_map_to_resource_op_raises_type_error_if_not_operation(self):
        """Test that a TypeError is raised if the input is not an Operation."""
        with pytest.raises(TypeError, match="is not a valid operation"):
            _map_to_resource_op("oper")

    def test_map_to_resource_op_raises_not_implemented_error(self):
        """Test that a NotImplementedError is raised for a valid Operation."""
        operation = Operation(qp.wires.Wires([4]))
        with pytest.raises(
            NotImplementedError, match="Operation doesn't have a resource equivalent"
        ):
            _map_to_resource_op(operation)

    def test_unknown_subroutine_decomposition(self):
        """Test that if an unknown subroutine is provided, it just uses the decomposition."""

        @qp.templates.Subroutine
        def f(wires):
            qp.X(wires)

        r_op = _map_to_resource_op(f.operator(0))
        assert r_op == re_ops.X()

        @qp.templates.Subroutine
        def g(wires):
            qp.X(wires)
            qp.Y(wires)

        r_op_g = _map_to_resource_op(g.operator(0))
        assert r_op_g == re_ops.Prod([re_ops.X(), re_ops.Y()])

    @pytest.mark.parametrize(
        "operator, expected_res_op",
        [
            (qp.Identity(0), re_ops.Identity()),
            (qp.GlobalPhase(0), re_ops.GlobalPhase()),
            (
                qp.BasisState([0, 1, 0], wires=[0, 1, 2]),
                re_ops.BasisState(num_wires=3, wires=[0, 1, 2]),
            ),
            (
                qp.BasisEmbedding([0, 1, 0], wires=[0, 1, 2]),
                re_ops.BasisState(num_wires=3, wires=[0, 1, 2]),
            ),
            # Single-Qubit Gates
            (qp.Hadamard(0), re_ops.Hadamard()),
            (qp.S(0), re_ops.S()),
            (qp.T(0), re_ops.T()),
            (qp.PauliX(0), re_ops.X()),
            (qp.PauliY(0), re_ops.Y()),
            (qp.PauliZ(0), re_ops.Z()),
            (qp.PhaseShift(0.1, wires=0), re_ops.PhaseShift()),
            (qp.Rot(0.1, 0.2, 0.3, wires=0), re_ops.Rot()),
            (qp.RX(0.1, wires=0), re_ops.RX()),
            (qp.RY(0.1, wires=0), re_ops.RY()),
            (qp.RZ(0.1, wires=0), re_ops.RZ()),
            # Two-Qubit Gates
            (qp.SWAP(wires=(0, 1)), re_ops.SWAP()),
            (qp.SingleExcitation(0.1, wires=(0, 1)), re_ops.SingleExcitation()),
            (qp.CH(wires=(0, 1)), re_ops.CH()),
            (qp.CNOT(wires=(0, 1)), re_ops.CNOT()),
            (qp.ControlledPhaseShift(0.1, wires=(0, 1)), re_ops.ControlledPhaseShift()),
            (qp.CRot(0.1, 0.2, 0.3, wires=(0, 1)), re_ops.CRot()),
            (qp.CRX(0.1, wires=(0, 1)), re_ops.CRX()),
            (qp.CRY(0.1, wires=(0, 1)), re_ops.CRY()),
            (qp.CRZ(0.1, wires=(0, 1)), re_ops.CRZ()),
            (qp.CY(wires=(0, 1)), re_ops.CY()),
            (qp.CZ(wires=(0, 1)), re_ops.CZ()),
            # Three-Qubit Gates
            (qp.CCZ(wires=(0, 1, 2)), re_ops.CCZ()),
            (qp.CSWAP(wires=(0, 1, 2)), re_ops.CSWAP()),
            (qp.Toffoli(wires=(0, 1, 2)), re_ops.Toffoli()),
            # Multi-Qubit Gates
            (qp.MultiRZ(0.1, wires=[0, 1, 2]), re_ops.MultiRZ(num_wires=3)),
            (qp.PauliRot(0.1, "XYZ", wires=[0, 1, 2]), re_ops.PauliRot("XYZ")),
            (
                qp.PCPhase(0.1, dim=3, wires=[0, 1, 2]),
                re_ops.PCPhase(num_wires=3, dim=3, wires=[0, 1, 2]),
            ),
            (
                qp.MultiControlledX(wires=[0, 1, 2]),
                re_ops.MultiControlledX(num_ctrl_wires=2, num_zero_ctrl=0),
            ),
            # Custom/Template Gates
            (qtemps.TemporaryAND(wires=[0, 1, 2]), re_ops.TemporaryAND()),
            (
                qtemps.Reflection(U=qp.Hadamard(0), alpha=0.1, reflection_wires=[0]),
                re_temps.Reflection(
                    num_wires=1, U=re_ops.Hadamard(wires=[0]), alpha=0.1, wires=[0]
                ),
            ),
        ],
    )
    def test_map_to_resource_op(self, operator, expected_res_op):
        """Test that _map_to_resource_op maps to the appropriate resource operator"""
        assert _map_to_resource_op(operator) == expected_res_op

    @pytest.mark.parametrize(
        "operator, expected_res_op",
        [
            (
                qtemps.OutMultiplier(x_wires=[0, 1], y_wires=[2], output_wires=[3, 4]),
                re_temps.OutMultiplier(a_num_wires=2, b_num_wires=1, wires=[0, 1, 2, 3, 4]),
            ),
            (
                qp.SemiAdder(x_wires=[0, 1, 2], y_wires=[3, 4], work_wires=[5]),
                re_temps.SemiAdder(max_register_size=3, wires=[0, 1, 2, 3, 4]),
            ),
            (qtemps.QFT(wires=[0, 1, 2]), re_temps.QFT(num_wires=3, wires=[0, 1, 2])),
            (
                qtemps.AQFT(order=3, wires=[0, 1, 2, 3, 4]),
                re_temps.AQFT(order=3, num_wires=5, wires=[0, 1, 2, 3, 4]),
            ),
            (
                qtemps.IQP(
                    weights=[0.1, 0.2], wires=range(2), pattern=[[[0]], [[1]]], spin_sym=False
                ),
                re_temps.IQP(num_wires=2, pattern=[[[0]], [[1]]], spin_sym=False, wires=[0, 1]),
            ),
            (
                qtemps.BasisRotation(wires=[0, 1, 2, 3], unitary_matrix=np.eye(4)),
                re_temps.BasisRotation(dim=4, wires=[0, 1, 2, 3]),
            ),
            (
                qtemps.Select([qp.PauliX(2), qp.PauliY(2)], control=[0, 1]),
                re_temps.Select(ops=[re_ops.X(), re_ops.Y()], wires=[0, 1, 2]),
            ),
            (
                qtemps.HybridQRAM(
                    bitstrings=["010", "111", "110", "000"],
                    control_wires=[0, 1],
                    target_wires=[2, 3, 4],
                    work_wires=[5, 6, 7, 8, 9],
                    k=1,
                ),
                re_temps.HybridQRAM(
                    data=["010", "111", "110", "000"],
                    num_wires=10,
                    num_select_wires=1,
                    num_control_wires=2,
                    control_wires=[0, 1],
                    target_wires=[2, 3, 4],
                    work_wires=[5, 6, 7, 8, 9],
                ),
            ),
            (
                qtemps.SelectOnlyQRAM(
                    bitstrings=[
                        "000",
                        "101",
                        "010",
                        "111",
                        "000",
                        "101",
                        "010",
                        "111",
                        "000",
                        "101",
                        "010",
                        "111",
                        "000",
                        "101",
                        "010",
                        "111",
                    ],
                    control_wires=(0, 1),
                    target_wires=(2, 3, 4),
                    select_wires=(5, 6),
                    select_value=0,
                ),
                re_temps.SelectOnlyQRAM(
                    data=[
                        "000",
                        "101",
                        "010",
                        "111",
                        "000",
                        "101",
                        "010",
                        "111",
                        "000",
                        "101",
                        "010",
                        "111",
                        "000",
                        "101",
                        "010",
                        "111",
                    ],
                    num_wires=7,
                    num_control_wires=2,
                    num_select_wires=2,
                    control_wires=(0, 1),
                    target_wires=(2, 3, 4),
                    select_wires=(5, 6),
                    select_value=0,
                ),
            ),
            (
                qtemps.BBQRAM(
                    bitstrings=["010", "111", "110", "000"],
                    control_wires=[0, 1],
                    target_wires=[2, 3, 4],
                    work_wires=[5, 6, 7, 8, 9, 10, 11, 12, 13, 14],
                ),
                re_temps.BBQRAM(
                    num_bitstrings=4,
                    size_bitstring=3,
                    num_bit_flips=6,
                    num_wires=15,
                    control_wires=[0, 1],
                    target_wires=[2, 3, 4],
                    work_wires=[5, 6, 7, 8, 9, 10, 11, 12, 13, 14],
                ),
            ),
            (
                qtemps.QROM(
                    bitstrings=[[0, 1], [1, 1], [1, 0]],
                    control_wires=[0, 1],
                    target_wires=[2, 3],
                    work_wires=[4],
                ),
                re_temps.QROM(
                    num_bitstrings=3,
                    size_bitstring=2,
                    select_swap_depth=1,
                    wires=[0, 1, 2, 3, 4],
                ),
            ),
            (
                qtemps.QROMLoad(
                    bitstrings=[[0, 1], [1, 1], [1, 0]],
                    control_wires=[0, 1],
                    target_wires=[2, 3],
                    work_wires=[4],
                ),
                re_temps.QROM(
                    num_bitstrings=3, size_bitstring=2, restored=True, wires=[0, 1, 2, 3, 4]
                ),
            ),
            (
                qtemps.SelectSwap(
                    bitstrings=[[0, 1], [1, 1], [1, 0]],
                    control_wires=[0, 1],
                    target_wires=[2, 3],
                    work_wires=[4],
                ),
                re_temps.QROM(
                    num_bitstrings=3, size_bitstring=2, restored=False, wires=[0, 1, 2, 3, 4]
                ),
            ),
            (
                qtemps.SelectPauliRot(
                    angles=np.array([0.1, 0.2, 0.3, 0.4]),
                    control_wires=[0, 1],
                    target_wire=[2],
                    rot_axis="Y",
                ),
                re_temps.SelectPauliRot(
                    rot_axis="Y", num_ctrl_wires=2, precision=None, wires=[0, 1, 2]
                ),
            ),
            (
                qp.ControlledSequence(qp.RX(0.25, wires=3), control=[0, 1, 2]),
                re_temps.ControlledSequence(
                    base=re_ops.RX(wires=3), num_control_wires=3, wires=[0, 1, 2]
                ),
            ),
            (
                qp.QubitUnitary(np.eye(2), wires=0),
                re_ops.QubitUnitary(num_wires=1, precision=None, wires=[0]),
            ),
            (
                qtemps.SelectPauliRot(
                    angles=np.array([0.1, 0.2, 0.3, 0.4]),
                    control_wires=[0, 1],
                    target_wire=[2],
                    rot_axis="Y",
                ),
                re_temps.SelectPauliRot(
                    rot_axis="Y", num_ctrl_wires=2, precision=None, wires=[0, 1, 2]
                ),
            ),
            (
                qtemps.QuantumPhaseEstimation(qp.PauliZ(2), estimation_wires=[0, 1]),
                re_temps.QPE(base=re_ops.Z(2), num_estimation_wires=2, wires=[0, 1]),
            ),
            (
                qtemps.QuantumPhaseEstimation(
                    qops.MultiControlledX(wires=[0, 1, 2, 3], work_wires=[20, 21]),
                    estimation_wires=[4, 5],
                ),
                re_temps.QPE(
                    base=re_ops.MultiControlledX(3, 0, wires=[0, 1, 2, 3]),
                    num_estimation_wires=2,
                    wires=[4, 5],
                ),
            ),
            (
                qp.TrotterProduct(
                    qp.dot(
                        [0.25, 0.75, -1],
                        [qp.X(0), qp.Z(1), qp.prod(qp.Y(0), qp.Y(2), qp.Y(1))],
                    ),
                    time=1.0,
                    n=10,
                    order=2,
                ),
                re_temps.TrotterProduct(
                    first_order_expansion=[
                        re_ops.RX(wires=[0]),
                        re_ops.RZ(wires=[1]),
                        re_ops.PauliRot("YYY", wires=[0, 2, 1]),
                    ],
                    num_steps=10,
                    order=2,
                ),
            ),
            (  # Nested sums in the TrotterProduct
                qp.TrotterProduct(
                    qp.dot(
                        [0.25, 0.75],
                        [
                            qp.prod(qp.Z(0), qp.Z(1)),
                            qp.dot([0.1, -2.3], [qp.X(0), qp.prod(qp.X(0), qp.X(1))]),
                        ],
                    ),
                    time=1.0,
                    n=10,
                    order=2,
                ),
                re_temps.TrotterProduct(
                    first_order_expansion=[
                        re_ops.Prod(
                            res_ops=(
                                re_ops.CNOT([0, 1]),
                                re_ops.RZ(wires=[1]),
                                re_ops.CNOT([0, 1]),
                            ),
                        ),
                        re_temps.TrotterProduct(
                            first_order_expansion=[
                                re_ops.RX(wires=[0]),
                                re_ops.Prod(
                                    (re_ops.CNOT([0, 1]), re_ops.RX(wires=[1]), re_ops.CNOT([0, 1]))
                                ),
                            ],
                            num_steps=1,
                            order=1,
                        ),
                    ],
                    num_steps=10,
                    order=2,
                ),
            ),
            (
                qp.IntegerComparator(5, geq=False, wires=[0, 1, 2, 3]),
                re_temps.IntegerComparator(value=5, register_size=3, geq=False, wires=[0, 1, 2, 3]),
            ),
            (
                qtemps.MPSPrep(
                    [np.ones((2, 4)), np.ones((4, 2, 2)), np.ones((2, 2))], wires=[0, 1, 2]
                ),
                re_temps.MPSPrep(
                    num_mps_matrices=3, max_bond_dim=4, precision=None, wires=[0, 1, 2]
                ),
            ),
            (
                qtemps.QROMStatePreparation(
                    np.array([0.25] * 16), wires=[0, 1, 2, 3], precision_wires=[4, 5]
                ),
                re_temps.QROMStatePreparation(
                    num_state_qubits=4,
                    precision=np.pi / 4,
                    positive_and_real=True,
                    select_swap_depths=1,
                    wires=[0, 1, 2, 3],
                ),
            ),
            (
                qtemps.QROMStatePreparation(
                    1j * np.array([0.25] * 16), wires=[0, 1, 2, 3], precision_wires=[4, 5]
                ),
                re_temps.QROMStatePreparation(
                    num_state_qubits=4,
                    precision=np.pi / 4,
                    positive_and_real=False,
                    select_swap_depths=1,
                    wires=[0, 1, 2, 3],
                ),
            ),
            (
                qtemps.PhaseGradientStatePrep(wires=[0, 1, 2, 3, 4]),
                re_temps.PhaseGradient(num_wires=5, wires=[0, 1, 2, 3, 4]),
            ),
            (
                qtemps.GQSP(qp.RX(0.3, 0), qp.poly_to_angles([0.1, 0.2j, 0.3], "GQSP"), control=1),
                qp.estimator.GQSP(qp.estimator.RX(), d_plus=2, wires=(0, 1)),
            ),
        ],
    )
    def test_map_to_resource_op_templates(self, operator, expected_res_op):
        """Test that _map_to_resource_op maps templates to the appropriate resource operator"""
        mapped_op = _map_to_resource_op(operator)
        assert mapped_op == expected_res_op
        assert mapped_op.wires == expected_res_op.wires

    @staticmethod
    def _gqsp_all_adjoint(num_ctrl_ops):
        """Explicit resources of a GQSP whose controlled unitaries are all adjoints."""
        factors = [(re_ops.Rot(), num_ctrl_ops + 1)]
        if num_ctrl_ops > 0:
            ctrl_adj = re_ops.Controlled(
                re_ops.Adjoint(re_ops.RX()), num_ctrl_wires=1, num_zero_ctrl=0
            )
            factors.append((ctrl_adj, num_ctrl_ops))
        return re_ops.Prod(factors, wires=(0, 1))

    @pytest.mark.parametrize(
        ("num_ctrl_ops", "shift", "expected"),
        [
            # the degree is read from the number of angle columns
            (5, 0, lambda: re_temps.GQSP(re_ops.RX(), d_plus=5, wires=(0, 1))),
            # a negative shift is absorbed into the controlled unitaries
            (2, -1, lambda: re_temps.GQSP(re_ops.RX(), d_plus=1, d_minus=1, wires=(0, 1))),
            # a positive shift adds a power of the unitary
            (
                2,
                3,
                lambda: re_ops.Prod(
                    (re_temps.GQSP(re_ops.RX(), d_plus=2), re_ops.Pow(re_ops.RX(), 3)),
                    wires=(0, 1),
                ),
            ),
            # all controlled unitaries are adjoints
            (2, -2, lambda: TestMapToResourceOp._gqsp_all_adjoint(2)),
            # the powers that cannot be absorbed are applied as a power of the adjoint
            (
                2,
                -5,
                lambda: re_ops.Prod(
                    (
                        TestMapToResourceOp._gqsp_all_adjoint(2),
                        re_ops.Pow(re_ops.Adjoint(re_ops.RX()), 3),
                    ),
                    wires=(0, 1),
                ),
            ),
            # no controlled unitaries
            (0, 0, lambda: TestMapToResourceOp._gqsp_all_adjoint(0)),
        ],
    )
    def test_map_to_resource_op_gqsp_shift(self, num_ctrl_ops, shift, expected):
        """Test that GQSP maps to the right resources for different degrees and shifts."""
        angles = np.ones([3, num_ctrl_ops + 1])
        op = qtemps.GQSP(qp.RX(0.3, 0), angles, control=1, shift=shift)

        mapped_op = _map_to_resource_op(op)
        expected_res_op = expected()

        # compare the compressed representations, which also compare the factors of a Prod
        assert mapped_op.resource_rep_from_op() == expected_res_op.resource_rep_from_op()
        assert mapped_op.wires == expected_res_op.wires

    def test_map_to_resource_op_trotter_vibronic(self):
        """Test mapping ``TrotterVibronic`` to its resource operator."""
        n_states, n_modes, k, b = 4, 2, 3, 2
        n = int(qp.math.ceil_log2(n_states))
        num_fragments = n_states
        hamiltonian = qp.VibronicHamiltonian(
            constant=np.zeros((num_fragments, n_states, n_states)),
            linear=np.zeros((num_fragments, n_states, n_states, n_modes)),
            quadratic=np.zeros((num_fragments, n_states, n_states, n_modes, n_modes)),
            kinetic=np.einsum("ab,cd->abcd", np.eye(n_states), np.diag(0.3 * np.ones(n_modes))),
        )
        wires = qp.registers(
            {
                "electronic": n,
                "vib_wires": n_modes * k,
                "cache": 2 * k,
                "coefficients": b,
                "phase_gradient": b,
                "work": max(n - 1, b + 1, 2 * k + 2),
            }
        )
        operator = qp.TrotterVibronic(
            evolution_time=0.5,
            num_trotter_steps=3,
            hamiltonian=hamiltonian,
            electronic_wires=wires["electronic"],
            vib_wires=wires["vib_wires"],
            cache_wires=wires["cache"],
            coefficient_wires=wires["coefficients"],
            phase_gradient_wires=wires["phase_gradient"],
            work_wires=wires["work"],
        )

        expected_res_op = re_temps.TrotterVibronic(
            vibronic_ham=re_ops.VibronicHamiltonian(
                num_modes=n_modes, num_states=n_states, grid_size=k, taylor_degree=2
            ),
            num_steps=3,
            order=2,
            phase_grad_precision=2.0**-b,
            coeff_precision=2.0**-b,
            wires=qp.wires.Wires([*wires["electronic"], *wires["vib_wires"]]),
        )

        mapped_op = _map_to_resource_op(operator)
        assert mapped_op == expected_res_op
        assert mapped_op.wires == expected_res_op.wires
        assert mapped_op.vibronic_ham.num_states == n_states
        assert mapped_op.vibronic_ham.num_modes == n_modes
        assert mapped_op.vibronic_ham.grid_size == k
        assert mapped_op.num_steps == 3
        assert mapped_op.order == 2
        assert mapped_op.phase_grad_precision == 2.0**-b
        assert mapped_op.coeff_precision == 2.0**-b

    def test_map_to_resource_op_trotter_vibronic_rejects_too_many_fragments(self):
        """Test that a fragment count above the XOR-fragmentation maximum is rejected.

        ``re_ops.VibronicHamiltonian`` derives its cost from ``num_states`` only.
        """
        n_states, n_modes, k, b = 4, 2, 3, 2
        n = int(qp.math.ceil_log2(n_states))
        num_fragments = n_states + 1  # standard XOR fragmentation allows at most n_states == 4
        hamiltonian = qp.VibronicHamiltonian(
            constant=np.zeros((num_fragments, n_states, n_states)),
            linear=np.zeros((num_fragments, n_states, n_states, n_modes)),
            quadratic=np.zeros((num_fragments, n_states, n_states, n_modes, n_modes)),
            kinetic=np.einsum("ab,cd->abcd", np.eye(n_states), np.diag(0.3 * np.ones(n_modes))),
        )
        wires = qp.registers(
            {
                "electronic": n,
                "vib_wires": n_modes * k,
                "cache": 2 * k,
                "coefficients": b,
                "phase_gradient": b,
                "work": max(n - 1, b + 1, 2 * k + 2),
            }
        )
        operator = qp.TrotterVibronic(
            evolution_time=0.5,
            num_trotter_steps=3,
            hamiltonian=hamiltonian,
            electronic_wires=wires["electronic"],
            vib_wires=wires["vib_wires"],
            cache_wires=wires["cache"],
            coefficient_wires=wires["coefficients"],
            phase_gradient_wires=wires["phase_gradient"],
            work_wires=wires["work"],
        )
        with pytest.raises(ValueError, match="fragment"):
            _map_to_resource_op(operator)

    def test_map_to_resource_op_trotter_vibronic_accepts_fewer_fragments(self):
        """Test that fewer than the maximum number of XOR fragments is accepted."""
        n_states, n_modes, k, b = 4, 2, 3, 2
        n = int(qp.math.ceil_log2(n_states))
        num_fragments = 1  # fewer fragments than the maximum (n_states == 4) is still valid
        hamiltonian = qp.VibronicHamiltonian(
            constant=np.zeros((num_fragments, n_states, n_states)),
            linear=np.zeros((num_fragments, n_states, n_states, n_modes)),
            quadratic=np.zeros((num_fragments, n_states, n_states, n_modes, n_modes)),
            kinetic=np.einsum("ab,cd->abcd", np.eye(n_states), np.diag(0.3 * np.ones(n_modes))),
        )
        wires = qp.registers(
            {
                "electronic": n,
                "vib_wires": n_modes * k,
                "cache": 2 * k,
                "coefficients": b,
                "phase_gradient": b,
                "work": max(n - 1, b + 1, 2 * k + 2),
            }
        )
        operator = qp.TrotterVibronic(
            evolution_time=0.5,
            num_trotter_steps=3,
            hamiltonian=hamiltonian,
            electronic_wires=wires["electronic"],
            vib_wires=wires["vib_wires"],
            cache_wires=wires["cache"],
            coefficient_wires=wires["coefficients"],
            phase_gradient_wires=wires["phase_gradient"],
            work_wires=wires["work"],
        )
        mapped_op = _map_to_resource_op(operator)
        assert mapped_op.vibronic_ham.num_states == n_states

    @pytest.mark.parametrize(
        "operator, expected_res_op",
        (
            (
                qops.ChangeOpBasis(
                    compute_op=qops.T(wires=0),
                    target_op=qops.Z(wires=0),
                ),
                re_ops.ChangeOpBasis(
                    compute_op=re_ops.T(wires=0),
                    target_op=re_ops.Z(wires=0),
                    uncompute_op=re_ops.Adjoint(re_ops.T(wires=0)),
                ),
            ),
            (
                qops.ChangeOpBasis(
                    compute_op=qtemps.QFT(wires=[0, 1, 2]),
                    target_op=qtemps.ControlledSequence(qops.S(wires=2), control=[0, 1]),
                    uncompute_op=qops.adjoint(qtemps.AQFT(order=3, wires=[0, 1, 2, 3, 4])),
                ),
                re_ops.ChangeOpBasis(
                    compute_op=re_temps.QFT(num_wires=3, wires=[0, 1, 2]),
                    target_op=re_temps.ControlledSequence(
                        re_ops.S(wires=2), num_control_wires=2, wires=[0, 1]
                    ),
                    uncompute_op=re_ops.Adjoint(
                        re_temps.AQFT(order=3, num_wires=5, wires=[0, 1, 2, 3, 4])
                    ),
                ),
            ),
            (
                qops.prod(
                    qops.X(0),
                    qops.H(0),
                    qops.Z(1),
                    qops.CNOT([0, 1]),
                    qops.PhaseShift(1.23, wires=2),
                    qops.CRY(1.23, wires=[0, 2]),
                ),
                re_ops.Prod(
                    (
                        re_ops.X(wires=0),
                        re_ops.Hadamard(wires=0),
                        re_ops.Z(wires=1),
                        re_ops.CNOT(wires=[0, 1]),
                        re_ops.PhaseShift(wires=2),
                        re_ops.CRY(wires=[0, 2]),
                    ),
                    wires=[0, 1, 2],
                ),
            ),
            (
                qops.adjoint(
                    qtemps.QROMStatePreparation(
                        state_vector=np.array([1] * (2**3)) / (2 ** (3 / 2)),
                        wires=[0, 1, 2],
                        precision_wires=[3, 4, 5],
                    )
                ),
                re_ops.Adjoint(
                    re_temps.QROMStatePreparation(
                        num_state_qubits=3,
                        precision=np.pi / (2**3),
                        positive_and_real=True,
                        wires=[0, 1, 2],
                    ),
                ),
            ),
            (
                qops.adjoint(qops.T(wires=0)),
                re_ops.Adjoint(re_ops.T(wires=0)),
            ),
            (
                qops.pow(qops.Hadamard(wires=0), z=7),
                re_ops.Pow(re_ops.Hadamard(wires=0), pow_z=7),
            ),
            (
                qops.ctrl(
                    qtemps.SemiAdder(x_wires=[0, 1, 2], y_wires=[3, 4, 5], work_wires=[6, 7, 8]),
                    control=[17, 18],
                    work_wires=[21, 22],
                    work_wire_type="zeroed",
                ),
                re_ops.Controlled(
                    re_temps.SemiAdder(3, wires=[0, 1, 2, 3, 4, 5]),
                    num_ctrl_wires=2,
                    num_zero_ctrl=0,
                    wires=[17, 18],
                ),
            ),
            (
                qops.ctrl(
                    qtemps.AQFT(order=4, wires=[0, 1, 2, 3, 4, 5, 6]),
                    control=[17, 18, 19],
                    control_values=[0, 1, 0],
                    work_wires=[21, 22],
                    work_wire_type="borrowed",
                ),
                re_ops.Controlled(
                    re_temps.AQFT(order=4, num_wires=7, wires=[0, 1, 2, 3, 4, 5, 6]),
                    num_ctrl_wires=3,
                    num_zero_ctrl=2,
                    wires=[17, 18, 19],
                ),
            ),
        ),
    )
    def test_map_to_resource_op_symbolic(self, operator, expected_res_op):
        """Test that _map_to_resource_op maps templates to the appropriate resource operator"""
        mapped_op = _map_to_resource_op(operator)
        assert mapped_op == expected_res_op
        assert mapped_op.wires == expected_res_op.wires

    def test_map_from_registered_rule(self):
        """Use the first applicable rule for an operator without a resource equivalent."""

        @qp.register_condition(lambda **_: False)
        @qp.register_resources({qp.X: 1})
        def unavailable(wires, **_):
            qp.X(wires)

        @qp.register_resources({qp.RX: 1})
        def rotate(phi, wires):
            qp.RX(phi, wires)

        qp.add_decomps(OneWireDynOp, unavailable, rotate)
        assert _map_to_resource_op(OneWireDynOp(0.3, 0)) == re_ops.RX(wires=0)

    def test_map_from_decomposition(self):
        """Test that the decomposition is used when a resource equivalent is not defined"""

        class DummyOp(Operation):  # pylint: disable=too-few-public-methods
            num_wires = 2

            def __init__(self, theta, wires=None):
                super().__init__(theta, wires=wires)

            @staticmethod
            def compute_decomposition(theta, wires):
                return [qp.RX(theta, wires[0]), qp.CNOT(wires)]

        def actual_circ():
            DummyOp(theta=1.23, wires=[0, 1])

        def expected_circ():
            re_ops.RX(wires=0)
            re_ops.CNOT(wires=[0, 1])

        assert re_ops.estimate(actual_circ)() == re_ops.estimate(expected_circ)()

    @pytest.mark.parametrize(
        "operator, expected_res_op",
        (
            (qops.Barrier(wires=[1, 2, 3]), re_ops.Identity()),
            (qops.Snapshot(measurement=qp.state()), re_ops.Identity()),
        ),
    )
    def test_map_to_identity(self, operator, expected_res_op):
        """Test that these special operators map to the identity"""
        assert _map_to_resource_op(operator) == expected_res_op

    def test_map_trotter_cdf(self):
        """Test that TrotterCDF maps to its estimator resource operator, inferring the
        CDF Hamiltonian dimensions (num_orbitals, num_fragments) from the tensor shapes."""
        import pennylane2.estimator.compact_hamiltonian as re_ham
        import pennylane2.numeric_hamiltonians as ham

        num_orbitals, num_two_body = 2, 1
        hamiltonian = ham.CDFHamiltonian(
            core_tensors=np.zeros((num_two_body + 1, num_orbitals, num_orbitals)),
            leaf_tensors=np.zeros((num_two_body + 1, num_orbitals, num_orbitals)),
            nuc_constant=0.0,
        )
        op = qp.TrotterCDF(1.0, 3, hamiltonian, wires=range(2 * num_orbitals))

        expected = re_temps.TrotterCDF(
            re_ham.CDFHamiltonian(num_orbitals=num_orbitals, num_fragments=num_two_body + 1),
            num_steps=3,
            order=2,
            wires=range(2 * num_orbitals),
        )
        mapped = _map_to_resource_op(op)
        assert mapped == expected
        assert mapped.wires == expected.wires

    def test_map_alias_sampling(self):
        """Test that AliasSampling maps to its estimator resource operator."""
        probs = (0.1, 0.2, 0.3, 0.4)
        mu = 4
        req = qp.alias_sampling_wires(len(probs), mu)
        n_wires = sum(req.values())
        target_wires, temp_wires, work_wires = np.split(
            np.arange(n_wires), np.cumsum([req["target_wires"], req["temp_wires"]])
        )
        op = qp.AliasSampling(probs, mu, target_wires, temp_wires, work_wires)
        expected = re_temps.AliasSampling(
            num_coeffs=len(probs),
            precision=2.0 ** (-mu),
            wires=target_wires,
        )
        mapped = _map_to_resource_op(op)
        assert mapped == expected
        assert mapped.wires == expected.wires

    def test_map_alias_sampling_thc(self):
        """Test that AliasSamplingTHC maps to estimator PrepTHC."""
        import pennylane2.estimator.compact_hamiltonian as re_ham

        M, N, aleph = 2, 2, 3
        sizes = qp.alias_sampling_thc_wires(M, N, aleph)
        n = sizes["mu_wires"]
        mu_wires = list(range(n))
        nu_wires = list(range(n, 2 * n))
        work_wires = list(range(2 * n + 1, 2 * n + 1 + sizes["work_wires"]))
        zeta = ((1.0, 0.0), (0.0, 1.0))
        t_ell = (1.0,)
        op = qp.AliasSamplingTHC(M, N, zeta, t_ell, mu_wires, nu_wires, 2 * n, work_wires, aleph)
        expected = re_temps.PrepTHC(
            re_ham.THCHamiltonian(num_orbitals=N // 2, tensor_rank=M),
            coeff_precision=aleph,
        )
        mapped = _map_to_resource_op(op)
        assert mapped == expected

    def test_map_select_thc(self):
        """Test that SelectTHC maps to its estimator resource operator."""
        import pennylane2.estimator.compact_hamiltonian as re_ham

        M, N, beth, num_batches = 2, 4, 3, 1
        wires = qp.registers(qp.select_thc_wires(M, N, beth, num_batches))
        op = qp.SelectTHC(
            tuple(map(tuple, np.ones((M, N // 2)))),
            tuple(map(tuple, np.eye(N // 2))),
            beth,
            *wires.values(),
            num_batches,
        )
        expected = re_temps.SelectTHC(
            re_ham.THCHamiltonian(num_orbitals=N // 2, tensor_rank=M),
            num_batches=num_batches,
            rotation_precision=beth,
        )

        assert _map_to_resource_op(op) == expected


@pytest.mark.parametrize(
    "op, mapped_op",
    (
        (
            qp.X(0),
            qops.Evolution(qp.X(0)),
        ),
        (
            0.5 * qp.X(0),
            qops.Evolution(qops.op_math.SProd(0.5, qp.X(0))),
        ),
        (
            qops.op_math.SProd(3.4, 0.5 * qp.X(0)),
            qops.Evolution(qops.op_math.SProd(1.7, qp.X(0))),
        ),
        (
            1.23 * (qp.X(0) @ qp.Y(1)),
            qops.Evolution(qops.op_math.SProd(1.23, (qp.X(0) @ qp.Y(1)))),
        ),
        (
            qp.dot([1.23, -4.5], [qp.Z(0), qp.Z(1) @ qp.Z(2)]),
            qtemps.TrotterProduct(
                hamiltonian=qops.op_math.Sum(
                    qops.op_math.SProd(1.23, qp.Z(0)),
                    qops.op_math.SProd(-4.5, qp.Z(1) @ qp.Z(2)),
                ),
                n=1,
                order=1,
                time=1,
                check_hermitian=False,
            ),
        ),
        (
            2 * qp.dot([1.23, -4.5], [qp.Z(0), qp.Z(1) @ qp.Z(2)]),
            qtemps.TrotterProduct(
                hamiltonian=qops.op_math.Sum(
                    qops.op_math.SProd(2.46, qp.Z(0)),
                    qops.op_math.SProd(-9.0, qp.Z(1) @ qp.Z(2)),
                ),
                n=1,
                order=1,
                time=1,
                check_hermitian=False,
            ),
        ),
    ),
)
def test_map_term_trotter(op, mapped_op):
    """Test the private _map_term_trotter function"""
    assert _map_term_trotter(op) == mapped_op
