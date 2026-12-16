# Copyright 2024 Xanadu Quantum Technologies Inc.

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
Tests for the transform diagonalize_measurements, which diagonalizes unsupported
observables in measurements on a tape.
"""

import numpy as np
import pytest

import pennylane2 as qp
from pennylane2 import Hadamard, X, Y, Z
from pennylane2.core.qscript import QuantumScript
from pennylane2.measurements import ExpectationMP, SampleMP, VarianceMP
from pennylane2.ops.op_math import Adjoint2, Pow2
from pennylane2.pauli import diagonalize_qwc_pauli_words
from pennylane2.transforms.diagonalize_measurements import (
    _check_if_diagonalizing,
    _diagonalize_all_pauli_obs,
    _diagonalize_observable,
    _diagonalize_subset_of_pauli_obs,
    diagonalize_measurements,
    null_postprocessing,
)


class TestDiagonalizeObservable:
    """Tests for the _diagonalize_observable method"""

    @pytest.mark.parametrize("obs", [X(1), Y(2), Z(3), Hadamard(0)])
    def test_diagonalize_observable_single_observable(self, obs):
        """Test the diagonalize_observables function for X, Y, Z and H"""

        diagonalizing_gates, new_obs, _diag_obs = _diagonalize_observable(obs)

        assert diagonalizing_gates == obs.diagonalizing_gates()
        assert new_obs == Z(obs.wires)
        assert _diag_obs == ({obs}, {obs.wires[0]})

    @pytest.mark.parametrize("obs, diagonalize", [(X(1), False), (Y(3), True), (Hadamard(0), True)])
    def test_supported_base_obs_arg(self, obs, diagonalize):
        """Test that observables are diagonalized or not depending on whether the observable
        type is included in supported_base_obs"""

        device_supported_obs = [qp.X, qp.Z]

        diagonalizing_gates, new_obs, _visited_obs = _diagonalize_observable(
            obs, supported_base_obs=device_supported_obs
        )
        assert _visited_obs == ({obs}, {obs.wires[0]})

        if diagonalize:
            assert diagonalizing_gates == obs.diagonalizing_gates()
            assert new_obs == Z(obs.wires)
        else:
            assert diagonalizing_gates == []
            assert new_obs == obs

    @pytest.mark.parametrize("obs, apply_gates", [(X(0), True), (Y(2), True), (Y(3), False)])
    def test_visited_obs_arg(self, obs, apply_gates):
        """Test that if _visited_obs includes previously encountered observables that overlap
        with the observable to be diagonalized, this is taken into account"""

        visited_obs = ({Y(3), Z(1)}, {3, 1})

        diagonalizing_gates, new_obs, new_visited_obs = _diagonalize_observable(
            obs, _visited_obs=visited_obs
        )

        if apply_gates:
            assert diagonalizing_gates == obs.diagonalizing_gates()
            assert new_obs == Z(obs.wires)
        else:
            assert diagonalizing_gates == []
            assert new_obs == Z(obs.wires)

        if obs in visited_obs[0]:
            assert new_visited_obs == visited_obs
        else:
            assert new_visited_obs == ([Y(3), Z(1), obs], [3, 1, obs.wires[0]])

    @pytest.mark.parametrize(
        "compound_obs, expected_res, base_obs",
        [
            (X(0) @ Y(2), Z(0) @ Z(2), [X(0), Y(2)]),  # prod
            (X(1) + Y(2), Z(1) + Z(2), [X(1), Y(2)]),  # sum
            (2 * X(1), 2 * Z(1), [X(1)]),  # sprod
            (
                qp.ops.LinearCombination([2, 3], [X(0), Y(1)]),
                qp.ops.LinearCombination([2, 3], [Z(0), Z(1)]),
                [X(0), Y(1)],
            ),  # hamiltonian
            (
                qp.ops.LinearCombination([2, 3], [X(0) @ Y(2), 3 * Y(1)]),
                qp.ops.LinearCombination([2, 3], [Z(0) @ Z(2), 3 * Z(1)]),
                [X(0), Y(2), Y(1)],
            ),  # hamiltonian with composite terms
            (
                X(1) + 2 * Y(3) + X(0) @ (3 * Z(4)) + X(0) @ (Y(3) + Z(4)),
                Z(1) + 2 * Z(3) + Z(0) @ (3 * Z(4)) + Z(0) @ (Z(3) + Z(4)),
                [X(1), Y(3), X(0), Z(4)],
            ),  # nested messy sum
        ],
    )
    def test_compound_observables(self, compound_obs, expected_res, base_obs):
        """Test that _diagonalize_observable works on compound observables"""

        diagonalizing_gates, new_obs, visited_obs = _diagonalize_observable(compound_obs)

        expected_diag_gates = np.concatenate([o.diagonalizing_gates() for o in base_obs])

        assert new_obs == expected_res
        assert visited_obs == (set(base_obs), {o.wires[0] for o in base_obs})
        assert diagonalizing_gates == list(expected_diag_gates)

    @pytest.mark.parametrize(
        "compound_obs, expected_res, base_obs",
        [
            (X(0) @ Y(2), X(0) @ Z(2), [X(0), Y(2)]),  # prod
            (X(1) + Y(2), X(1) + Z(2), [X(1), Y(2)]),  # sum
            (2 * X(1), 2 * X(1), [X(1)]),  # sprod
            (
                qp.ops.LinearCombination([2, 3], [X(0), Y(1)]),
                qp.ops.LinearCombination([2, 3], [X(0), Z(1)]),
                [X(0), Y(1)],
            ),  # hamiltonian
            (
                qp.ops.LinearCombination([2, 3], [X(0) @ Y(2), 3 * Y(1)]),
                qp.ops.LinearCombination([2, 3], [X(0) @ Z(2), 3 * Z(1)]),
                [X(0), Y(2), Y(1)],
            ),  # hamiltonian with composite terms
            (
                X(1) + 2 * Hadamard(3) + X(0) @ (3 * Z(4)) + X(0) @ (Hadamard(3) + Z(4)),
                X(1) + 2 * Z(3) + X(0) @ (3 * Z(4)) + X(0) @ (Z(3) + Z(4)),
                [X(1), Hadamard(3), X(0), Z(4)],
            ),  # nested messy sum
        ],
    )
    def test_compound_observables_supported_base_obs(self, compound_obs, expected_res, base_obs):
        """Test supported_base_obs argument works as expected for compound observables"""

        device_supported_obs = (qp.X, qp.Z)
        diagonalizing_gates, new_obs, visited_obs = _diagonalize_observable(
            compound_obs, supported_base_obs=device_supported_obs
        )

        diag_obs = [o for o in base_obs if isinstance(o, (Y, Hadamard))]

        expected_diag_gates = (
            np.concatenate([o.diagonalizing_gates() for o in diag_obs]) if diag_obs else []
        )

        assert new_obs == expected_res
        assert visited_obs == (set(base_obs), {o.wires[0] for o in base_obs})
        assert diagonalizing_gates == list(expected_diag_gates)

    def test_compound_observable_with_duplicate_terms(self):
        """Test that when a compound observable includes duplicate terms, it only adds
        the diagonalizing gates once"""

        obs = X(0) + Z(2) + X(0) @ Z(3)

        diagonalizing_gates, new_obs, new_visited_obs = _diagonalize_observable(obs)

        assert new_visited_obs == ({X(0), Z(2), Z(3)}, {0, 2, 3})
        assert diagonalizing_gates == X(0).diagonalizing_gates()
        assert new_obs == Z(0) + Z(2) + Z(0) @ Z(3)

    def test_symbolic_observable_with_trainable_base(self):
        """Test that a symbolic observable whose base has trainable parameters, such as a
        scaled Hermitian, is diagonalized without error"""

        matrix = np.array([[1.2, 0.1], [0.1, -0.4]])
        obs = 0.75 * qp.Hermitian(matrix, 0)

        diagonalizing_gates, new_obs, _visited_obs = _diagonalize_observable(obs)

        assert diagonalizing_gates == []
        assert qp.equal(new_obs, 0.75 * qp.Hermitian(matrix, 0))

    def test_symbolic_observable_keeps_scalar_and_pauli_rep(self):
        """Test that the scalar coefficient and the Pauli representation of a symbolic
        observable are preserved when its base is diagonalized"""

        diagonalizing_gates, new_obs, _visited_obs = _diagonalize_observable(0.5 * X(0))

        assert diagonalizing_gates == X(0).diagonalizing_gates()
        assert qp.equal(new_obs, 0.5 * Z(0))
        assert new_obs.pauli_rep == qp.pauli.PauliSentence({qp.pauli.PauliWord({0: "Z"}): 0.5})

    @pytest.mark.parametrize(
        "obs, expected_obs",
        [
            (Adjoint2(X(0)), Adjoint2(Z(0))),
            (Pow2(X(0), 1), Pow2(Z(0), 1)),
            (Adjoint2(X(0) @ Y(1)), Adjoint2(Z(0) @ Z(1))),
            (Pow2(X(0) @ Y(1), 1), Pow2(Z(0) @ Z(1), 1)),
        ],
    )
    def test_symbolic_observable_on_new_core_hierarchy(self, obs, expected_obs):
        """Test that a symbolic observable whose flattened data nests the base instead of keeping
        it at the top level, as Adjoint2 and Pow2 do, is rebuilt around its diagonalized base"""

        diagonalizing_gates, new_obs, _visited_obs = _diagonalize_observable(obs)

        assert diagonalizing_gates == obs.base.diagonalizing_gates()
        assert type(new_obs) is type(obs)
        assert qp.equal(new_obs, expected_obs)
        assert new_obs.base.pauli_rep == qp.pauli.PauliSentence(
            {qp.pauli.PauliWord({w: "Z" for w in obs.base.wires}): 1}
        )

    @pytest.mark.parametrize("obs", [X(0) + 2 * qp.Identity(), X(0) + 2 * qp.Identity(wires=2)])
    def test_with_identity(self, obs):
        """Test that observables with Identity are supported and Identity remains unchanged"""

        gates, new_obs, visited_obs = _diagonalize_observable(obs)

        assert gates == X(0).diagonalizing_gates()
        assert new_obs[0] == Z(0)  # X(0) is diagonalized
        assert new_obs[1] == obs[1]  # Identity is unchanged
        assert visited_obs == ({X(0)}, {0})

    @pytest.mark.parametrize(
        "obs", [X(0) + 1.7 * X(2) + X(0) @ Y(2), X(0) + 2.3 * X(2) + X(0) @ Z(2)]
    )
    def test_non_commuting_measurements(self, obs):
        """Test that when a compound observable includes non-commuting observables, it raises
        an error"""

        obs = X(0) + Z(2) + X(0) @ Y(2)

        with pytest.raises(ValueError, match="Expected measurements on the same wire to commute"):
            _ = _diagonalize_observable(obs)

    @pytest.mark.parametrize(
        "obs", [X(0) + 1.7 * X(2) + X(0) @ Y(2), X(0) + 2.3 * X(2) + X(0) @ Z(2)]
    )
    def test_non_commuting_measurements_with_supported_obs(self, obs):
        """Test that when a compound observable includes non-commuting observables, it raises
        an error, even if some of those observables aren't being diagonalized"""

        device_supported_obs = ["PauliX", "PauliZ"]

        with pytest.raises(ValueError, match="Expected measurements on the same wire to commute"):
            _ = _diagonalize_observable(obs, supported_base_obs=device_supported_obs)

    def test_diagonalizing_unknown_observable(self):
        """Test that an unknown observable is left undiagonalized"""

        class MyObs(qp.operation.Operator):  # pylint: disable=too-few-public-methods

            @property
            def name(self):
                return f"MyObservable[{self.wires}]"

        initial_tape = qp.tape.QuantumScript([], [qp.expval(MyObs(wires=[2]))])
        tapes, _ = diagonalize_measurements([initial_tape])
        assert tapes[0].operations == []
        assert tapes[0].measurements == [ExpectationMP(MyObs(wires=[2]))]

    @pytest.mark.parametrize(
        "obs, input_visited_obs, switch_basis, expected_res",
        [
            (X(0), (set(), set()), True, (True, ({X(0)}, {0}))),
            (X(0), (set(), set()), False, (False, ({X(0)}, {0}))),
            (X(0), ({X(0)}, {0}), False, (False, ({X(0)}, {0}))),
            (X(0), ({X(0)}, {0}), True, (False, ({X(0)}, {0}))),
        ],
    )
    def test_check_if_diagonalising(self, obs, input_visited_obs, switch_basis, expected_res):
        """Test that _check_if_diagonalizing returns True or False based on whether the
        observable is supported, and whether its already been diagonalized previously"""
        diagonalize, output_visited_obs = _check_if_diagonalizing(
            obs, input_visited_obs, switch_basis
        )

        assert (diagonalize, output_visited_obs) == expected_res

    @pytest.mark.parametrize(
        "obs, _visited_obs, raise_error",
        [(Y(1), ({X(0)}, {0}), False), (Y(1), ({Y(1)}, {1}), False), (Y(1), ({X(1)}, {1}), True)],
    )
    def test_check_if_diagonalizing_raises_error(self, obs, _visited_obs, raise_error):
        """Test that _check_if_diagonalizing raises an error if the observable should be
        diagonalized, but a different observable on that wire has already been diagonalized"""
        if raise_error:
            with pytest.raises(
                ValueError, match="Expected measurements on the same wire to commute"
            ):
                _ = _check_if_diagonalizing(obs, _visited_obs, switch_basis=True)
            with pytest.raises(
                ValueError, match="Expected measurements on the same wire to commute"
            ):
                _ = _check_if_diagonalizing(obs, _visited_obs, switch_basis=False)

        else:
            _ = _check_if_diagonalizing(obs, _visited_obs, switch_basis=True)
            _ = _check_if_diagonalizing(obs, _visited_obs, switch_basis=False)


class TestDiagonalizeTapeMeasurements:
    """Tests the diagonalize_measurements transform"""

    def test_no_observables_mp_on_all_wires(self):
        """Test a circuit on a measurement on all wires without an observable."""

        tape = qp.core.QuantumScript([], [qp.probs()])
        out = qp.transforms.diagonalize_measurements(tape)[0][0]
        qp.assert_equal(out.measurements[0], qp.probs())

    def test_mcm_measurements_raise_error(self):
        """Test that an error is raised if the tape contains measurements of mid-circuit measurements."""

        m0 = qp.measure(0)
        tape = QuantumScript(m0.measurements, [qp.expval(X(1)), qp.expval(m0)])

        with pytest.raises(ValueError, match="not currently compatible with measurements of mcms"):
            diagonalize_measurements(tape)

    @pytest.mark.parametrize("to_eigvals", [True, False])
    def test_diagonalize_all_measurements(self, to_eigvals):
        """Test that the diagonalize_measurements transform diagonalizes the measurements on the tape"""

        measurements = [qp.expval(X(0)), qp.var(X(1) + Y(2))]

        tape = QuantumScript([], measurements=measurements)
        tapes, fn = diagonalize_measurements(tape, to_eigvals=to_eigvals)
        new_tape = tapes[0]

        if to_eigvals:
            assert len(new_tape.measurements) == 2
            assert isinstance(new_tape.measurements[0], ExpectationMP)
            assert isinstance(new_tape.measurements[1], VarianceMP)
            assert new_tape.measurements[0].wires == qp.wires.Wires([0])
            assert new_tape.measurements[1].wires == qp.wires.Wires([1, 2])
            # pylint: disable-next=protected-access
            assert qp.math.allclose(sorted(new_tape.measurements[0]._eigvals), [-1.0, 1.0])
            assert qp.math.allclose(
                # pylint: disable-next=protected-access
                sorted(new_tape.measurements[1]._eigvals),
                [-2.0, 0.0, 0.0, 2.0],
            )
        else:
            assert new_tape.measurements == [qp.expval(Z(0)), qp.var(Z(1) + Z(2))]
        assert new_tape.operations == diagonalize_qwc_pauli_words([X(0), X(1), Y(2)])[0]

        assert fn == null_postprocessing

    @pytest.mark.parametrize(
        "obs, expected_obs, diag_gates",
        [
            (X(1) + Y(2), Z(1) + Z(2), [qp.RY(-np.pi / 2, 1), qp.RX(np.pi / 2, 2)]),
            (3 * X(1), 3 * Z(1), [qp.RY(-np.pi / 2, 1)]),
            (
                qp.X(1) @ qp.Y(2),
                qp.Z(1) @ qp.Z(2),
                [qp.RY(-np.pi / 2, 1), qp.RX(np.pi / 2, 2)],
            ),
            (
                qp.ops.LinearCombination([2, 1], [X(1), Y(2)]),
                qp.ops.LinearCombination([2, 1], [Z(1), Z(2)]),
                [qp.RY(-np.pi / 2, 1), qp.RX(np.pi / 2, 2)],
            ),
        ],
    )
    @pytest.mark.parametrize("to_eigvals", [True, False])
    def test_diagonalize_all_measurements_composite_obs(
        self, obs, expected_obs, diag_gates, to_eigvals
    ):
        """Test that the diagonalize_measurements transform diagonalizes composite obs with a pauli_rep
        when diagonalizing all measurements"""

        assert obs.pauli_rep is not None

        measurements = [qp.expval(obs)]

        tape = QuantumScript([], measurements=measurements)
        tapes, fn = diagonalize_measurements(tape, to_eigvals=to_eigvals)
        new_tape = tapes[0]

        if to_eigvals:
            assert new_tape.measurements == [
                ExpectationMP(eigvals=obs.eigvals(), wires=obs.wires),
            ]
        else:
            assert new_tape.measurements == [qp.expval(expected_obs)]
        assert new_tape.operations == diag_gates

        assert fn == null_postprocessing

    def test_diagonalize_subset_of_measurements(self):
        """Test that the diagonalize_measurements transform diagonalizes the measurements on the tape
        when diagonalizing a subset of the measurements"""
        measurements = [qp.expval(X(0)), qp.var(X(1) + Y(2))]

        tape = QuantumScript([], measurements=measurements)
        tapes, fn = diagonalize_measurements(tape, supported_base_obs={qp.Z, qp.Hadamard})
        new_tape = tapes[0]

        assert new_tape.measurements == [qp.expval(Z(0)), qp.var(Z(1) + Z(2))]
        assert (
            new_tape.operations
            == X(0).diagonalizing_gates() + X(1).diagonalizing_gates() + Y(2).diagonalizing_gates()
        )

        assert fn == null_postprocessing

    def test_identity_with_scalar_coefficient(self):
        """Test that the coefficient of an identity term is kept when diagonalizing the
        measurements of a tape"""
        measurements = [qp.expval(X(0) + 3.5 * qp.Identity(0))]

        tape = QuantumScript([], measurements=measurements)
        tapes, fn = diagonalize_measurements(tape)
        new_tape = tapes[0]

        assert new_tape.measurements == [qp.expval(Z(0) + 3.5 * qp.Identity(0))]
        assert new_tape.operations == diagonalize_qwc_pauli_words([X(0)])[0]

        assert fn == null_postprocessing

    def test_symbolic_observable_with_trainable_base(self):
        """Test that a measurement of a symbolic observable whose base has trainable
        parameters, such as a scaled Hermitian, is diagonalized without error"""
        matrix = np.array([[1.2, 0.1], [0.1, -0.4]])
        measurements = [qp.expval(0.75 * qp.Hermitian(matrix, 0))]

        tape = QuantumScript([], measurements=measurements)
        tapes, fn = diagonalize_measurements(tape)
        new_tape = tapes[0]

        assert qp.equal(new_tape.measurements[0].obs, 0.75 * qp.Hermitian(matrix, 0))
        assert new_tape.operations == []

        assert fn == null_postprocessing

    @pytest.mark.parametrize(
        "obs, expected_obs",
        [
            (Adjoint2(X(0)), Adjoint2(Z(0))),
            (Pow2(X(0), 1), Pow2(Z(0), 1)),
            (Adjoint2(X(0) @ Y(1)), Adjoint2(Z(0) @ Z(1))),
            (Pow2(X(0) @ Y(1), 1), Pow2(Z(0) @ Z(1), 1)),
        ],
    )
    def test_symbolic_observable_on_new_core_hierarchy(self, obs, expected_obs):
        """Test that a measurement of a symbolic observable whose flattened data nests the base,
        as Adjoint2 and Pow2 do, is diagonalized in the basis of its own base"""

        tape = QuantumScript([], measurements=[qp.expval(obs)])
        tapes, fn = diagonalize_measurements(tape)
        new_tape = tapes[0]

        assert qp.equal(new_tape.measurements[0].obs, expected_obs)
        assert new_tape.operations == diagonalize_qwc_pauli_words([obs.base])[0]

        assert fn == null_postprocessing

    @pytest.mark.parametrize(
        "obs",
        [Adjoint2(X(0)), Pow2(X(0), 1), Adjoint2(X(0) @ Y(1)), Pow2(X(0) @ Y(1), 1)],
    )
    def test_symbolic_observable_on_new_core_hierarchy_expectation(self, obs):
        """Test that diagonalizing a measurement of an Adjoint2 or a Pow2 gives the same
        expectation value as measuring the observable directly"""

        dev = qp.device("default.qubit", wires=2)

        def circuit():
            qp.RY(0.4, 0)
            qp.RY(0.9, 1)
            return qp.expval(obs)

        expected = qp.QNode(circuit, dev)()
        diagonalized = qp.transforms.diagonalize_measurements(qp.QNode(circuit, dev))()

        assert qp.math.allclose(diagonalized, expected)

    @pytest.mark.parametrize("to_eigvals", [True, False])
    @pytest.mark.parametrize("supported_base_obs", [{qp.Z}, {qp.Z, qp.Hadamard}])
    def test_with_duplicate_measurements(self, to_eigvals, supported_base_obs):
        """Test that the diagonalize_measurements transform diagonalizes the measurements
        on the tape correctly when the same observable is used more than once"""
        # pylint: disable=protected-access

        if to_eigvals and supported_base_obs != {qp.Z}:
            pytest.skip("to_eigvals is not supported when not diagonalizing all gates")

        measurements = [qp.expval(X(0)), qp.var(X(1) + Y(2)), qp.sample(X(0) @ Y(2))]

        tape = QuantumScript([], measurements=measurements)
        tapes, fn = diagonalize_measurements(
            tape, supported_base_obs=supported_base_obs, to_eigvals=to_eigvals
        )
        new_tape = tapes[0]

        if to_eigvals:
            assert len(new_tape.measurements) == 3
            assert isinstance(new_tape.measurements[0], ExpectationMP)
            assert isinstance(new_tape.measurements[1], VarianceMP)
            assert isinstance(new_tape.measurements[2], SampleMP)
            assert new_tape.measurements[0].wires == qp.wires.Wires([0])
            assert new_tape.measurements[1].wires == qp.wires.Wires([1, 2])
            assert new_tape.measurements[2].wires == qp.wires.Wires([0, 2])
            assert np.allclose(sorted(new_tape.measurements[0]._eigvals), [-1.0, 1])
            assert np.allclose(sorted(new_tape.measurements[1]._eigvals), [-2.0, 0, 0, 2.0])
            assert np.allclose(sorted(new_tape.measurements[2]._eigvals), [-1.0, -1.0, 1.0, 1.0])
        else:
            assert new_tape.measurements == [
                qp.expval(Z(0)),
                qp.var(Z(1) + Z(2)),
                qp.sample(Z(0) @ Z(2)),
            ]
        assert (
            new_tape.operations
            == X(0).diagonalizing_gates() + X(1).diagonalizing_gates() + Y(2).diagonalizing_gates()
        )

        assert fn == null_postprocessing

    @pytest.mark.parametrize(
        "measurements",
        (
            [qp.expval(X(0)), qp.var(Z(0) + Y(2))],
            [qp.expval(X(0)), qp.var(X(0) + Y(2)), qp.sample()],
        ),
    )
    @pytest.mark.parametrize("supported_base_obs", [{qp.Z}, {qp.Z, qp.Hadamard}])
    def test_non_commuting_observables_raise_an_error(self, measurements, supported_base_obs):
        """Test that the diagonalize_measurements raises an error as expected if the tape contains
        non-commuting observables"""

        tape = QuantumScript([], measurements=measurements)

        with pytest.raises(ValueError, match="Expected measurements on the same wire to commute"):
            _ = diagonalize_measurements(tape, supported_base_obs=supported_base_obs)

    @pytest.mark.parametrize("to_eigvals", [True, False])
    def test_diagonalize_all_pauli_obs_with_no_obs_mp(self, to_eigvals):
        """Test that _diagonalize_all_pauli_obs correctly handles tapes where some
        measurements don't have an observable"""

        measurements = [qp.expval(X(0)), qp.var(Y(1)), qp.sample(wires=[2, 3])]

        tape = QuantumScript([], measurements=measurements)
        diagonalizing_gates, new_measurements = _diagonalize_all_pauli_obs(
            tape, to_eigvals=to_eigvals
        )

        if to_eigvals:
            assert new_measurements == [
                ExpectationMP(eigvals=[1.0, -1], wires=[0]),
                VarianceMP(eigvals=[1.0, -1], wires=[1]),
                SampleMP(wires=[2, 3]),
            ]
        else:
            assert new_measurements == [
                qp.expval(Z(0)),
                qp.var(Z(1)),
                qp.sample(wires=[2, 3]),
            ]
        assert diagonalizing_gates == diagonalize_qwc_pauli_words([X(0), Y(1)])[0]

    @pytest.mark.parametrize("supported_base_obs", [{qp.Z}, {qp.Z, qp.Hadamard}])
    @pytest.mark.parametrize("to_eigvals", [True, False])
    def test_diagonalize_subset_of_pauli_obs_with_no_obs_mp(self, supported_base_obs, to_eigvals):
        """Test that _diagonalize_subset_of_pauli_obs correctly handles tapes where some
        measurements don't have an observable"""

        if to_eigvals and supported_base_obs != {qp.Z}:
            pytest.skip("to_eigvals is not supported when not diagonalizing all gates")

        measurements = [qp.expval(X(0)), qp.var(Y(1)), qp.sample(wires=[2, 3])]

        tape = QuantumScript([], measurements=measurements)
        diagonalizing_gates, new_measurements = _diagonalize_subset_of_pauli_obs(
            tape, supported_base_obs=supported_base_obs, to_eigvals=to_eigvals
        )

        if to_eigvals:
            assert new_measurements == [
                ExpectationMP(eigvals=[1.0, -1], wires=[0]),
                VarianceMP(eigvals=[1.0, -1], wires=[1]),
                SampleMP(wires=[2, 3]),
            ]
        else:
            assert new_measurements == [
                qp.expval(Z(0)),
                qp.var(Z(1)),
                qp.sample(wires=[2, 3]),
            ]
        assert diagonalizing_gates == X(0).diagonalizing_gates() + Y(1).diagonalizing_gates()

    @pytest.mark.parametrize("supported_base_obs", [{qp.Z}, {qp.Z, qp.Hadamard}])
    @pytest.mark.parametrize("to_eigvals", [True, False])
    def test_diagonalize_subset_of_pauli_obs_with_overlapping_basis_sampling(
        self, supported_base_obs, to_eigvals
    ):
        """Test that _diagonalize_subset_of_pauli_obs correctly handles tapes where some
        measurements sample the computational basis states and don't have an observable,
        and other observables are on overlapping wires, but all measurements are commuting"""

        if to_eigvals and supported_base_obs != {qp.Z}:
            pytest.skip("to_eigvals is not supported when not diagonalizing all gates")

        measurements = [qp.expval(Z(0)), qp.var(Y(1)), qp.sample(wires=[0])]

        tape = QuantumScript([], measurements=measurements)
        diagonalizing_gates, new_measurements = _diagonalize_subset_of_pauli_obs(
            tape, supported_base_obs=supported_base_obs, to_eigvals=to_eigvals
        )

        if to_eigvals:
            assert new_measurements == [
                ExpectationMP(eigvals=[1.0, -1], wires=[0]),
                VarianceMP(eigvals=[1.0, -1], wires=[1]),
                SampleMP(wires=[0]),
            ]
        else:
            assert new_measurements == [
                qp.expval(Z(0)),
                qp.var(Z(1)),
                qp.sample(wires=[0]),
            ]
        assert diagonalizing_gates == Y(1).diagonalizing_gates()

    def test_decomposing_subset_of_obs(self):
        """Test that passing a list of supported obs to the diagonalize_measurements transform
        diagonalizes only the unsupported base observables"""
        measurements = [
            qp.expval(X(0)),
            qp.var(X(1) + Y(2) @ X(1)),
            qp.counts(X(0) @ (2.3 * Y(2))),
        ]

        tape = QuantumScript([], measurements=measurements)

        tapes, fn = diagonalize_measurements(tape, supported_base_obs=[qp.X, qp.Z])

        new_tape = tapes[0]

        assert new_tape.measurements == [
            qp.expval(X(0)),
            qp.var(X(1) + Z(2) @ X(1)),
            qp.counts(X(0) @ (2.3 * Z(2))),
        ]
        assert new_tape.operations == Y(2).diagonalizing_gates()

        assert fn == null_postprocessing

    @pytest.mark.parametrize(
        "supported_base_obs", (["PauliC", "PauliZ"], ["PauliX", "PauliZ"], [X(0), qp.Z(1)])
    )
    def test_bad_obs_input_raises_error(self, supported_base_obs):
        """Test that if a value is passed to supported_base_obs that can't be interpreted, a clear error is raised"""

        with pytest.raises(ValueError, match="Supported base observables must be a subset of"):
            _ = diagonalize_measurements(
                QuantumScript([], measurements=[]), supported_base_obs=supported_base_obs
            )

    @pytest.mark.parametrize("supported_base_obs", [{qp.Z, qp.X}, {qp.X, qp.Hadamard}])
    def test_bad_to_eigvals_input_raises_error(self, supported_base_obs):
        """Test that to_eigvals=True raises an error if only using a subset of operators"""

        with pytest.raises(
            ValueError, match="Using to_eigvals=True requires diagonalizing all observables"
        ):
            _ = diagonalize_measurements(
                QuantumScript([]), supported_base_obs=supported_base_obs, to_eigvals=True
            )

    @pytest.mark.parametrize("to_eigvals", [True, False])
    @pytest.mark.parametrize("supported_base_obs", ([qp.Z], [qp.Z, qp.X], [qp.Z, qp.X, qp.Y]))
    @pytest.mark.parametrize("shots", [None, 2000, (4000, 5000, 6000)])
    def test_qnode_integration(self, to_eigvals, supported_base_obs, shots, seed):

        if to_eigvals and supported_base_obs != [qp.Z]:
            pytest.skip("to_eigvals is not supported when not diagonalizing all gates")

        dev = qp.device("default.qubit", seed=seed)

        @qp.set_shots(shots)
        @qp.qnode(dev)
        def circuit():
            qp.RX(1.23, 1)
            qp.RY(2.46, 0)
            return qp.expval(X(0)), qp.var(X(1) + Y(2))

        @diagonalize_measurements(supported_base_obs=supported_base_obs)
        @qp.set_shots(shots)
        @qp.qnode(dev)
        def circuit_diagonalized():
            qp.RX(1.23, 1)
            qp.RY(2.46, 0)
            return qp.expval(X(0)), qp.var(X(1) + Y(2))

        expected_res = circuit()
        res = circuit_diagonalized()

        if len(dev.shots.shot_vector) > 1:
            for r_diagonalized, r in zip(res, expected_res):
                assert np.allclose(r_diagonalized, r, rtol=0.1)
        else:
            assert np.allclose(expected_res, res, rtol=0.1)
