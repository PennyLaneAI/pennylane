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
"""
Tests for the MERA template.
"""

import numpy as np
import pytest

import pennylane2 as qp
from pennylane2.templates.tensornetworks.mera import MERA, compute_indices


def circuit0_block(wires):
    qp.PauliX(wires=wires[1])
    qp.PauliZ(wires=wires[0])


def circuit1_block(weights1, weights2, weights3, wires):
    qp.RX(weights1, wires=wires[0])
    qp.RX(weights2, wires=wires[1])
    qp.RY(weights3, wires=wires[1])


def circuit2_block(weights, wires):
    qp.RY(weights[0], wires=wires[0])
    qp.RY(weights[1], wires=wires[1])


def circuit2_MERA(weights, wires):
    qp.RY(weights[0][0], wires=wires[1])
    qp.RY(weights[0][1], wires=wires[0])
    qp.RY(weights[1][0], wires=wires[2])
    qp.RY(weights[1][1], wires=wires[3])
    qp.RY(weights[2][0], wires=wires[3])
    qp.RY(weights[2][1], wires=wires[1])
    qp.RY(weights[3][0], wires=wires[0])
    qp.RY(weights[3][1], wires=wires[2])
    qp.RY(weights[4][0], wires=wires[0])
    qp.RY(weights[4][1], wires=wires[1])


def circuit3_block(weights, wires):
    SELWeights = np.array(
        [[[weights[0], weights[1], weights[2]], [weights[0], weights[1], weights[2]]]]
    )
    qp.StronglyEntanglingLayers(SELWeights, wires)


def circuit3_MERA(weights, wires):
    SELWeights1 = np.array(
        [
            [
                [weights[0][0], weights[0][1], weights[0][2]],
                [weights[0][0], weights[0][1], weights[0][2]],
            ]
        ]
    )
    SELWeights2 = np.array(
        [
            [
                [weights[1][0], weights[1][1], weights[1][2]],
                [weights[1][0], weights[1][1], weights[1][2]],
            ]
        ]
    )
    SELWeights3 = np.array(
        [
            [
                [weights[2][0], weights[2][1], weights[2][2]],
                [weights[2][0], weights[2][1], weights[2][2]],
            ]
        ]
    )
    SELWeights4 = np.array(
        [
            [
                [weights[3][0], weights[3][1], weights[3][2]],
                [weights[3][0], weights[3][1], weights[3][2]],
            ]
        ]
    )
    SELWeights5 = np.array(
        [
            [
                [weights[4][0], weights[4][1], weights[4][2]],
                [weights[4][0], weights[4][1], weights[4][2]],
            ]
        ]
    )
    qp.StronglyEntanglingLayers(SELWeights1, wires=wires[1::-1])
    qp.StronglyEntanglingLayers(SELWeights2, wires=wires[2::])
    qp.StronglyEntanglingLayers(SELWeights3, wires=[wires[3], wires[1]])
    qp.StronglyEntanglingLayers(SELWeights4, wires=[wires[0], wires[2]])
    qp.StronglyEntanglingLayers(SELWeights5, wires=[wires[0], wires[1]])


def test_flatten_unflatten():
    """Tests the flatten and unflatten methods."""
    # pylint: disable=protected-access

    def block(weights, wires):
        qp.CNOT(wires=[wires[0], wires[1]])
        qp.RY(weights[0], wires=wires[0])
        qp.RY(weights[1], wires=wires[1])

    n_wires = 4
    n_block_wires = 2
    n_params_block = 2
    n_blocks = qp.MERA.get_n_blocks(range(n_wires), n_block_wires)

    template_weights = [[0.1, -0.3]] * n_blocks

    wires = qp.wires.Wires((0, 1, 2, 3))

    op = qp.MERA(wires, n_block_wires, block, n_params_block, template_weights)

    data, metadata = op._flatten()
    assert len(data) == 1
    assert qp.math.allclose(data[0], template_weights)

    assert metadata[0] == wires
    assert dict(metadata[1]) == op.hyperparameters

    # make sure metadata hashable
    assert hash(metadata)

    new_op = qp.MERA._unflatten(*op._flatten())
    qp.assert_equal(new_op, op)
    assert new_op._name == "MERA"  # make sure acutally initialized
    assert new_op is not op


class TestIndicesMERA:
    """Test function that computes MERA indices"""

    @pytest.mark.parametrize(
        ("n_wires", "n_block_wires"),
        [
            (5, 3),
            (9, 5),
            (11, 7),
        ],
    )
    def test_exception_n_block_wires_uneven(self, n_wires, n_block_wires):
        """Verifies that an exception is raised if n_block_wires is not even."""

        with pytest.raises(
            ValueError, match=f"n_block_wires must be an even integer; got {n_block_wires}"
        ):
            compute_indices(range(n_wires), n_block_wires)

    @pytest.mark.parametrize(
        ("n_wires", "n_block_wires"),
        [
            (3, 4),
            (6, 8),
            (10, 14),
        ],
    )
    def test_exception_n_block_wires_large(self, n_wires, n_block_wires):
        """Verifies that an exception is raised when n_block_wires is too large."""

        with pytest.raises(
            ValueError,
            match="n_block_wires must be smaller than or equal to the number of wires; "
            f"got n_block_wires = {n_block_wires} and number of wires = {n_wires}",
        ):
            compute_indices(range(n_wires), n_block_wires)

    def test_exception_n_block_wires_small(self):
        """Verifies that an exception is raised when n_block_wires is less than 2."""

        n_wires = 2
        n_block_wires = 0
        with pytest.raises(
            ValueError,
            match=f"number of wires in each block must be larger than or equal to 2; "
            f"got n_block_wires = {n_block_wires}",
        ):
            compute_indices(range(n_wires), n_block_wires)

    @pytest.mark.parametrize(
        ("wires", "n_block_wires"),
        [(range(5), 2), (range(12), 4), (range(16), 6)],
    )
    def test_warning_many_wires(self, wires, n_block_wires):
        """Verifies that a warning is raised if n_wires doesn't correspond to n_block_wires."""
        n_wires = len(wires)
        with pytest.warns(
            Warning,
            match=f"The number of wires should be n_block_wires times 2\\^n; got n_wires/n_block_wires = {n_wires/n_block_wires}",
        ):
            compute_indices(range(n_wires), n_block_wires)

    @pytest.mark.parametrize(
        ("wires", "n_block_wires", "expected_indices"),
        [
            ((1, 2, 3, 4), 2, ((2, 1), (3, 4), (4, 2), (1, 3), (1, 2))),
            (
                range(12),
                6,
                (
                    (3, 4, 5, 0, 1, 2),
                    (6, 7, 8, 9, 10, 11),
                    (9, 10, 11, 3, 4, 5),
                    (0, 1, 2, 6, 7, 8),
                    (0, 1, 2, 3, 4, 5),
                ),
            ),
            ((15, 17, 18, 19), 2, ((17, 15), (18, 19), (19, 17), (15, 18), (15, 17))),
        ],
    )
    def test_indices_output(self, wires, n_block_wires, expected_indices):
        """Verifies the indices for consecutive and nonconsecutive integer wire labels."""
        indices = compute_indices(wires, n_block_wires)

        assert indices == expected_indices


class TestTemplateInputs:
    """Test template inputs and pre-processing (ensure the correct exceptions are thrown for the inputs)"""

    @pytest.mark.parametrize(
        ("block", "n_params_block", "wires", "n_block_wires", "msg_match"),
        [
            (None, None, [1, 2, 3, 4], 7, "n_block_wires must be an even integer; got 7"),
            (
                None,
                None,
                [1, 2, 3, 4],
                6,
                "n_block_wires must be smaller than or equal to the number of wires; "
                "got n_block_wires = 6 and number of wires = 4",
            ),
            (
                None,
                None,
                [1, 2, 3, 4],
                0,
                "number of wires in each block must be larger than or equal to 2; "
                "got n_block_wires = 0",
            ),
        ],
    )
    def test_exception_wrong_input(self, block, n_params_block, wires, n_block_wires, msg_match):
        """Verifies that an exception is raised if the number of wires or n_block_wires is incorrect."""
        with pytest.raises(ValueError, match=msg_match):
            MERA(wires, n_block_wires, block, n_params_block)

    def test_warning_many_wires(self):
        """Verifies that a warning is raised if n_wires doesn't correspond to n_block_wires."""

        n_block_wires = 4
        wires = [1, 2, 3, 4, 5]
        n_wires = len(wires)
        n_params_block = 1
        with pytest.warns(
            Warning,
            match=f"The number of wires should be n_block_wires times 2\\^n; "
            f"got n_wires/n_block_wires = {n_wires/n_block_wires}",
        ):
            MERA(wires, n_block_wires, block=None, n_params_block=n_params_block)

    @pytest.mark.parametrize(
        ("block", "n_params_block", "wires", "n_block_wires", "block_weights", "msg_match"),
        [
            (
                None,
                2,
                [1, 2, 3, 4],
                2,
                [[1, 2, 3], [1, 2, 3], [1, 2, 3], [1, 2, 3], [1, 2, 3]],
                "Weights tensor must have last dimension of length 2; got 3",
            ),
            (
                None,
                2,
                [1, 2, 3, 4],
                2,
                [[1, 2], [2, 3], [4, 5], [6, 7]],
                "Weights tensor must have first dimension of length 5; got 4",
            ),
        ],
    )
    def test_exception_wrong_weight_shape(  # pylint: disable=too-many-arguments
        self, block, n_params_block, wires, n_block_wires, block_weights, msg_match
    ):
        """Verifies that an exception is raised if the weights shape is incorrect."""
        with pytest.raises(ValueError, match=msg_match):
            MERA(wires, n_block_wires, block, n_params_block, block_weights)

    @pytest.mark.parametrize(
        ("block", "n_params_block", "wires", "n_block_wires", "template_weights"),
        [
            (circuit0_block, 0, [1, 2, 3, 4], 2, None),
            (
                circuit1_block,
                3,
                [1, 2, 3, 4],
                2,
                [
                    [0.1, 0.1, 0.2],
                    [0.2, 0.2, 0.3],
                    [0.2, 0.3, 0.1],
                    [0.1, 0.1, 0.2],
                    [0.2, 0.2, 0.3],
                ],
            ),
            (
                circuit2_block,
                2,
                [0, 1, 2, 3],
                2,
                [[0.1, 0.2], [-0.2, 0.3], [0.3, 0.4], [-0.2, 0.3], [0.1, 0.2]],
            ),
            (
                circuit3_block,
                3,
                [1, 2, 3, 4],
                2,
                [
                    [0.1, 0.2, 0.3],
                    [0.2, 0.3, -0.4],
                    [0.5, 0.2, 0.3],
                    [0.2, 0.3, -0.4],
                    [0.1, 0.2, 0.3],
                ],
            ),
        ],
    )
    def test_block_params(self, block, n_params_block, wires, n_block_wires, template_weights):
        """Verify that the template works with arbitrary block parameters"""
        dev = qp.device("default.qubit", wires=wires)

        @qp.qnode(dev)
        def circuit():
            qp.MERA(wires, n_block_wires, block, n_params_block, template_weights)
            return qp.expval(qp.PauliZ(wires=wires[-1]))

        circuit()


class TestAttributes:
    """Tests additional methods and attributes"""

    @pytest.mark.parametrize(
        ("wires", "n_block_wires"),
        [(range(7), 4), (range(13), 6)],
    )
    def test_get_n_blocks_warning(self, wires, n_block_wires):
        """Test that get_n_blocks() warns the user when there are too many wires."""
        with pytest.warns(
            Warning,
            match=f"The number of wires should be n_block_wires times 2\\^n; "
            f"got n_wires/n_block_wires = {len(wires)/n_block_wires}",
        ):
            qp.TTN.get_n_blocks(wires, n_block_wires)

    @pytest.mark.filterwarnings("ignore")
    @pytest.mark.parametrize(
        ("wires", "n_block_wires", "expected_n_blocks"),
        [
            (range(4), 2, 5),
            (range(5), 2, 5),
            (range(6), 2, 5),
            (range(10), 4, 5),
            (range(25), 6, 13),
        ],
    )
    def test_get_n_blocks(self, wires, n_block_wires, expected_n_blocks):
        """Test that the number of blocks attribute returns the correct number of blocks."""
        assert qp.MERA.get_n_blocks(wires, n_block_wires) == expected_n_blocks

    @pytest.mark.filterwarnings("ignore")
    @pytest.mark.parametrize(
        ("wires", "n_block_wires"),
        [(range(4), 5), (range(9), 20)],
    )
    def test_get_n_blocks_error(self, wires, n_block_wires):
        """Test that the number of blocks attribute raises an error when n_block_wires is too large."""

        with pytest.raises(
            ValueError,
            match=f"n_block_wires must be smaller than or equal to the number of wires; "
            f"got n_block_wires = {n_block_wires} and number of wires = {len(wires)}",
        ):
            qp.MERA.get_n_blocks(wires, n_block_wires)


class TestDifferentiability:  # pylint: disable=too-few-public-methods
    """Test that the template is differentiable."""

    @pytest.mark.parametrize(
        ("block", "n_params_block", "wires", "n_block_wires", "template_weights"),
        [
            (
                circuit2_block,
                2,
                [0, 1, 2, 3],
                2,
                [[0.1, 0.2], [-0.2, 0.3], [0.3, 0.4], [0.1, 0.2], [-0.2, 0.3]],
            )
        ],
    )
    @pytest.mark.jax
    def test_template_differentiable(
        self, block, n_params_block, wires, n_block_wires, template_weights
    ):
        """Test that the template is differentiable for different inputs."""
        dev = qp.device("default.qubit", wires=wires)

        @qp.qnode(dev)
        def circuit(template_weights):
            qp.MERA(wires, n_block_wires, block, n_params_block, template_weights)
            return qp.expval(qp.PauliZ(wires=wires[-1]))

        import jax.numpy as jnp

        qp.grad(circuit)(jnp.asarray(template_weights))


class TestTemplateOutputs:
    @pytest.mark.parametrize(
        (
            "block",
            "n_params_block",
            "wires",
            "n_block_wires",
            "template_weights",
            "expected_circuit",
        ),
        [
            (
                circuit2_block,
                2,
                [0, 1, 2, 3],
                2,
                [[0.1, 0.2], [-0.2, 0.3], [0.3, 0.4], [0.1, 0.2], [-0.2, 0.3]],
                circuit2_MERA,
            ),
            (
                circuit3_block,
                3,
                [1, 2, 3, 4],
                2,
                [
                    [0.1, 0.2, 0.3],
                    [0.2, 0.3, -0.4],
                    [0.5, 0.2, 0.3],
                    [0.1, 0.2, 0.3],
                    [0.2, 0.3, -0.4],
                ],
                circuit3_MERA,
            ),
        ],
    )
    def test_output(  # pylint: disable=too-many-arguments
        self, block, n_params_block, wires, n_block_wires, template_weights, expected_circuit
    ):
        """Verifies that the output of the circuits is correct."""
        dev = qp.device("default.qubit", wires=wires)

        @qp.qnode(dev)
        def circuit_template():
            qp.MERA(wires, n_block_wires, block, n_params_block, template_weights)
            return qp.expval(qp.PauliZ(wires=wires[1]))

        template_result = circuit_template()

        @qp.qnode(dev)
        def circuit_manual():
            expected_circuit(template_weights, wires)
            return qp.expval(qp.PauliZ(wires=wires[1]))

        manual_result = circuit_manual()
        assert np.isclose(template_result, manual_result)

    @pytest.mark.jax
    @pytest.mark.parametrize(
        (
            "block",
            "n_params_block",
            "wires",
            "n_block_wires",
            "template_weights",
        ),
        [
            (
                circuit2_block,
                2,
                [0, 1, 2, 3],
                2,
                [[0.1, 0.2], [-0.2, 0.3], [0.3, 0.4], [0.1, 0.2], [-0.2, 0.3]],
            ),
            (
                circuit3_block,
                3,
                [1, 2, 3, 4],
                2,
                [
                    [0.1, 0.2, 0.3],
                    [0.2, 0.3, -0.4],
                    [0.5, 0.2, 0.3],
                    [0.1, 0.2, 0.3],
                    [0.2, 0.3, -0.4],
                ],
            ),
        ],
    )
    def test_jax_jit(self, block, n_params_block, wires, n_block_wires, template_weights):
        import jax

        dev = qp.device("default.qubit", wires=wires)

        @qp.qnode(dev)
        def circuit():
            qp.MERA(wires, n_block_wires, block, n_params_block, template_weights)
            return qp.expval(qp.PauliZ(wires=wires[1]))

        jit_circuit = jax.jit(circuit)

        assert qp.math.allclose(circuit(), jit_circuit())


def test_map_wires():
    """Test that the decomposition of a mapped MERA acts on the mapped wires."""

    def block(weights, wires, **_):
        qp.RY(weights[0], wires[0])
        qp.CNOT(wires)

    labels = ["a", "b", "c", "d"]
    weights = np.ones((5, 2))
    op = qp.MERA(labels, 2, block, 2, weights)
    original_ind_gates = op.hyperparameters["ind_gates"]
    original_gate_wires = [g.wires for g in op.decomposition()]

    wire_map = dict(zip(labels, range(4)))
    mapped = op.map_wires(wire_map)

    assert mapped.wires == qp.wires.Wires([0, 1, 2, 3])
    assert mapped.hyperparameters["ind_gates"] == tuple(
        tuple(wire_map[w] for w in blk) for blk in original_ind_gates
    )
    assert mapped.hyperparameters["block"] is block
    mapped_gates = mapped.decomposition()
    assert [g.wires for g in mapped_gates] == [
        qp.wires.Wires([wire_map[w] for w in wires]) for wires in original_gate_wires
    ]
    assert {w for g in mapped_gates for w in g.wires} <= set(mapped.wires)

    assert op.hyperparameters["ind_gates"] == original_ind_gates
    assert [g.wires for g in op.decomposition()] == original_gate_wires

    partial = op.map_wires({"a": 0})
    assert partial.hyperparameters["ind_gates"] == tuple(
        tuple(0 if w == "a" else w for w in blk) for blk in original_ind_gates
    )
    assert {w for g in partial.decomposition() for w in g.wires} == {0, "b", "c", "d"}
