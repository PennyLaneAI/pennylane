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
This module contains the qp.var measurement.
"""

from collections.abc import Sequence

from pennylane2 import math
from pennylane2.core.measurements import SampleMeasurement, StateMeasurement
from pennylane2.core.operator import Operator
from pennylane2.core.queuing import QueuingManager
from pennylane2.ops import MeasurementValue
from pennylane2.typing import TensorLike
from pennylane2.wires import Wires

from .probs import probs
from .sample import SampleMP


class VarianceMP(SampleMeasurement, StateMeasurement):
    """Measurement process that computes the variance of the supplied observable.

    Please refer to :func:`pennylane2.var` for detailed documentation.

    Args:
        obs (Union[.Operator, .MeasurementValue]): The observable that is to be measured
            as part of the measurement process. Not all measurement processes require observables
            (for example ``Probability``); this argument is optional.
        wires (.Wires): The wires the measurement process applies to.
            This can only be specified if an observable was not provided.
        eigvals (array): A flat array representing the eigenvalues of the measurement.
            This can only be specified if an observable was not provided.
    """

    _shortname = "var"

    @property
    def numeric_type(self):
        return float

    def shape(self, shots: int | None = None, num_device_wires: int = 0) -> tuple:
        return ()

    @property
    def _has_constant_obs(self) -> bool:
        """Whether the observable acts on no wires. It is then a multiple of the identity, so its
        variance is 0."""
        return self.obs is not None and not self.wires

    def process_samples(
        self,
        samples: Sequence[complex],
        wire_order: Wires,
        shot_range: tuple[int, ...] | None = None,
        bin_size: int | None = None,
    ):
        if self._has_constant_obs:
            # every sample has the same value, so only the shape of the samples matters
            if shot_range is not None:
                samples = samples[..., slice(*shot_range), :]
            samples = math.zeros(math.shape(samples)[:-1])
            samples = samples if bin_size is None else samples.reshape((bin_size, -1))
        else:
            # estimate the variance
            op = self.mv if self.mv is not None else self.obs
            with QueuingManager.stop_recording():
                samples = SampleMP(
                    obs=op,
                    eigvals=self._eigvals,
                    wires=self.wires if self._eigvals is not None else None,
                ).process_samples(
                    samples=samples, wire_order=wire_order, shot_range=shot_range, bin_size=bin_size
                )

        # With broadcasting, we want to take the variance over axis 1, which is the -1st/-2nd with/
        # without bin_size. Without broadcasting, axis 0 is the -1st/-2nd with/without bin_size
        axis = -1 if bin_size is None else -2
        # TODO: do we need to squeeze here? Maybe remove with new return types
        return math.squeeze(math.var(samples, axis=axis))

    def process_state(self, state: TensorLike, wire_order: Wires):
        # This also covers statistics for mid-circuit measurements manipulated using
        # arithmetic operators
        # we use ``wires`` instead of ``op`` because the observable was
        # already applied to the state
        if self._has_constant_obs:
            return math.zeros(math.shape(state)[:-1])
        with QueuingManager.stop_recording():
            prob = probs(wires=self.wires).process_state(state=state, wire_order=wire_order)
        # In case of broadcasting, `prob` has two axes and these are a matrix-vector products
        return self._calculate_variance(prob)

    def process_density_matrix(self, density_matrix: TensorLike, wire_order: Wires):
        # This also covers statistics for mid-circuit measurements manipulated using
        # arithmetic operators
        # we use ``wires`` instead of ``op`` because the observable was
        # already applied to the state
        if self._has_constant_obs:
            return math.zeros(math.shape(density_matrix)[:-2])
        with QueuingManager.stop_recording():
            prob = probs(wires=self.wires).process_density_matrix(
                density_matrix=density_matrix, wire_order=wire_order
            )
        # In case of broadcasting, `prob` has two axes and these are a matrix-vector products
        return self._calculate_variance(prob)

    def process_counts(self, counts: dict, wire_order: Wires):
        if self._has_constant_obs:
            return 0.0
        with QueuingManager.stop_recording():
            probabilities = probs(wires=self.wires).process_counts(
                counts=counts, wire_order=wire_order
            )
        return self._calculate_variance(probabilities)

    def _calculate_variance(self, probabilities):
        """
        Calculate the variance of a set of probabilities.

        Args:
            probabilities (array): the probabilities of collapsing to eigen states
        """
        eigvals = math.asarray(self.eigvals(), dtype="float64")
        return math.dot(probabilities, (eigvals**2)) - math.dot(probabilities, eigvals) ** 2


def var(op: Operator | MeasurementValue) -> VarianceMP:
    r"""Variance of the supplied observable.

    Args:
        op (Union[Operator, MeasurementValue]): a quantum observable object.
            To get variances for mid-circuit measurements, ``op`` should be a
            ``MeasurementValue``.

    Returns:
        VarianceMP: Measurement process instance

    **Example:**

    .. code-block:: python

        dev = qp.device("lightning.qubit", wires=2)

        @qp.qjit
        @qp.qnode(dev)
        def circuit(x):
            qp.RX(x, wires=0)
            qp.Hadamard(wires=1)
            qp.CNOT(wires=[0, 1])
            return qp.var(qp.Y(0))

    Executing this QNode:

    >>> print(circuit(0.5))
    0.770...
    """
    if isinstance(op, MeasurementValue):
        return VarianceMP(obs=op)

    if isinstance(op, Sequence):
        raise ValueError(
            "qp.var does not support measuring sequences of measurements or observables"
        )

    return VarianceMP(obs=op)
