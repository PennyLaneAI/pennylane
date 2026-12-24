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

"""Decomposition rule for QDrift."""

from collections import Counter

from pennylane2 import capture, math
from pennylane2.core.apply import apply
from pennylane2.decomposition import add_decomps, register_resources, resource_rep
from pennylane2.ops import Evolution
from pennylane2.templates.subroutines.time_evolution.qdrift import (
    QDrift,
    _extract_hamiltonian_coeffs_and_ops,
)


def _qdrift_resources(ops, n):
    # Assume uniform sampling and keep every possible term in the graph, even when n is small.
    count = max(1, round(n / len(ops)))
    resources = Counter()
    for op in ops:
        resources[resource_rep(Evolution, base=op)] += count
    return resources


@register_resources(_qdrift_resources, exact=False, name="sample_evolutions")
def qdrift_standard(*params, base, n, seed, **_):
    """Sample Hamiltonian terms and apply their evolutions in the sampled order."""
    time = params[-1]
    coeffs, terms = _extract_hamiltonian_coeffs_and_ops(base)
    coeffs = math.unwrap(coeffs)
    magnitudes = math.abs(coeffs)
    norm = math.sum(magnitudes)
    probabilities = magnitudes / norm
    indices = math.random.default_rng(seed).choice(len(terms), size=n, p=probabilities)

    for index in indices:
        term = apply(terms[index]) if capture.enabled() else terms[index]
        Evolution(term, -(coeffs[index] / magnitudes[index]) * norm * time / n)


add_decomps(QDrift, qdrift_standard)
