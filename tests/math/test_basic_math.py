# Copyright 2018-2020 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for the basic functions in qp.math"""

import numpy as onp
import pytest

from pennylane2 import math as fn
from pennylane2 import numpy as np

pytestmark = pytest.mark.all_interfaces

torch = pytest.importorskip("torch")
jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")


@pytest.mark.parametrize(
    "n, exp",
    [(1, 0), (2, 1), (4, 2), (1024, 10), (3, 2), (17, 5), (1023, 10), (jnp.int32(8192), 13)],
)
class TestCeilLog2:
    """Tests for ``qp.math.ceil_log2``."""

    def test_ceil_log2_basic(self, n, exp):
        """Test ``ceil_log2``, which computes the ceiling of log2, cast to a builtin integer."""
        out = fn.ceil_log2(n)
        assert isinstance(out, int)
        assert out == exp
        assert fn.ceil_log2(2**out) == out
        assert out == int(n - 1).bit_length()

    def test_ceil_log2_jit(self, n, exp):
        """Test ``ceil_log2`` with JIT, which computes the ceiling of log2,
        cast to integer dtype."""
        out = jax.jit(fn.ceil_log2)(jnp.array(n))
        assert isinstance(out, jnp.ndarray)
        assert out.dtype == jnp.int64
        assert out == exp
        assert fn.ceil_log2(2**out) == out
        assert out == int(n - 1).bit_length()


@pytest.mark.parametrize(
    "n, exp",
    [(1, 0), (2, 1), (4, 2), (1024, 10), (3, 1), (17, 4), (1023, 9), (jnp.int32(8192), 13)],
)
class TestFloorLog2:
    """Tests for ``qp.math.floor_log2``."""

    def test_floor_log2_basic(self, n, exp):
        """Test ``floor_log2``, which computes the flooring of log2, cast to a builtin integer."""
        out = fn.floor_log2(n)
        assert isinstance(out, int)
        assert out == exp
        assert fn.floor_log2(2**out) == out
        assert out == int(n).bit_length() - 1

    def test_floor_log2_jit(self, n, exp):
        """Test ``floor_log2`` with JIT, which computes the flooring of log2,
        cast to integer dtype."""
        out = jax.jit(fn.floor_log2)(jnp.array(n))
        assert isinstance(out, jnp.ndarray)
        assert out.dtype == jnp.int64
        assert out == exp
        assert fn.floor_log2(2**out) == out
        assert out == int(n).bit_length() - 1


@pytest.mark.parametrize(
    "n, expected", [(0.5, -1), (0.25, -2), (0.3, -2), (onp.nextafter(0.5, 0), -2)]
)
def test_floor_log2_positive_fraction(n, expected):
    """Test negative exponents, including rounding just below a power of two."""
    out = fn.floor_log2(n)
    assert isinstance(out, int)
    assert out == expected


@pytest.mark.parametrize("n, expected", [(2**31 - 1, 30), (2**31, 31), (2**32 - 1, 31)])
def test_floor_log2_unsigned_jit(n, expected):
    """Test unsigned inputs without promoting the right shift to a signed dtype."""
    with jax.experimental.disable_x64():
        out = jax.jit(fn.floor_log2)(jnp.uint32(n))
        assert out.dtype == jnp.int32
        assert int(out) == expected


@pytest.mark.parametrize("n, expected", [(2**62 - 1, 61), (2**62, 62), (2**63 - 1, 62)])
def test_floor_log2_large_eager_jax_integer(n, expected):
    """Test that correction powers need not fit in the eager input's dtype."""
    with jax.experimental.enable_x64():
        out = fn.floor_log2(jnp.int64(n))
        assert isinstance(out, int)
        assert out == expected


@pytest.mark.parametrize("n", [2**53 - 1, 2**53, 2**53 + 1, 2**60 + 3, 2**62 + 1, 2**64 - 1])
def test_log2_of_large_integers(n):
    """Test that ``ceil_log2`` and ``floor_log2`` are exact for integers with more
    significant bits than a float can hold."""
    assert fn.ceil_log2(n) == (n - 1).bit_length()
    assert fn.floor_log2(n) == n.bit_length() - 1


@pytest.mark.parametrize("n", [2**53 - 1, 2**53, 2**53 + 1, 2**60 + 3, 2**62 + 1, 2**63 - 1])
def test_log2_of_large_integers_jit(n):
    """Test that ``ceil_log2`` and ``floor_log2`` are exact with JIT for integers with more
    significant bits than a float can hold."""
    x = jnp.array(n, dtype=jnp.int64)
    assert jax.jit(fn.ceil_log2)(x) == (n - 1).bit_length()
    assert jax.jit(fn.floor_log2)(x) == n.bit_length() - 1


class TestFrobeniusInnerProduct:
    """Test the frobenius_inner_product method."""

    @pytest.mark.parametrize(
        "A,B,normalize,expected",
        [
            (onp.eye(2), onp.eye(2), False, 2.0),
            (onp.eye(2), onp.zeros((2, 2)), False, 0.0),
            (
                onp.array([[1.0, 2.3], [-1.3, 2.4]]),
                onp.array([[0.7, -7.3], [-1.0, -2.9]]),
                False,
                -21.75,
            ),
            (onp.eye(2), onp.eye(2), True, 1.0),
            (
                onp.array([[1.0, 2.3], [-1.3, 2.4]]),
                onp.array([[0.7, -7.3], [-1.0, -2.9]]),
                True,
                -0.7381450594,
            ),
            (
                np.array([[1.0, 2.3], [-1.3, 2.4]]),
                np.array([[0.7, -7.3], [-1.0, -2.9]]),
                False,
                -21.75,
            ),
            (
                np.array([[1.0, 2.3], [-1.3, 2.4]]),
                np.array([[0.7, -7.3], [-1.0, -2.9]]),
                True,
                -0.7381450594,
            ),
            (
                jnp.array([[1.0, 2.3], [-1.3, 2.4]]),
                jnp.array([[0.7, -7.3], [-1.0, -2.9]]),
                False,
                -21.75,
            ),
            (
                jnp.array([[1.0, 2.3], [-1.3, 2.4]]),
                jnp.array([[0.7, -7.3], [-1.0, -2.9]]),
                True,
                -0.7381450594,
            ),
            (
                torch.tensor([[1.0, 2.3], [-1.3, 2.4]], dtype=torch.complex128),
                torch.tensor([[0.7, -7.3], [-1.0, -2.9]], dtype=torch.complex128),
                False,
                -21.75,
            ),
            (
                torch.tensor([[1.0, 2.3], [-1.3, 2.4]], dtype=torch.complex128),
                torch.tensor([[0.7, -7.3], [-1.0, -2.9]], dtype=torch.complex128),
                True,
                -0.7381450594,
            ),
        ],
    )
    def test_frobenius_inner_product(self, A, B, normalize, expected):
        """Test that the calculated inner product is as expected."""
        assert expected == pytest.approx(fn.frobenius_inner_product(A, B, normalize=normalize))

    def test_frobenius_inner_product_gradient(self):
        """Test that the calculated gradient is correct."""
        A = onp.array([[1.0, 2.3], [-1.3, 2.4]])
        B = torch.autograd.Variable(torch.randn(2, 2).type(torch.float), requires_grad=True)
        result = fn.frobenius_inner_product(A, B)
        result.backward()
        grad = B.grad

        assert np.allclose(grad, A)
