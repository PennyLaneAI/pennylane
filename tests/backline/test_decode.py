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


"""Tests for :mod:`pennylane2.backline.decode`."""

import numpy as np
import pytest

import pennylane2 as qp
from pennylane2.backline.decode import (
    ROLE_CONTROLLER,
    _byte_count,
    _pack,
    _resolve_nodes,
    _resolve_out_bytes,
    _session_key,
    _unpack,
    _validate_packed,
    decode,
)
from pennylane2.backline.runtime.runtime_call import get_runtime_call_prim
from pennylane2.testing import find_eqns

TRANSPORT_CALLS = [
    "__catalyst__transport__get_session",
    "__catalyst__transport__stage_payload",
    "__catalyst__transport__post",
    "__catalyst__transport__collect",
]

CHECKS = ("__catalyst__transport__check", "__catalyst__transport__check_session")


@pytest.fixture(name="x64")
def x64_fixture():
    """Run a test with 64-bit values available, as Catalyst configures JAX."""
    jax = pytest.importorskip("jax")
    with jax.experimental.enable_x64():
        yield jax


@pytest.mark.jax
class TestDecodeBitpack:
    """Checks for decode's packed rounds, which a function's ``bitpack=True`` selects."""

    @staticmethod
    def _nodes():
        controller = qp.Controller()
        coprocessor = qp.Coprocessor(
            coprocessor_fn=qp.CoprocessorFunction("decoder", bitpack=True),
            endpoint=qp.Endpoint("127.0.0.1", 7760),
        )
        return controller, coprocessor

    def test_bitpack_decode_returns_64_bits(self, x64):
        """It should unpack the collected 8-byte reply into a 64-bit vector."""
        controller, coprocessor = self._nodes()
        jaxpr = x64.make_jaxpr(
            lambda a, b: decode((a, b), controller=controller, coprocessor=coprocessor)
        )(np.uint8(1), np.uint8(0))

        avals = [v.aval for v in jaxpr.jaxpr.outvars]
        assert [tuple(a.shape) for a in avals] == [(64,)]
        assert [a.dtype for a in avals] == [np.dtype(bool)]

        assert calls_of(jaxpr)[-1].params["out_bytes"] == (8,)

    def test_bitpack_decode_rejects_non_vector_input(self):
        """It should require a 1D syndrome bit vector in packed mode."""
        controller, coprocessor = self._nodes()

        with pytest.raises(ValueError, match="1D bit vector"):
            decode(
                np.uint64(1),
                controller=controller,
                coprocessor=coprocessor,
            )

    def test_bitpack_decode_rejects_vectors_longer_than_u64(self):
        """It should cap packed syndromes at 64 bits."""
        controller, coprocessor = self._nodes()

        with pytest.raises(ValueError, match="at most 64 bits"):
            decode(
                np.ones(65, dtype=np.uint8),
                controller=controller,
                coprocessor=coprocessor,
            )

    @pytest.mark.parametrize(
        ("name", "kwargs"), [("in_bytes", {"in_bytes": 4}), ("out_bytes", {"out_bytes": 4})]
    )
    def test_bitpack_decode_requires_u64_sized_buffers(self, name, kwargs):
        """It should refuse packed transport sizes other than one u64, naming the function whose
        ``bitpack=True`` asks for them."""
        controller, coprocessor = self._nodes()

        with pytest.raises(
            ValueError,
            match=rf"coprocessor function 'decoder' has bitpack=True, so {name} must be 8, got 4",
        ):
            decode(
                np.array([1], dtype=np.uint8),
                controller=controller,
                coprocessor=coprocessor,
                **kwargs,
            )

    def test_a_function_without_bitpack_gets_raw_bytes(self, x64):
        """A function with the default ``bitpack=False``, such as Catalyst's Steane decoders, gets
        the syndrome's bytes and returns its reply's bytes."""
        dev = a_device(coprocessors=[a_coprocessor()])
        jaxpr = a_round(x64, dev, syndrome=np.zeros(3, dtype=np.uint8))

        assert scalars_of(jaxpr, calls_of(jaxpr)[1])[2] == 3
        (correction,) = (var.aval for var in jaxpr.jaxpr.outvars)
        assert (tuple(correction.shape), correction.dtype) == ((8,), np.dtype(np.uint8))


def a_coprocessor(name=None):
    """A coprocessor"""
    return qp.Coprocessor(
        coprocessor_fn="decoder", name=name, endpoint=qp.Endpoint("127.0.0.1", 7760)
    )


def a_device(coprocessors=()):
    """A backline device for decode rounds."""
    controller = qp.Controller(device=qp.device("null.qubit", wires=2))
    return qp.Backline(controller=controller, coprocessors=coprocessors, transport="rdma")


def a_round(jax, dev, syndrome=None, **kwargs):
    """Trace a round on ``dev`` and return its jaxpr."""
    syndrome = np.zeros(4, dtype=np.uint8) if syndrome is None else syndrome
    with qp.capture.tracing_device(dev):
        return jax.make_jaxpr(lambda s: decode(s, **kwargs))(syndrome)


def runtime_calls_of(jaxpr):
    """Every runtime call, checks included, in order."""
    return find_eqns(jaxpr, get_runtime_call_prim())


def calls_of(jaxpr):
    """The transport calls."""
    return [eqn for eqn in runtime_calls_of(jaxpr) if eqn.params["symbol"] not in CHECKS]


def sources_of(jaxpr, var):
    """Every variable it is computed from."""
    producers = {out: eqn for eqn in jaxpr.eqns for out in eqn.outvars}
    seen, pending = set(), [var]
    while pending:
        current = pending.pop()
        if current in seen or not hasattr(current, "aval") or hasattr(current, "val"):
            continue
        seen.add(current)
        if current in producers and str(producers[current].primitive) != "runtime_call":
            pending.extend(producers[current].invars)
    return seen


def scalars_of(jaxpr, call):
    """The compile-time scalars a call was given."""
    literals = {
        eqn.outvars[0]: eqn.invars[0].val
        for eqn in jaxpr.eqns
        if str(eqn.primitive) == "reshape" and hasattr(eqn.invars[0], "val")
    }
    return [literals.get(var) for var in call.invars]


def session_key_of(jaxpr):
    """The session key."""
    get_session = calls_of(jaxpr)[0]
    # local_constants is the ordered list of compile-time C strings for the call.
    return get_session.params["local_constants"][0].removesuffix(b"\x00").decode()


class TestSessionKey:
    """The session key."""

    def test_a_placement_with_no_coprocessor_uses_the_controller_key(self):
        """The only session is the controller's own."""
        assert _session_key(None) == "controller"

    def test_a_named_coprocessor_names_the_session(self):
        """One session per coprocessor, by that coprocessor's name."""
        assert _session_key(a_coprocessor(name="decoder-0")) == "decoder-0"

    @pytest.mark.parametrize("name", [None, ""])
    def test_an_unnamed_coprocessor_falls_back(self, name):
        """Without a name there is one conventional key."""
        coprocessor = a_coprocessor(name=name)
        assert _session_key(coprocessor) == "coprocessor.0"
        assert _session_key(coprocessor, [coprocessor]) == "coprocessor.0"

    def test_an_unnamed_coprocessor_among_several_is_refused(self):
        """Unnamed coprocessors among several cannot be routed."""
        coprocessors = [a_coprocessor(), a_coprocessor()]
        with pytest.raises(ValueError, match="no name, and the placement has 2"):
            _session_key(coprocessors[1], coprocessors)

    def test_a_name_is_enough_to_route_several(self):
        """A name is enough to route several coprocessors."""
        coprocessors = [a_coprocessor(name="decoder-0"), a_coprocessor(name="decoder-1")]
        assert _session_key(coprocessors[1], coprocessors) == "decoder-1"

    def test_a_controller_only_placement_is_unaffected(self):
        """A controller-only placement has no key to get wrong."""
        assert _session_key(None, [a_coprocessor(), a_coprocessor()]) == "controller"


@pytest.mark.jax
class TestByteCount:
    """The byte count."""

    @pytest.mark.parametrize(
        "array, expected",
        [
            (np.zeros(4, dtype=np.uint8), 4),
            (np.zeros((2, 3), dtype=np.float64), 48),
            (np.zeros((), dtype=np.uint32), 4),
            ([1.0, 2.0, 3.0], 24),
        ],
    )
    def test_the_count_comes_from_shape_and_dtype(self, array, expected):
        """The count comes from shape and dtype."""
        assert _byte_count(array) == expected

    def test_a_traced_syndrome_is_measured_by_its_aval(self, x64):
        """The count is known at trace time."""
        counted = []
        x64.make_jaxpr(lambda s: counted.append(_byte_count(s)) or s)(
            np.zeros((2, 8), dtype=np.uint16)
        )
        assert counted == [32]


class TestOutBytes:
    """The correction size."""

    def test_an_explicit_size_wins(self):
        """The call site's override wins."""
        controller = qp.Controller()
        assert _resolve_out_bytes(None, controller, 16) == 16

    def test_the_placement_size_is_the_default(self):
        """The reply size the placement commits is the default."""
        dev = qp.Backline(controller=qp.Controller(out_bytes=121), transport="memcpy")
        assert _resolve_out_bytes(dev.placement, dev.placement.controller, None) == 121

    def test_without_a_placement_the_controller_size_is_the_default(self):
        """With no placement, the controller's own size is used."""
        assert _resolve_out_bytes(None, qp.Controller(out_bytes=16), None) == 16

    @pytest.mark.parametrize("controller", [qp.Controller(), object()])
    def test_the_transport_default_is_eight_bytes(self, controller):
        """An unconfigured reply uses the transport's default message size."""
        assert _resolve_out_bytes(None, controller, None) == 8


@pytest.mark.jax
class TestNodeResolution:
    """Which nodes a round runs between."""

    def test_explicit_nodes_need_no_placement(self):
        """Both nodes given are self-contained, so no device has to be traced."""
        controller, coprocessor = qp.Controller(), a_coprocessor()
        assert _resolve_nodes(controller, coprocessor) == (controller, coprocessor)

    def test_the_nodes_come_from_the_traced_device(self):
        """The placement supplies both nodes."""
        dev = a_device(coprocessors=[a_coprocessor(name="decoder-0")])
        with qp.capture.tracing_device(dev):
            controller, coprocessor = _resolve_nodes(None, None)

        assert controller is dev.placement.controller
        assert coprocessor is dev.placement.coprocessors[0]

    def test_an_explicit_coprocessor_selects_the_node(self):
        """An explicit coprocessor picks the transport session."""
        coprocs = [a_coprocessor(name="decoder-0"), a_coprocessor(name="decoder-1")]
        with qp.capture.tracing_device(a_device(coprocessors=coprocs)):
            _, coprocessor = _resolve_nodes(None, coprocs[1])

        assert coprocessor is coprocs[1]

    def test_multiple_coprocessors_need_an_explicit_node(self):
        """A decoder ID does not select among transport sessions."""
        coprocs = [a_coprocessor(name="decoder-0"), a_coprocessor(name="decoder-1")]
        with qp.capture.tracing_device(a_device(coprocessors=coprocs)):
            with pytest.raises(ValueError, match="with multiple coprocessors"):
                _resolve_nodes(None, None)

    def test_a_placement_without_coprocessors_is_refused(self):
        """A decoding round requires a coprocessor."""
        dev = a_device()
        with qp.capture.tracing_device(dev):
            with pytest.raises(ValueError, match="with multiple coprocessors"):
                _resolve_nodes(None, None)

    @pytest.mark.parametrize("device", [None, qp.device("null.qubit", wires=1)])
    def test_a_trace_with_no_placement_is_refused(self, device):
        """A trace without a placement cannot resolve nodes."""
        with qp.capture.tracing_device(device):
            with pytest.raises(ValueError, match="this trace has none"):
                _resolve_nodes(None, None)


@pytest.mark.jax
class TestRecordedRound:
    """The four transport calls a round is recorded as."""

    def test_a_round_is_four_calls_in_order(self, x64):
        """The calls are in order."""
        jaxpr = a_round(x64, a_device(coprocessors=[a_coprocessor(name="decoder-0")]))
        assert [call.params["symbol"] for call in calls_of(jaxpr)] == TRANSPORT_CALLS

    def test_every_call_is_checked(self, x64):
        """Each call is followed by a check of what it returned."""
        jaxpr = a_round(x64, a_device(coprocessors=[a_coprocessor(name="decoder-0")]))
        calls = runtime_calls_of(jaxpr)
        assert len(calls) == 2 * len(TRANSPORT_CALLS)
        for call, check in zip(calls[::2], calls[1::2]):
            name = call.params["symbol"].removeprefix("__catalyst__transport__")
            expected = CHECKS[1] if name == "get_session" else CHECKS[0]
            assert check.params["symbol"] == expected
            assert sources_of(jaxpr, check.invars[0]) & set(call.outvars), f"{name} is unchecked"
            assert check.params["local_constants"] == (name.encode() + b"\0",)

    def test_every_call_is_local(self, x64):
        """The round is driven from the controller's own process."""
        jaxpr = a_round(x64, a_device(coprocessors=[a_coprocessor()]))
        assert all(call.params["dispatch"] is None for call in calls_of(jaxpr))

    def test_the_session_is_claimed_as_the_controller(self, x64):
        """The controller is the data initiator."""
        jaxpr = a_round(x64, a_device(coprocessors=[a_coprocessor(name="decoder-0")]))
        (role,) = scalars_of(jaxpr, calls_of(jaxpr)[0])

        assert role == ROLE_CONTROLLER
        assert session_key_of(jaxpr) == "decoder-0"

    @pytest.mark.parametrize(
        "coprocessors, key",
        [
            ([a_coprocessor(name="decoder-1")], "decoder-1"),
            ([a_coprocessor()], "coprocessor.0"),
        ],
    )
    def test_the_session_key_follows_the_placement(self, x64, coprocessors, key):
        """The key follows the placement."""
        jaxpr = a_round(x64, a_device(coprocessors=coprocessors))
        assert session_key_of(jaxpr) == key

    def test_a_second_decoder_needs_a_name(self, x64):
        """A second decoder needs a name to choose it."""
        dev = a_device(coprocessors=[a_coprocessor(), a_coprocessor()])
        with pytest.raises(ValueError, match="no name, and the placement has 2"):
            a_round(x64, dev, coprocessor=dev.coprocessors[1], decoder_id=1)

    def test_the_staged_payload_carries_its_length_and_decoder(self, x64):
        """The length and decoder are stamped alongside the payload."""
        coprocs = [a_coprocessor(name="decoder-0"), a_coprocessor(name="decoder-1")]
        dev = a_device(coprocessors=coprocs)
        jaxpr = a_round(
            x64,
            dev,
            syndrome=np.zeros(6, dtype=np.uint8),
            coprocessor=coprocs[1],
            decoder_id=1,
        )
        _session, _src, nbytes, decoder_id = scalars_of(jaxpr, calls_of(jaxpr)[1])

        assert nbytes == 6
        assert decoder_id == 1

    def test_in_bytes_sends_only_part_of_the_syndrome(self, x64):
        """The committed bytes are sent."""
        jaxpr = a_round(x64, a_device(coprocessors=[a_coprocessor()]), in_bytes=2)
        assert scalars_of(jaxpr, calls_of(jaxpr)[1])[2] == 2

    def test_the_posted_work_item_idx_is_the_one_asked_for(self, x64):
        """The caller's choice, defaulting to the first."""
        dev = a_device(coprocessors=[a_coprocessor()])

        default = a_round(x64, dev)
        assert scalars_of(default, calls_of(default)[2])[1] == 0

        asked = a_round(x64, dev, work_item_idx=3)
        assert scalars_of(asked, calls_of(asked)[2])[1] == 3

    def test_the_correction_is_the_committed_size(self, x64):
        """The correction is the committed size."""
        jaxpr = a_round(x64, a_device(coprocessors=[a_coprocessor()]))
        collect = calls_of(jaxpr)[3]

        assert collect.params["out_bytes"] == (8,)
        (correction,) = jaxpr.jaxpr.outvars
        assert correction.aval.shape == (8,)
        assert str(correction.aval.dtype) == "uint8"

    def test_the_correction_is_the_controllers_size(self, x64):
        """A controller's non-default reply size sets the bytes collected and the result's shape."""
        dev = qp.Backline(
            controller=qp.Controller(device=qp.device("null.qubit", wires=2), out_bytes=121),
            coprocessors=[a_coprocessor()],
            transport="memcpy",
        )
        jaxpr = a_round(x64, dev)

        assert calls_of(jaxpr)[3].params["out_bytes"] == (121,)
        (correction,) = jaxpr.jaxpr.outvars
        assert correction.aval.shape == (121,)

    def test_an_unconfigured_correction_uses_the_transport_default(self, x64):
        """The Python return shape agrees with the transport dialect's 8-byte default."""
        dev = qp.Backline(
            controller=qp.Controller(device=qp.device("null.qubit", wires=2)),
            coprocessors=[a_coprocessor()],
            transport="rdma",
        )
        jaxpr = a_round(x64, dev)

        assert calls_of(jaxpr)[3].params["out_bytes"] == (8,)

    def test_an_explicit_size_overrides_the_committed_one(self, x64):
        """The call site's override wins."""
        jaxpr = a_round(x64, a_device(coprocessors=[a_coprocessor()]), out_bytes=32)
        assert calls_of(jaxpr)[3].params["out_bytes"] == (32,)

    def test_the_library_is_recorded_on_every_call(self, x64):
        """The library is recorded once per call."""
        dev = a_device(coprocessors=[a_coprocessor()])
        jaxpr = a_round(x64, dev, library="/opt/librt_transport.so")

        libraries = {call.params["library"] for call in calls_of(jaxpr)}
        assert libraries == {"/opt/librt_transport.so"}

    def test_a_round_outside_a_program_is_refused(self):
        """A recorded call has nowhere to go without a trace."""
        pytest.importorskip("jax")
        with pytest.raises(RuntimeError, match="outside a compiled program"):
            decode(
                np.zeros(4, dtype=np.uint8),
                controller=qp.Controller(),
                coprocessor=a_coprocessor(),
            )


class TestPackedHelpersNumpy:
    """The packed-mode helpers on plain numpy inputs, without a JAX trace open.

    The traced path is covered above via :class:`TestDecodeBitpack`; these tests exercise the numpy
    fallback that runs when :func:`decode` is called on a concrete syndrome (which happens outside a
    compiled program, so it goes on to raise a :exc:`RuntimeError` -- we assert on the ``_pack``
    output that has already been produced by then).
    """

    def test_validate_accepts_a_numpy_syndrome(self):
        """A numpy syndrome takes the numpy branch and comes back as a ``uint8`` array."""
        out = _validate_packed(np.array([1, 0, 1], dtype=np.uint8), None, None, "decoder")
        assert isinstance(out, np.ndarray)
        assert out.dtype == np.uint8
        assert list(out) == [1, 0, 1]

    def test_validate_accepts_a_python_list(self):
        """A Python list is treated as numpy, since ``math.get_interface`` reports so."""
        out = _validate_packed([1, 0, 1, 1], None, None, "decoder")
        assert isinstance(out, np.ndarray)
        assert out.dtype == np.uint8

    def test_validate_still_rejects_non_1d_numpy_inputs(self):
        """Shape validation runs after the numpy conversion, and still catches a 2D input."""
        with pytest.raises(ValueError, match="1D bit vector"):
            _validate_packed(np.zeros((2, 3), dtype=np.uint8), None, None, "decoder")

    def test_pack_numpy_packs_bits_little_endian(self):
        """The numpy branch of ``_pack`` packs bits little-endian into an 8-byte u64 payload."""
        packed = _pack(np.array([1, 0, 1], dtype=np.uint8))
        assert isinstance(packed, np.ndarray)
        assert packed.shape == (8,)
        assert packed.dtype == np.uint8
        # bits [1, 0, 1] little-endian pack to 0b101 in the low byte
        assert packed[0] == 0b101
        # the remaining bytes of the u64 payload window are zero
        assert list(packed[1:]) == [0] * 7

    @pytest.mark.parametrize("num_bits", [0, 1, 8, 9, 64])
    def test_pack_numpy_always_returns_8_bytes(self, num_bits):
        """``_pack`` always returns exactly 8 ``uint8`` bytes regardless of syndrome length."""
        syndrome = np.ones(num_bits, dtype=np.uint8)
        packed = _pack(syndrome)
        assert packed.shape == (8,)
        assert packed.dtype == np.uint8
        if num_bits == 64:
            assert list(packed) == [0xFF] * 8

    def test_unpack_numpy_returns_a_64_entry_bool_vector(self):
        """The numpy branch of ``_unpack`` returns a 64-entry boolean vector."""
        payload = np.zeros(8, dtype=np.uint8)
        payload[0] = 0b101
        bits = _unpack(payload)
        assert bits.shape == (64,)
        assert bits.dtype == np.dtype(bool)
        assert bool(bits[0]) is True
        assert bool(bits[1]) is False
        assert bool(bits[2]) is True
        assert not bits[3:].any()

    def test_pack_then_unpack_round_trips(self):
        """``_unpack(_pack(x))`` returns the input padded up to 64 entries."""
        original = np.array([1, 0, 1, 1, 0, 0, 1], dtype=np.uint8)
        recovered = _unpack(_pack(original))
        assert list(recovered[: original.size].astype(np.uint8)) == list(original)
        assert not recovered[original.size :].any()
