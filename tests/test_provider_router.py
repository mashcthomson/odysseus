"""Tests for ProviderRouter — standalone registry, not wired into the live
chat path yet (see router.py docstring)."""
import pytest

from src.providers.contracts import ProviderMessage, StreamEventType
from src.providers.echo_adapter import EchoAdapter
from src.providers.router import ProviderRouter, UnknownProviderError


async def test_route_delegates_to_the_registered_adapter():
    router = ProviderRouter()
    router.register("echo", EchoAdapter())

    events = [
        event
        async for event in router.route(
            "echo", [ProviderMessage(role="user", content="hi there")]
        )
    ]
    tokens = "".join(e.text for e in events if e.type == StreamEventType.TOKEN)
    assert tokens == "hi there"
    assert events[-1].type == StreamEventType.DONE


def test_route_raises_immediately_for_an_unknown_provider_name():
    router = ProviderRouter()
    # Must raise on the route() call itself, not only once iteration starts —
    # callers should be able to catch this before ever awaiting anything.
    with pytest.raises(UnknownProviderError):
        router.route("nope", [ProviderMessage(role="user", content="hi")])


async def test_health_check_all_reports_every_registered_adapter():
    router = ProviderRouter()
    router.register("echo", EchoAdapter())
    router.register("echo2", EchoAdapter())

    results = await router.health_check_all()
    assert set(results) == {"echo", "echo2"}
    assert all(r.ok for r in results.values())


def test_unregister_removes_a_provider():
    router = ProviderRouter()
    router.register("echo", EchoAdapter())
    router.unregister("echo")
    assert router.names() == []
    with pytest.raises(UnknownProviderError):
        router.get("echo")


async def test_close_all_closes_every_registered_adapter():
    closed = []

    class _TrackingAdapter(EchoAdapter):
        async def close(self):
            closed.append(True)

    router = ProviderRouter()
    router.register("a", _TrackingAdapter())
    router.register("b", _TrackingAdapter())
    await router.close_all()
    assert closed == [True, True]
