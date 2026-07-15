"""M2-B1 smoke test: proves the ProviderAdapter contract is sufficient to
drive a real adapter end-to-end, using EchoAdapter as the trivial case."""
from src.providers.contracts import ProviderMessage, StreamEventType
from src.providers.echo_adapter import EchoAdapter


async def test_echo_adapter_round_trips_through_the_contract():
    adapter = EchoAdapter()

    health = await adapter.health_check()
    assert health.ok

    messages = [
        ProviderMessage(role="system", content="be terse"),
        ProviderMessage(role="user", content="hello world"),
    ]
    events = [event async for event in adapter.send(messages)]

    tokens = "".join(e.text for e in events if e.type == StreamEventType.TOKEN)
    assert tokens == "hello world"
    assert events[-1].type == StreamEventType.DONE

    await adapter.close()


async def test_echo_adapter_with_no_user_message_yields_only_done():
    adapter = EchoAdapter()
    events = [
        event
        async for event in adapter.send([ProviderMessage(role="system", content="x")])
    ]
    assert events == [events[-1]]
    assert events[-1].type == StreamEventType.DONE
