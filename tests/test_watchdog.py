import asyncio
import logging
import time

from ttdr.engine import watchdog


def test_watchdog_logs_the_blocking_stack(caplog):
    async def main():
        watchdog.start(asyncio.get_running_loop(), threshold_s=0.5)
        await asyncio.sleep(1.2)  # the watchdog's first ping is answered
        time.sleep(2.5)  # noqa: ASYNC251 -- blocks the loop on purpose

    with caplog.at_level(logging.WARNING, logger="ttdr.watchdog"):
        asyncio.run(main())
    blocked = [r for r in caplog.records if "event loop blocked" in r.getMessage()]
    assert len(blocked) == 1
    assert (
        "test_watchdog_logs_the_blocking_stack" in blocked[0].getMessage()
        or "main" in blocked[0].getMessage()
    )
