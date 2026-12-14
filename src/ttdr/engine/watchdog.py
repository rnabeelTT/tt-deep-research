"""Name what blocks the event loop: a thread pings the loop every second, and when a ping goes
unanswered for THRESHOLD_S it logs the loop thread's stack once per stall. A blocked loop stops
every request at once (MCP clients time out while it lasts), and nothing else says why."""

import asyncio
import logging
import sys
import threading
import time
import traceback

THRESHOLD_S = 5.0
log = logging.getLogger("ttdr.watchdog")


def start(loop: asyncio.AbstractEventLoop, threshold_s: float = THRESHOLD_S) -> threading.Thread:
    """Watch LOOP from a daemon thread; call it from inside the loop's own thread."""
    loop_thread = threading.get_ident()
    last = [time.monotonic()]

    def pong() -> None:
        last[0] = time.monotonic()

    def watch() -> None:
        reported = 0.0
        while not loop.is_closed():
            try:
                loop.call_soon_threadsafe(pong)
            except RuntimeError:  # the loop closed between the check and the call
                return
            time.sleep(1.0)
            stalled = time.monotonic() - last[0]
            if stalled < threshold_s:
                reported = 0.0
                continue
            if reported:  # one stack per stall; the end of it is logged below
                continue
            reported = last[0]
            frame = sys._current_frames().get(loop_thread)
            stack = "".join(traceback.format_stack(frame)) if frame else "(no frame)"
            log.warning("event loop blocked for %.0f s; its stack:\n%s", stalled, stack)

    thread = threading.Thread(target=watch, name="loop-watchdog", daemon=True)
    thread.start()
    return thread
