"""Runs the sandbox server and stops code that runs too long.

The server runs Python on its one thread, so code that doesn't finish leaves it answering
nothing, and every other run waits behind it. A server that hasn't answered for LIMIT_S seconds
is killed and started again; the call it was running fails, which the harness tells the model.
"""

import http.client
import os
import subprocess
import sys
import time

LIMIT_S = float(os.environ.get("PYRUN_LIMIT_S", "120"))
PORT = 9910
EVERY_S = 5


def answers() -> bool:
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=EVERY_S)
    try:
        conn.request("GET", "/")
        conn.getresponse()
        return True
    except OSError:
        return False
    finally:
        conn.close()


def main() -> None:
    while True:
        server = subprocess.Popen(sys.argv[1:])
        answered = time.monotonic()
        while server.poll() is None:
            time.sleep(EVERY_S)
            if answers():
                answered = time.monotonic()
            elif time.monotonic() - answered > LIMIT_S:
                print(f"pyrun: no answer for {LIMIT_S:.0f} s, restarting", flush=True)
                server.kill()
                break
        server.wait()


if __name__ == "__main__":
    main()
