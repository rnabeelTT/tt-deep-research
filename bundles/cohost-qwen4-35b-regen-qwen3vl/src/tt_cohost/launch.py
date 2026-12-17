"""Entrypoint invoked by `tt-model serve` (`python -m tt_cohost.launch`) for bare-metal Qwen4 cohost."""

from qwen4_cohost.supervisor import main

if __name__ == "__main__":
    raise SystemExit(main())
