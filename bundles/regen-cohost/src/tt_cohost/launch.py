"""Entry point `tt-model serve` runs (`python -m tt_cohost.launch`)."""

from regen_cohost.supervisor import main

if __name__ == "__main__":
    raise SystemExit(main())
