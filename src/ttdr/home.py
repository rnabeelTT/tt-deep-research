"""Where ttdr works: the checkout it is run from, else $TTDR_HOME (default ~/.tt-deep-research),
which an installed ttdr fills with the app files its package ships."""

import os
import shutil
from pathlib import Path

INVOKED_FROM = Path.cwd()
APP = Path(__file__).parent / "_app"  # only in a built wheel
STAMP = ".ttdr-staged"
"""Marks a staged home; lists the recipes staged there, so a refresh can drop the ones a newer ttdr no longer ships."""
RETIRED = (  # recipes earlier releases staged before the stamp listed them (2026-12)
    "cohost-gpt-oss-120b", "cohost-inkling-2-mini", "cohost-ornith-122b", "cohost-qwen38-27b",
    "cohost-qwen38-27b-dflash", "cohost-qwen38-27b-vision", "llm-gpt-oss-20b",
)


def _is_project(d: Path) -> bool:
    return (d / "compose.yaml").is_file() and (d / "recipe.toml").is_file()


def root() -> Path:
    if home := os.environ.get("TTDR_HOME"):
        return Path(home).expanduser()
    return INVOKED_FROM if _is_project(INVOKED_FROM) else Path.home() / ".tt-deep-research"


def enter(refresh: bool) -> None:
    """Work in root(), staging the app files there first if it has none yet, or, with refresh,
    if they were staged before. A checkout is never overwritten."""
    home = root()
    if APP.is_dir() and (not _is_project(home) or (refresh and (home / STAMP).exists())):
        shipped = sorted(str(f.relative_to(APP)) for f in (APP / "recipes").glob("*.toml"))
        stamp = home / STAMP
        staged = stamp.read_text().split() if stamp.exists() else []
        for old in staged or [f"recipes/{n}.toml" for n in RETIRED]:
            if old not in shipped:
                (home / old).unlink(missing_ok=True)
        shutil.copytree(APP, home, dirs_exist_ok=True)
        stamp.write_text("".join(f"{f}\n" for f in shipped))
    os.chdir(home)
    os.environ["PWD"] = str(home)  # compose.yaml mounts ${PWD}


def here(path: Path | None) -> Path | None:
    """A path the user typed, relative to where they ran ttdr."""
    return INVOKED_FROM / path if path else None
