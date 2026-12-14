# LLM A/B helpers

Scripts behind the 2026-12-02 LOG.md entry "Which LLM drives Deep Agents". They are not part of ttdr.
The suites (`data/suites/ab-llm*.jsonl`) and runs are internal benchmark data and are not in git.

- `run_arm_cb.sh RECIPE LABEL [index]`: run one arm. Hold `flock ~/.cache/ttdr-chips.lock` for the whole arm. It runs
  `ttdr up`, the 40-item `ab-llm` suite with deepagents (concurrency 8, timeout 2400 s), one retry, the closed-book set
  (`closedbook.sh`: 30 GPQA + 30 HLE, thinking on), then `ttdr down`. Set `REPO` for the checkout and `S` for the log
  directory (default: this directory).
- `judge_prep.py QUEUE BLIND_DIR`: run it after `ttdr eval judge-export`. It drops DRB rows, which RACE grades,
  and copies the chunks and rubric to a directory without the keymap. Each judge subagent sees only that directory.
- `judge-rubric.md`: the short-answer rubric the judges used.
- `cohost-audit/`: the busy-vs-idle replay check for the trace overwrite (`session.sh` boots a bundle, `stress2.py`
  replays captured agent requests while the embedder and reranker are idle or busy, `cmp2.py` compares greedy
  outputs). The captured requests hold benchmark questions and are not committed: capture them again from a run.
