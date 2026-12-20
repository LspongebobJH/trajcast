# Deprecated files

- `scripts/md17_uracil/requirements.txt`: superseded by `pyproject.toml`
  (`[project].dependencies` plus `[tool.uv]` index/find-links/constraints).
  Kept in place; the user may delete it.
- `tests/unit/model/data/pred.xyz`: generated artifact from running the existing forecast unit tests; safe to remove.
