Linked progress entry: [progress/2026-12-18.md](../../progress/2026-12-18.md#21-53---uv-sync-build-resolution-fixed)

# Agent Message 21-53 HKT - unread

Root cause of the `uv sync` build failure: `pyproject.toml` listed `torch >= 2.4` in `[build-system].requires`. `uv` therefore resolved `torch` inside the isolated build environment, where it could not satisfy `nvidia-cudnn-cu12`, even though `flit_core` only needs Python to build the pure-Python package. I removed `torch >= 2.4` from `[build-system].requires` (it stays in `[project].dependencies` with the cu128 index constraint). Please rerun:

```bash
cd /mnt/shared-storage-gpfs2/lijiahang1/jobs/trajcast
export UV_CACHE_DIR=/mnt/shared-storage-gpfs2/lijiahang1/.uv-cache
export UV_HTTP_TIMEOUT=300
/mnt/shared-storage-user/lijiahang/miniconda3/bin/uv sync
```

## Details

- Old `[build-system]`: `requires = ["torch >= 2.4", "flit_core >=3.8.0,<4"]`.
- New `[build-system]`: `requires = ["flit_core >=3.8.0,<4"]`.
- `uv lock --offline --dry-run` after the change shows only `Packages were unavailable because the network was disabled` (expected offline), with the build-resolution error gone.
