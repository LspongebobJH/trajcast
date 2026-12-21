# TrajCast paper, parsed

Machine-readable rendition of `paper/trajcast.pdf` (Force-Free Molecular Dynamics Through Autoregressive Equivariant Networks, IBM Research, arXiv:2503.23794), produced locally with MinerU. Read `trajcast.md` instead of the PDF.

| File | Contents |
|---|---|
| `trajcast.md` | Full paper as Markdown, 25 pages, main text plus supplementary information |
| `images/` | The 19 figures and charts, exported as PNG and linked from the Markdown |
| `blocks_pages_1-25.json` | MinerU's structured block data: per-page layout, block types, and coordinates |

## Details

<details>
<summary>How it was produced</summary>

Parsed entirely on this machine; the PDF was never uploaded. MinerU 4.4.6 runs from `./.mineru`, a `uv` virtual environment separate from the project's `.venv`. MinerU state (`config.yaml`, models, parse cache) lives in the repo-local `MINERU_HOME` `.mineru/home` so it persists on shared storage instead of the resettable home directory.

Reproduction from the repository root:

```bash
export MINERU_HOME="$PWD/.mineru/home"
.mineru/bin/mineru server start
.mineru/bin/mineru parse paper/trajcast.pdf --pages all --tier standard \
  --limit 2000000 --wait 600 --json -o paper/trajcast_parsed/trajcast.md
```

Figures were exported from the parsed document library one locator at a time, for example:

```bash
.mineru/bin/mineru read "doc:7809374/tier:standard/page:4/block:3" \
  -f image -o paper/trajcast_parsed/images/page4_block3.png
```

The structured block data is the `standard`-tier parse-batch cache file:

```bash
cp .mineru/home/doclib/parsed/78/78093740a26373e11c50b3d692ae5dea6f966c35b327dfb9b7b1f788a5b62cbc/standard/1-25_*.json \
  paper/trajcast_parsed/blocks_pages_1-25.json
```

One-time setup, if `./.mineru` is absent:

```bash
uv venv .mineru --python /mnt/shared-storage-user/lijiahang/miniconda3/envs/pet1/bin/python3.12
uv pip install --python .mineru "mineru>=4.0,<5"
mkdir -p .mineru/home && chmod 700 .mineru/home
export MINERU_HOME="$PWD/.mineru/home"
.mineru/bin/mineru-kit models download --tier standard -s modelscope
.mineru/bin/mineru server start
.mineru/bin/mineru config set "parse_server.local.mode" "managed"
.mineru/bin/mineru server restart
```

`.mineru/home` must not be group- or world-writable (MinerU rejects credential directories writable by other users), and `mineru config set` requires the local server to be running first.

</details>

<details>
<summary>Content notes</summary>

- Quality tier: `standard` (layout analysis plus the MinerU 2.5 Pro vision model), the highest tier available locally.
- Mathematics is preserved as LaTeX in `$...$` and `$$...$$`: 18 `$$` delimiters (9 display-equation blocks) with equation tags `\tag{1}`–`\tag{8}` retained.
- Tables: Table S1 is preserved as an HTML table with `rowspan`/`colspan` and intact numbers; Table S2 is a Markdown table.
- Each figure carries an HTML comment with its MinerU locator, for example `<!-- locator: doc:7809374/tier:standard/page:4/block:3 -->`. Pass a locator to `.mineru/bin/mineru read` to re-fetch that block or its image.
- Document identity: `short_id` `7809374`, SHA-256 `78093740a26373e11c50b3d692ae5dea6f966c35b327dfb9b7b1f788a5b62cbc`.

</details>
