Related progress section: [23-17 - Managed local parse server started](../../progress/2026-12-18.md)

# Agent Message 23-18 HKT - unread

The MinerU background server refused to start on the first attempt because its repo-local home directory was writable by the group. MinerU treats that directory as private credential storage and fails closed. Restricting its permissions to owner-only fixed the startup; the server is now healthy and parsing locally.

```mermaid
flowchart LR
    A[server start] --> B{PermissionError}
    B -->|MINERU_HOME mode 775| C[chmod 700 .mineru/home]
    C --> D[server start]
    D --> E[managed local server healthy]
```

No document was uploaded and no remote service was contacted for parsing.

## Details

The failing command:

```bash
MINERU_HOME="$PWD/.mineru/home" .mineru/bin/mineru server start
```

Error from `.mineru/home/logs/doclib.stderr.log`:

```
File ".../mineru/config.py", line 390, in load_doclib_server_config
  _write_config_file(config_file, updated)
File ".../mineru/utils/private_file.py", line 34, in protect_private_file
  raise PermissionError("Credential configuration directory must not be writable by other users.")
```

Cause: `.mineru/home` was created with mode `drwxrwxr-x` (775), which has the group-write bit (0o020) that `protect_private_file` rejects.

Fix:

```bash
chmod 700 .mineru/home
```

After the fix, `mineru server start` reported `Server started (PID 659015)`, `mineru config set "parse_server.local.mode" "managed"` succeeded, and `mineru server restart` brought up the managed parse server (`healthy: true`, `url: http://127.0.0.1:16580`, `supported_tiers: [flash, basic, standard]`).
