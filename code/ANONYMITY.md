# Anonymity checklist for AAAI submission

Before uploading this folder (or a zip of it) as supplementary code:

1. **No author identity** in `README.md`, `LICENSE`, comments, commit history, or logs.
2. **No personal paths** such as home directories, institutional usernames, email addresses, or internal cluster hostnames.
3. **Do not include** `data/diagnostics/*` outputs, `*.log`, `*.pid`, or local `models/`.
4. Paths must go through `FEATURECAM_MODEL_ROOT` / `FEATURECAM_JUDGE` / `featurecam_paths.py`.
5. After acceptance, replace “Anonymous Authors” in `LICENSE` / citation section as needed.

Quick scan (run from `code/`):

```bash
rg -n -i 'home/|users/|@[A-Za-z0-9.-]+\.(edu|com)|conda/envs' \
  --glob '!data/safety_weights/**' --glob '!ANONYMITY.md' .
```

The command should print nothing related to personal accounts.
