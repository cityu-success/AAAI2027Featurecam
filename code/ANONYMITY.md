# Anonymity checklist for AAAI submission

Before uploading this folder (or a zip of it) as supplementary code:

1. **No author identity** in `README.md`, `LICENSE`, comments, commit history, or logs.
   Commit metadata is the easiest thing to miss — verify with
   `git log --format='%an <%ae>'` and confirm every line reads `Anonymous`. A single
   real-name or institutional-email commit deanonymizes the whole submission, and
   rewriting it later requires a force push.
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
