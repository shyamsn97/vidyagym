---
name: vidyagym-package-environment-bundle
description: Finish a VidyaGym environment package so another person or agent can install it from INSTALLATION.md. Use after qualification passes, as the last step of a build.
---

# Package the environment

The package directory is the deliverable. Finish it in this order:

1. Fill `vidyagym.yaml`: `display_name`, task descriptions, `requires` (host tools with minimum
   versions), `game_dir` candidates for each OS you know, `notes` for real limitations, and
   `troubleshooting` entries for problems you actually hit (symptom to fix).
2. Record a trace and run offline tests:
   `vidyagym record <id>/<task> --out evidence/traces/random.jsonl` then `pytest`.
3. Qualify every task: `vidyagym qualify <id>/<task> --output evidence/qualification/<task>.json`.
4. Generate docs: `vidyagym docs .` (writes README.md, INSTALLATION.md, AGENTS.md, EVIDENCE.md).
5. Check: `vidyagym package check .` must print `OK`. It rejects game files, secrets, personal
   absolute paths, stale docs, and missing or failing qualification.

Do not edit the generated docs; change the manifest or code and rerun `vidyagym docs`. Build
outputs, run directories, and downloaded dependencies stay out (they are gitignored and ignored by
the check). Publishing anywhere is a separate decision for the user.
