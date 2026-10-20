---
name: vidyagym-package-environment-bundle
description: Package a qualified game adapter and task as a clean VidyaGym Environment Bundle. Use only after qualification passes and before local installation or publication.
---

# Package an Environment Bundle

Include:

- resolved Game and Task Recipes;
- adapter and game-side bridge source written for the integration;
- action/observation contracts;
- reward and evaluator definitions;
- qualification tests and immutable report references;
- checkpoint creation recipes and expected fingerprints;
- exact game, loader, adapter, protocol, and skill provenance;
- `EVIDENCE.md`, README, install/remove instructions, and licenses.

Exclude:

- retail executables, ROMs, assets, caches, worlds, saves, or savestates;
- decompiled source or leaked symbols/source;
- secrets, local credentials, and personal absolute paths;
- generated qualification claims not backed by runner output.

Run the content/decompiler/secret scan and clean-room installation test. The receiving user supplies their
own game; installation verifies supported hashes and creates local derived files and checkpoints.

Publishing is always a separate human-approved operation. Local packing and installation do not imply
permission to upload the bundle, trajectories, pixels, or model weights.
