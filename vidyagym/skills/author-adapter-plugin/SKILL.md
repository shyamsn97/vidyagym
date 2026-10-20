---
name: vidyagym-author-adapter-plugin
description: Author a separately installable game adapter plugin for VidyaGym. Use when turning a proven game-side bridge or backend into the Python package consumed by vidyagym.make().
---

# Author an adapter plugin

Generate a separate distribution such as `vidyagym-minecraft`; do not add game-specific dependencies or
logic to VidyaGym core.

Register:

```toml
[project.entry-points."vidyagym.adapters"]
minecraft = "vidyagym_minecraft.plugin:MinecraftPlugin"
```

Implement `AdapterPlugin` and return fresh `AdapterBuild` components for each environment:

- `BackendDriver`;
- `Clock`;
- `Actuator`;
- named `Sensor`s with visibility classes;
- `EventSource`;
- `ResetStrategy`;
- task evaluator and Task Recipe.

The descriptor declares protocol version, supported tasks/profiles, capabilities, and plugin version.
Importing the package or listing metadata must not launch a game, inspect unrelated processes, mutate an
installation, or resolve network resources.

Keep transport, game build detection, bridge installation/build, and qualification factories inside the
adapter distribution. Keep task semantics outside the generic bridge. Ensure unsupported game builds fail
closed with an actionable report.

Before handoff, build a wheel, install it into a fresh environment, confirm it appears in
`vidyagym adapters list`, and run it through the shared Gymnasium façade.
