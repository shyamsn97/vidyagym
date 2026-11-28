# Code organization: what is tangled and how to untangle it

Status: proposal. Nothing here is implemented yet.

## Summary

VidyaGym's core runtime is in reasonable shape: `VidyaEnv`, `BridgeAdapter`, `BridgeClient`, the
plugin registry, and the data models. The tangle is everywhere around it. A handful of real
concepts (the host machine, an environment package, a game install, a bridge connection, a list
of checks, a rollout) have no class. Each is handled by free functions that pass a `Manifest`,
a path, or a dict around, so every caller re-implements the same steps, and `cli.py` (1,329
lines) holds much of that logic itself.

The fix is six classes. No module moves and no behavior change: each class replaces logic
that already exists in several places.

| Class | Replaces logic now spread across |
|---|---|
| `Host` (`LocalHost`, `RemoteHost`) | `launch/process.py`, `package/install.py`, `host/service.py`, 8 branches in `cli.py` |
| `Package` | `package/manifest.py`, `loader.py`, `install.py`, `check.py`, `docs.py`, `scaffold.py`, `host/service.py`, `cli.py` |
| `Game` | `launch/process.py`, `package/install.py`, `host/service.py`, `cli.py` |
| `BridgeConnection`, `StepValidator` | `bridge/adapter.py`, `bridge/check.py`, `package/install.py`, `runtime/env.py`, `cli.py` |
| `Checklist` | `qualification/runner.py`, `qualification/validity.py`, `bridge/check.py`, `package/check.py`, `package/install.py`, `launch/runtime.py`, `cli.py` |
| `Rollout`, `Recorder` | `session.py`, `package/traces.py`, `qualification/validity.py`, `cli.py` |

---

## Constraint: stay Gymnasium-compatible

Every environment must remain a standard `gymnasium.Env`. The refactor touches the machinery
around the environment, not the environment API. These must keep holding:

- `VidyaEnv` subclasses `gymnasium.Env`: `reset(seed=, options=) -> (obs, info)`,
  `step(action) -> (obs, reward, terminated, truncated, info)`, `render()`, `close()`,
  `observation_space`, `action_space`, `metadata`, `render_mode`.
- Observations stay inside `observation_space`, and actions are checked against `action_space`.
- Deterministic environments pass `gymnasium.utils.env_checker.check_env` (qualification
  already runs it).
- Bridges, hosts, and packages stay invisible behind `reset` and `step`. Nothing in this plan
  adds methods a training loop has to call.

```mermaid
flowchart LR
    T["Training code<br/>(any Gymnasium user)"] -->|"reset / step / close"| E["VidyaEnv<br/>gymnasium.Env"]
    E --> A["GameAdapter<br/>(BridgeAdapter)"]
    E --> K["Task"]
    A --> C["BridgeConnection"]
    C --> H["host()"]
    H --> G["Game / GameHandle"]
    classDef api fill:#e8f0fe,stroke:#3367d6
    class T,E api
```

Everything this plan changes sits below `VidyaEnv`, on the right of this diagram.

`vidyagym.make()` stays the only entry point; environments are not registered with
`gymnasium.make`.

### Where it stands today

`gymnasium.utils.env_checker.check_env` passes on `vidyagym.make("dummy/counter")` in all four
`obs_mode`s (`both`, `pixels`, `state`, `text`) with Gymnasium 1.3. Two warnings remain:

- `metadata` has no `render_fps`. Fix: declare it in `VidyaEnv.metadata`.
- "No spec", because the env is not created through `gymnasium.make`. Expected and harmless.

Two things to tighten, independent of the refactor:

1. **`check_env` only runs for deterministic environments.** Qualification skips it otherwise
   (`gymnasium_api` in `qualification/runner.py`) and does a lighter hand-written check.
   The structural parts (method signatures, space membership, return types, seeding) don't
   need determinism and should always run.
2. **Internal code assumes an unwrapped env.** Qualification reads `env.task`, `env.adapter`,
   `env.capabilities`, and `env.noop_action` directly. That works because `vidyagym.make`
   returns a bare `VidyaEnv`, but breaks if a user wraps it (Gymnasium 1.x wrappers no longer
   forward unknown attributes). Going through `env.unwrapped`, as `session.py` already does,
   costs nothing.

### How the new classes respect it

- `Rollout` takes any `gymnasium.Env` (wrapped or not) and uses only the standard API. It
  reads VidyaGym extras (`info["success"]`, `info["terminal_reason"]`) from `info`, never from
  attributes.
- `StepValidator` lives inside `VidyaEnv`. It keeps today's behavior: a contract violation
  raises `ContractViolation`, and an adapter error becomes `truncated=True` with
  `info["truncation_reason"]`.
- `Checklist` checks that need VidyaGym internals (task, adapter, capabilities) go through
  `env.unwrapped`, so qualification works on an env built either way.

---

## 1. How it is wired today

### Who calls whom

Every arrow is a direct function call. `cli.py` reaches into nearly every module, and the
same jobs (find the game directory, launch the game, connect to the bridge) are done in several
places.

```mermaid
flowchart LR
    CLI["cli.py<br/>1,329 lines"]

    subgraph pkg["package/"]
        manifest["manifest.py<br/>Manifest"]
        loader["loader.py<br/>load_plugin()"]
        install["install.py<br/>install() / uninstall()<br/>doctor_package()<br/>verify_bridge()"]
        check["check.py<br/>check_package()"]
        docs["docs.py<br/>render_docs()"]
        scaffold["scaffold.py<br/>scaffold() / copy_package()"]
    end

    subgraph launch["launch/"]
        process["process.py<br/>start_game() / start_local()<br/>resolve_game_dir()<br/>HostClient / RemoteGame"]
        launchers["launchers.py"]
        guard["guard.py"]
        runtime["runtime.py<br/>check() / setup()"]
    end

    subgraph bridge["bridge/"]
        adapter["adapter.py<br/>BridgeAdapter"]
        bcheck["check.py<br/>check_bridge()"]
        client["client.py"]
    end

    service["host/service.py<br/>HostService"]

    CLI --> install & check & docs & scaffold & bcheck & process & runtime & service & manifest
    CLI -. "connect + launch<br/>(copy 3)" .-> client
    CLI -. "find game dir<br/>(copy 4)" .-> manifest
    install -. "connect + launch<br/>(copy 2)" .-> client
    install --> process
    adapter -. "connect + launch<br/>(copy 1)" .-> client
    adapter --> process
    process --> launchers & guard & runtime
    process -. "find game dir<br/>(copy 1)" .-> install
    install -. "find game dir<br/>(copy 2)" .-> manifest
    service -. "find game dir<br/>(copy 3)" .-> manifest
    service --> install & process & runtime
    check & docs --> loader
```

### The local-or-sandbox branch

Inside the builder sandbox, anything that touches the real machine goes over HTTP to
`vidyagym host serve`. That choice is made separately at each call site by checking
`$VIDYAGYM_HOST_URL`:

| Where | What it branches between |
|---|---|
| `launch/process.py` `start_game()` | `start_local()` or `HostClient().call("POST", "/launch")` |
| `package/install.py` `install()` | local install, or `_install_via_host()`, which repeats the pip and build steps |
| `cli.py` `_windows_runtime()`, `_host_report()` | skip or report the CrossOver runtime |
| `cli.py` `runtime_check`, `runtime_setup` | `launch.runtime.check/setup()` or `HostClient` calls |
| `cli.py` `_host_platform()`, `platform_command` | `host_info()` / `_local_detect()` or `HostClient` calls |
| `cli.py` `new_package` | detect the platform locally, or print a note |

On the other side, `host/service.py` turns HTTP paths back into the same local functions with a
long chain of `if method == ... and parts == [...]` in `_handler._route`.

```mermaid
flowchart TB
    subgraph sandbox["Builder sandbox (Docker)"]
        A1["cli.runtime_check"] --> B1{"_remote()?"}
        A2["cli.platform_command"] --> B2{"_remote()?"}
        A3["install()"] --> B3{"VIDYAGYM_HOST_URL?"}
        A4["start_game()"] --> B4{"VIDYAGYM_HOST_URL?"}
        B1 -- yes --> H["HostClient.call(method, path)"]
        B2 -- yes --> H
        B3 -- yes --> H
        B4 -- yes --> H
    end
    subgraph host["Host machine"]
        R["HostService _route()<br/>if/elif per URL"] --> L1["launch.runtime.check()"]
        R --> L2["host_info() / detect_game()"]
        R --> L3["install(via_host=False)"]
        R --> L4["start_local()"]
    end
    H -- HTTP --> R
    B1 -- no --> L1
    B2 -- no --> L2
    B3 -- no --> L3
    B4 -- no --> L4
```

Each operation is therefore written three times: the local function, the `HostClient` call at
the call site, and the route in `HostService`.

### Connecting to a bridge: three copies

"Attach to a running bridge or launch the game, wait for it, attach the log tail on failure,
send `hello`, check the protocol version":

| Copy | Differences |
|---|---|
| `BridgeAdapter._ensure_connected()` | supports `attach=auto/True/False` |
| `package/install.py` `verify_bridge()` | always launches; maps errors to install codes |
| `cli.py` `bridge_check()` | launches only if nothing is listening, prints progress, leaves the game running |

The per-step protocol rules are also written twice: `VidyaEnv._check_transition()` and
`StepValidator` (seq is the action sent, events ordered and inside the step) and again on raw JSON
in `bridge/check.py` `step_protocol()`; `package/verify.py` repeats them offline on traces. The `frame: [h, w]` reset option is built in both
`BridgeAdapter.reset()` and `check_bridge()`.

### Finding a package and its game: several copies

| Job | Copies |
|---|---|
| Find a package by id | `HostService.packages()` walks the workspace; `cli._local_detect()` globs `**/vidyagym.yaml` after checking the receipt; `cli._runtime_manifest()` tries a path, then `HostService` |
| Resolve the game directory | `process.resolve_game_dir()` (receipt, then candidates); `install()` (argument, then candidates); `HostService._game_path()` (candidates only); `cli._local_detect()` (receipt, then candidates) |
| Per-game file names | `start_local()` builds `{id}-{port}.pid`, `.guard`, and log paths; `stop_left_running()` re-derives the same names with globs |

### Running checks: six small frameworks

| Module | Runner | Result type |
|---|---|---|
| `qualification/runner.py` | `_run()` + `Skip` | `QualificationCheck` |
| `qualification/validity.py` | `_status()` + `_Fail` / `_Skip` | `QualificationCheck` |
| `bridge/check.py` | local `record()` closure | `QualificationCheck` |
| `package/check.py` | another local `record()` closure | `{"check", "ok", "detail"}` dicts |
| `package/install.py` `doctor_package()` | inline | dicts with a `code` |
| `launch/runtime.py` | inline | `Step` dataclass |

`cli.py` has five separate loops that print PASS/FAIL lines for these.

### Running an environment: five rollout loops

reset, step until done, collect rewards and reasons:

- `cli.run_environment`, `cli.save_frames`
- `session.Session._step` (also used by `cli.play`)
- `package/traces.record`
- `qualification/validity.rollout`

…plus several hand-written loops inside individual checks in `qualification/runner.py`. Two
recording formats overlap: session runs (`evidence/runs/*.json`, read by `qualify`) and traces
(`evidence/traces/*.jsonl`, read by offline task tests).

### Python generated from strings

`package/scaffold.py` writes `plugin.py`, `tasks.py`, and two test files from `str.format()`
templates, with `{{ }}` escaping inside Python code. `copy_package()` then rewrites module names
inside copied `.py` files with regular expressions. That rewrite is only needed because the
generated code names its own module (`from vidyagym_<id>.plugin import ...`).

---

## 2. Proposed classes

### The whole picture

Every class in the system after the refactor, grouped by layer. Green is new, yellow is an
existing class that changes, white is unchanged. Arrows read "uses".

```mermaid
flowchart TB
    subgraph users["Who uses it"]
        TR["Training code"]
        CLI["cli.py<br/>(humans and the sandbox agent)"]
    end

    subgraph envapi["Environment API: Gymnasium"]
        MK["vidyagym.make()"]
        REG["registry<br/>plugins() / get_plugin()"]
        PL["AdapterPlugin<br/>SimplePlugin"]
        VE["VidyaEnv<br/>gymnasium.Env"]
        GA["GameAdapter<br/>(interface)"]
        TK["Task<br/>(interface)"]
        SV["StepValidator"]
    end

    subgraph integ["Game integration"]
        BA["BridgeAdapter"]
        DA["DummyAdapter"]
        BC["BridgeConnection"]
        CL["BridgeClient<br/>+ wire codec"]
    end

    subgraph machine["The machine the game runs on"]
        HF["host()"]
        LH["LocalHost"]
        RH["RemoteHost"]
        HS["HostServer"]
        GM["Game"]
        LN["Launcher<br/>Native / CrossOver / Proton"]
        GD["Guard"]
        GH["GameHandle<br/>LocalGame / RemoteGame"]
    end

    subgraph pkgs["Environment packages"]
        PK["Package"]
        MF["Manifest"]
        RC["Receipt"]
    end

    subgraph tools["Tools"]
        CK["Checklist → Report"]
        QF["qualify()"]
        BK["check_bridge()"]
        RO["Rollout → Episode"]
        RE["Recorder"]
        SE["Session"]
    end

    TR --> MK
    CLI --> MK & PK & QF & BK & SE & HF
    MK --> REG --> PL
    PL --> GA & TK
    MK --> VE
    VE --> GA & TK & SV
    GA -. implemented by .-> BA & DA
    BA --> BC --> CL
    BC --> HF
    BK --> BC & SV
    HF --> LH & RH
    RH -- HTTP --> HS --> LH
    LH --> GM
    GM --> LN & GD
    GM --> GH
    PK --> MF & RC & GM
    PL --> MF
    QF --> CK & RO
    BK --> CK
    PK --> CK
    SE --> RO & RE
    RO --> VE

    classDef new fill:#d4edda,stroke:#2e7d32
    classDef changed fill:#fff3cd,stroke:#b8860b
    class SV,BC,HF,LH,RH,GM,PK,RC,CK,RO,RE new
    class VE,BA,HS,MF,SE,QF,BK,CLI changed
```

How each changed class changes:

| Class | Change |
|---|---|
| `VidyaEnv` | Step checks move into `StepValidator`. Public API unchanged. |
| `BridgeAdapter` | Connects through `BridgeConnection` instead of its own connect-and-launch code. |
| `HostService` → `HostServer` | Serves a `LocalHost` from a route table instead of an if/elif chain. |
| `Manifest` | Loses the methods that belong to `Package` and `Game` (`find_game_dir`, `game_dir_candidates`). |
| `Session` | Steps through `Rollout` and saves through `Recorder`. |
| `qualify()`, `check_bridge()` | Run their checks through `Checklist`. |
| `cli.py` | Each command calls one method and prints its `Report`. |

### Environment and game integration

What `vidyagym.make()` builds. This is the Gymnasium-facing part.

```mermaid
classDiagram
    direction LR

    class VidyaEnv {
        <<changed>>
        adapter: GameAdapter
        task: Task
        validator: StepValidator
        observation_space
        action_space
        metadata
        render_mode
        reset(seed, options) obs, info
        step(action) obs, reward, terminated, truncated, info
        render() ndarray
        close()
        snapshot() dict
        restore(token) obs
    }
    class GameAdapter {
        <<interface>>
        observation_space
        action_space
        reset(seed, options) ResetResult
        step(action) Transition
        close()
    }
    class Task {
        <<interface>>
        id: str
        max_steps: int
        reset_options(seed) dict
        begin(initial: ResetResult)
        describe(state) str
        evaluate(transition: Transition) TaskResult
    }
    class AdapterPlugin {
        <<interface>>
        descriptor: AdapterDescriptor
        create_adapter(config) GameAdapter
        create_task(task_id, kwargs) Task
    }
    class SimplePlugin {
        from_manifest(path, spaces, tasks, noop_action)$ SimplePlugin
    }
    class StepValidator {
        <<new>>
        epoch, tick, action_seq, event_seq
        begin(epoch, tick)
        check(transition)
    }
    class BridgeAdapter {
        <<changed>>
        manifest: Manifest
        connection: BridgeConnection
        noop_action
        capabilities: CapabilitySet
        reset(seed, options) ResetResult
        step(action) Transition
        snapshot() str
        restore(id) ResetResult
        detach() GameHandle
        close()
    }
    class DummyAdapter {
        fault: DummyFault
    }
    class BridgeConnection {
        <<new>>
        client: BridgeClient
        game: GameHandle
        hello: dict
        open(package, port, attach, launcher)$ BridgeConnection
        request(message, timeout)
        detach() GameHandle
        close()
    }
    class BridgeClient {
        host, port
        try_connect() bool
        connect(wait, alive)
        request(message, timeout) reply, pixels
        close()
    }

    VidyaEnv --> GameAdapter
    VidyaEnv --> Task
    VidyaEnv --> StepValidator
    AdapterPlugin <|.. SimplePlugin
    SimplePlugin ..> GameAdapter : creates
    SimplePlugin ..> Task : creates
    GameAdapter <|.. BridgeAdapter
    GameAdapter <|.. DummyAdapter
    BridgeAdapter --> BridgeConnection
    BridgeConnection --> BridgeClient
```

`make("<adapter>/<task>")` looks up the `AdapterPlugin` in the registry, asks it for a
`GameAdapter` and a `Task`, and returns a `VidyaEnv` around them. Data passed between them
(`ResetResult`, `Transition`, `TaskResult`, `GameEvent`, `CapabilitySet`) stays as it is.

### The machine and packages

Where the game is installed, how it is launched, and how the sandbox reaches it.

```mermaid
classDiagram
    direction LR

    class Host {
        <<new interface>>
        platform() dict
        launch(package_id, port, launcher) GameHandle
        install_mod(package_id, game_dir) Receipt
        runtime_check(package_id) Report
        runtime_setup(package_id) Report
        detect(package_id, path) dict
        ls(package_id, path) dict
        game_dirs(package_id) dict
    }
    class LocalHost {
        <<new>>
        workspace: Path
    }
    class RemoteHost {
        <<new>>
        url, token
        call(method, path, body)
    }
    class HostServer {
        <<changed>>
        local: LocalHost
        approve: Approver
        token
        routes: dict
    }
    class Package {
        <<new>>
        root: Path
        manifest: Manifest
        module: str
        load(dir)$ Package
        find(workspace, id)$ Package
        installed(id)$ Package
        plugin() AdapterPlugin
        receipt() Receipt
        install(game_dir, pip, build) Receipt
        uninstall()
        check() Report
        render_docs() dict
        game(game_dir) Game
        copy_to(new_id, dir) Package
    }
    class Manifest {
        <<changed>>
        id, platform, port, launch, build, install
        game_dir, steam_app, timeouts, tasks
    }
    class Receipt {
        <<new>>
        id, source, game_dir, launcher
        files
    }
    class Game {
        <<new>>
        package: Package
        game_dir: Path
        launcher: Launcher
        launch(port) LocalGame
        stop_leftovers() list
        protected_dirs() list
        pidfile(port) Path
        guard_file(port) Path
        log_file(port) Path
    }
    class Launcher {
        <<interface>>
        name
        steam_exe
        available() bool, str
        wrap(command) list
        environment(adapter_id) dict
    }
    class NativeLauncher
    class CrossOverLauncher
    class ProtonLauncher
    class Guard {
        take(path, dirs, game_dir, writes)$ Guard
        restore() dict
    }
    class GameHandle {
        <<interface>>
        alive() bool
        log_tail(lines) str
        stop()
    }
    class LocalGame
    class RemoteGame

    Host <|.. LocalHost
    Host <|.. RemoteHost
    RemoteHost ..> HostServer : HTTP
    HostServer o-- LocalHost
    LocalHost ..> Package : find()
    Package --> Manifest
    Package --> Receipt
    Package ..> Game : game()
    Game --> Launcher
    Game ..> Guard : before launch
    Launcher <|.. NativeLauncher
    Launcher <|.. CrossOverLauncher
    Launcher <|.. ProtonLauncher
    GameHandle <|.. LocalGame
    GameHandle <|.. RemoteGame
    Game ..> LocalGame : launch()
    RemoteHost ..> RemoteGame : launch()
    LocalGame --> Guard : restores on stop
```

### Tools

Checks, rollouts, and recordings, which the CLI and qualification are built from.

```mermaid
classDiagram
    direction LR

    class Checklist {
        <<new>>
        name
        stage(name)
        run(name, fn) CheckResult
        report() Report
    }
    class Report {
        <<changed>>
        subject
        capabilities
        checks: list~CheckResult~
        passed: bool
    }
    class CheckResult {
        <<changed>>
        name
        status: passed, failed, skipped
        detail
        metrics
        code
        fix
    }
    class Rollout {
        <<new>>
        env: gymnasium.Env
        reset(seed) Episode
        step(action) float
        run(policy, seed, cap) Episode
    }
    class Episode {
        <<new>>
        seed
        actions
        rewards
        success
        reason
        error
    }
    class Record {
        <<new>>
        gymnasium.Wrapper
        lines
        saved
        save() Path
        write(path) Path
    }
    class SaveFrames
    class Session {
        <<changed>>
        env: Record
        rollout: Rollout
        handle(request) dict
        play(segments) Path
    }

    Checklist --> Report
    Report --> CheckResult
    Rollout ..> Episode : produces
    Session --> Record
    Session --> Rollout
```

Who uses them:

| User | Checklist | Rollout | Wrapper |
|---|---|---|---|
| `qualify()` and task validity | yes | random play, do-nothing, replays, frame checks | |
| `check_bridge()` | yes | | |
| `Package.check()`, `doctor` | yes | | |
| `LocalHost.runtime_check()` | yes | | |
| `make()` (default) | | | `Record` to `~/.vidyagym/runs/` |
| `Session`, `cli play` | | yes | `Record` to `evidence/runs/` |
| `cli run` | | yes | `Record` (from `make()`) |
| `cli frames` | | yes | `SaveFrames` |
| `record` (offline traces) | | yes | `Record`, one JSONL trace |

### `Host`: one interface, local or remote

```python
class Host(Protocol):
    def platform(self) -> dict: ...
    def launch(self, package_id: str, port: int | None, launcher: str | None) -> GameHandle: ...
    def install_mod(self, package_id: str, game_dir: str | None) -> Receipt: ...
    def runtime_check(self, package_id: str | None) -> Report: ...
    def runtime_setup(self, package_id: str | None) -> Report: ...
    def detect(self, package_id: str, path: str) -> dict: ...
    def ls(self, package_id: str, path: str) -> dict: ...
    def game_dirs(self, package_id: str) -> dict: ...

def host() -> Host:
    """RemoteHost inside the builder sandbox, LocalHost everywhere else. The only place
    that reads $VIDYAGYM_HOST_URL."""
```

- `LocalHost` holds today's local implementations (`start_local`, `launch.runtime.check/setup`,
  `host_info`, `detect_game`, the file-placing half of `install`).
- `RemoteHost` is today's `HostClient` plus one method per operation; it returns a `RemoteGame`
  from `launch()`.
- `HostServer` exposes a `LocalHost` over HTTP with a route table
  (`("POST", "launch") -> local.launch`) in place of the if/elif chain, and keeps the token,
  approval, and workspace checks it has today.

```mermaid
sequenceDiagram
    participant C as Caller (CLI, install, BridgeConnection)
    participant F as host()
    participant R as RemoteHost
    participant S as HostServer
    participant L as LocalHost

    C->>F: host()
    alt inside the sandbox
        F-->>C: RemoteHost
        C->>R: launch("minecraft", 7777)
        R->>S: POST /launch
        S->>S: check token, approve, package in workspace
        S->>L: launch("minecraft", 7777)
        L-->>S: LocalGame
        S-->>R: {instance}
        R-->>C: RemoteGame(instance)
    else on the host
        F-->>C: LocalHost
        C->>L: launch("minecraft", 7777)
        L-->>C: LocalGame
    end
```

Callers stop branching. `install()` loses `via_host` and `_install_via_host()`: it builds
locally and calls `host().install_mod()`. Every `_remote()` branch in `cli.py` becomes a single
`host().<operation>()` call.

### `Package`: an environment package on disk

```python
class Package:
    root: Path
    manifest: Manifest

    @classmethod
    def load(cls, path) -> Package: ...                 # dir or vidyagym.yaml
    @classmethod
    def find(cls, workspace, package_id) -> Package: ...  # walk the workspace (HostService today)
    @classmethod
    def installed(cls, package_id) -> Package: ...      # via the install receipt

    @property
    def module(self) -> str: ...                        # vidyagym_<id>
    def plugin(self) -> AdapterPlugin: ...              # loader.load_plugin today
    def receipt(self) -> Receipt | None: ...
    def install(self, *, game_dir=None, pip=True, build=True) -> Receipt: ...
    def uninstall(self, *, pip=True) -> None: ...
    def check(self, *, require_qualification=True) -> Report: ...
    def render_docs(self) -> dict[str, str]: ...
    def write_docs(self) -> list[Path]: ...
    def game(self, game_dir=None) -> Game: ...
    def copy_to(self, new_id, directory=None, *, port=None) -> Package: ...
```

`Manifest` stays the validated contents of `vidyagym.yaml`. `Package` is the folder around it.
The three "find a package" copies and `cli._runtime_manifest()` become `Package.find()` and
`Package.installed()`.

### `Game`: one package's game on this machine

```python
class Game:
    package: Package
    game_dir: Path | None    # resolved once: argument, then receipt, then manifest candidates
    launcher: Launcher       # select_launcher(platform)

    def launch(self, port: int) -> LocalGame: ...        # start_local today
    def stop_leftovers(self) -> list[int]: ...           # stop_left_running today
    def protected_dirs(self) -> list[Path]: ...          # guard.protected_dirs today

    # one place for per-game state names
    def pidfile(self, port) -> Path: ...
    def guard_file(self, port) -> Path: ...
    def log_file(self, port) -> Path: ...
```

The four game-directory resolutions become `Game.game_dir`. `start_local()` splits into
readable steps (launcher, command, Steam, guard, process) behind `Game.launch()`.

### `BridgeConnection` and `StepValidator`

```python
class BridgeConnection:
    """A connected bridge, plus the game this connection launched (if it launched one)."""

    @classmethod
    def open(cls, package, *, port=None, attach="auto", launcher=None,
             on_launch=None) -> BridgeConnection: ...
    def request(self, message, timeout=None): ...
    def detach(self) -> GameHandle | None: ...   # leave the game running
    def close(self) -> None: ...                 # send close, stop the game it launched
```

```mermaid
sequenceDiagram
    participant U as BridgeAdapter / install --verify / bridge check
    participant B as BridgeConnection.open()
    participant H as host()
    participant G as GameHandle

    U->>B: open(package, attach="auto")
    B->>B: try_connect(host, port)
    alt bridge already listening
        B-->>U: connection (no game)
    else nothing listening
        B->>H: launch(package, port)
        H-->>B: GameHandle
        B->>B: wait until connected or game exits
        alt failed
            B->>G: log_tail(), stop()
            B-->>U: BridgeError with log tail
        end
    end
    B->>B: hello, check protocol version
    B-->>U: connection(hello, capabilities, game)
```

`StepValidator` holds the last epoch, tick, action seq, and event seq, and raises
`ContractViolation` on a bad step. `VidyaEnv` uses it on `Transition`s; `check_bridge` uses it on
raw replies. One set of rules, one set of messages.

### `Checklist`: one way to run and report checks

```python
class Checklist:
    def __init__(self, log=None): ...
    def stage(self, name: str) -> ContextManager: ...   # later stages are skipped after a failure
    def run(self, name, check, *, code=None, fix=None) -> bool: ...   # check() -> str | dict | None
    def record(self, name, ok, detail=None, *, code=None, fix=None) -> bool: ...
    def skip(self, name, why) -> None: ...
    def report(self, kind=Report, **fields) -> Report: ...

class Skip(Exception): ...
class Fail(Exception): ...

def report_json(report) -> dict: ...      # {"ok": passed, "checks": [...], ...}
def format_report(report) -> list[str]: ...
```

Every set of checks is a `CheckSuite` subclass whose checks are methods marked with
`@check(stage)`. `run()` runs them stage by stage on a `Checklist` and returns the `Report`;
a stage runs only if every earlier stage passed. Shared state (the launched game, the bridge
client, the loaded manifest) lives on the instance, and `setup`/`teardown`/`followed_by`/
`extra_checks`/`report_fields` are the hooks:

```python
class CheckSuite:
    report_kind = Report
    def setup(self): ...
    def teardown(self, checklist): ...
    def extra_checks(self) -> list[tuple[stage, name, check]]: ...   # e.g. a plugin's own checks
    def followed_by(self) -> list[CheckSuite]: ...                   # continue on the same checklist
    def report_fields(self) -> dict: ...
    def run(self) -> Report: ...

class PackageChecks(CheckSuite):
    @check("manifest", name="manifest")
    def manifest_valid(self): ...
    @check("package")
    def layout(self): ...
```

| Suite | Module | Function kept for callers |
|---|---|---|
| `Qualification` (followed by `TaskValidity`) | `qualification/runner.py` | `qualify()` |
| `TaskValidity` | `qualification/validity.py` | `validity_checks()` |
| `BridgeChecks` | `bridge/check.py` | `check_bridge()` |
| `PackageChecks` | `package/check.py` | `check_package()` |
| `InstalledChecks` | `package/install.py` | `doctor_package()` |
| `RuntimeChecks` | `launch/runtime.py` | `runtime.check()` |

Each check has a fixed name. Checks over a list (an installed package's requirements and
files) are one check that names every missing item in its failure. Checks that don't apply
(Steam checks for a non-Steam game) raise `Skip`.

`qualify`, task validity, `bridge check`, `package check`, `doctor <id>`, and `runtime check`
all produce a `Report` (`QualificationReport` adds adapter, task, version, capabilities). Each
`CheckResult` can carry an error code and a fix. The CLI has one printer, `_print_report(report,
as_json, verdict)`, which keeps each command's verdict words (QUALIFIED, BRIDGE OK, OK, READY).
A plugin can add its own qualification checks with `qualification_checks(options)`.

### `Rollout` and `Recorder`

```python
@dataclass
class Episode:
    seed: int | None
    policy: str
    fingerprint: str | None
    actions: list
    rewards: list[float]
    progress: list[float]
    success: bool            # terminated with info["success"]
    terminated: bool
    truncated: bool
    reason: str | None
    error: str | None        # truncated for anything but the time limit
    # ret, steps, done, complete, steps_per_s

class Rollout:
    def __init__(self, env): ...
    def reset(self, seed=None, *, policy="random") -> Episode: ...
    def step(self, action) -> float: ...
    def run(self, policy=None, *, seed, cap, label="random") -> Episode: ...

class Record(gymnasium.Wrapper):     # vidyagym.wrappers: the one recorder
    def __init__(self, env, directory=None, *, environment=None, code=None, options=None,
                 task_kwargs=None, frames=False, pixels=False, recorded_by=None): ...
    lines: list[dict]                # header, then reset and step lines
    saved: list[Path]                # per-episode recordings, with `directory`
    def save(self) -> Path | None: ...
    def write(self, path) -> Path: ...   # every episode as one JSONL trace
```

`cli run`, `cli frames`, `traces.record`, task validity (random play, do-nothing, replays), the
runner's fingerprint and frame checks, and the stepping in `Session` and `play` all use
`Rollout`, which only drives the environment. Recording is a wrapper: `Record` writes the trace
lines, the per-episode recordings with code hash and options, and the `index.jsonl` run log
that `qualify` reads, for `make()`, sessions, `play`, and `trace record` alike. `SaveFrames`
saves PNGs for `cli frames`. `write_png` lives in `rollout.py`.

### Scaffolding without string templates

- The template is a real, working package in `vidyagym/package/template/`: id `template`,
  module `vidyagym_template`, one task `template-task` (class `TemplateTask`).
- `scaffold()` copies it under the new id exactly the way `vidyagym new --from` copies any
  package (`_copy_as`): rename `src/vidyagym_template`, rename the module name where Python and
  config files import it, set `name` and the entry point in `pyproject.toml` and `id` in
  `vidyagym.yaml`.
- Then it renames `TemplateTask` / `template-task` to the chosen task (`--task` keeps working)
  and sets `display_name`, `platform`, `game_dir`, `port` and the `vidyagym` version pin. Values
  are set per key with `yaml.safe_dump` (TOML: JSON), so the comments in the template stay.
- Renames are whole identifiers only, and the placeholders are unusual on purpose, so nothing
  else is touched. `test_live.py` reads the environment id from the plugin instead of naming it.

### File structure after the refactor

Legend: **[new]** new file, **[changed]** existing file reorganized, **[renamed]** same file
with a new name. Unmarked files are unchanged.

```text
vidyagym/
├── __init__.py              Public API: make, VidyaEnv, GameAdapter, Task, SimplePlugin, data types
├── api.py                   make("<adapter>/<task>"): look up the plugin, build adapter + task, return VidyaEnv
├── registry.py              Find adapter plugins: built-in dummy + installed `vidyagym.adapters` entry points
├── cli.py          [changed]  Typer commands only: parse args, call one library method, print the Report.
│                              No branching on sandbox vs host, no rollout loops, no launch logic
├── checks.py       [new]      Checklist (run named checks in stages, Skip/Fail), report_json,
│                              format_report. Used by qualify, bridge check, package check, doctor,
│                              runtime check
├── rollout.py      [new]      Rollout (reset/step/run any gymnasium.Env -> Episode), Episode,
│                              write_png
├── wrappers.py     [new]      Record (every trajectory: traces, recordings, run log), SaveFrames
├── session.py      [changed]  Play sessions: keep one env open and answer step/reset/end over a local
│                              socket; start() spawns it, Session.play() runs a fixed plan. Steps
│                              through Rollout
├── paths.py                 Per-user state dir (~/.vidyagym): installs/, games/, logs/
├── skill_resources.py       Locate and install the shipped skills into a project
│
├── runtime/                 The Gymnasium environment
│   ├── __init__.py
│   ├── contracts.py         Interfaces: GameAdapter, Task, AdapterPlugin; SimplePlugin
│   └── env.py      [changed]  VidyaEnv (gymnasium.Env: reset, step, render, close, snapshot/restore),
│                              ContractViolation, StepValidator (tick/seq/event rules, shared with
│                              bridge check)
│
├── schemas/                 Data types shared by everything
│   ├── __init__.py
│   ├── models.py   [changed]  ResetResult, Transition, TaskResult, GameEvent, CapabilitySet,
│   │                          AdapterDescriptor, AdapterConfig; Report + CheckResult (today's
│   │                          QualificationReport/Check, plus optional code and fix per check)
│   └── vidyagym.schema.json   JSON Schema of vidyagym.yaml (generated by `vidyagym schema`)
│
├── adapters/
│   ├── __init__.py
│   └── dummy/
│       ├── __init__.py
│       └── plugin.py   [changed]  DummyAdapter + CounterTask with fault injection; its extra
│                                  reference checks via qualification_checks() instead of an
│                                  `if adapter_id == "dummy"` in qualify
│
├── bridge/                  Talking to a game mod over the bridge protocol
│   ├── PROTOCOL.md          Protocol spec (also copied into new packages)
│   ├── __init__.py
│   ├── codec.py             to_wire / from_wire between Gymnasium values and JSON
│   ├── client.py   [changed]  BridgeClient: socket, JSON lines, hello() handshake,
│   │                          bridge_host()
│   ├── connection.py [new]    BridgeConnection: attach to a running bridge or launch the game through
│   │                          host(), wait, log tail on failure, hello. The one copy of this logic.
│   │                          detach() keeps the game, disconnect() drops only the socket, close()
│   │                          ends both
│   ├── adapter.py  [changed]  BridgeAdapter (GameAdapter): reset/step/snapshot/restore over a
│   │                          BridgeConnection; maps replies to ResetResult/Transition
│   ├── check.py    [changed]  check_bridge(): fast protocol conformance; Checklist + StepValidator.
│   │                          check_installed_bridge(): port/spaces from an installed adapter,
│   │                          launches the game if nothing listens
│   └── fake.py              Reference fake bridge (1-D jump course) for tests and examples
│
├── package/                 Environment packages on disk (vidyagym-<id>/)
│   ├── __init__.py
│   ├── package.py  [new]      Package: load/find/installed, manifest, module, plugin(), receipt(),
│   │                          game(). Absorbs loader.py
│   ├── manifest.py [changed]  Manifest: the validated contents of vidyagym.yaml
│   ├── install.py  [changed]  Install steps: requirements, pip, build, place the artifact via
│   │                          host().install_mod(); place() does the local copy; doctor_package()
│   │                          as a Checklist; pip_command() shared by install and uninstall
│   ├── check.py    [changed]  Package checks (layout, pyproject, plugin, clean content, docs current,
│   │                          qualification) as a Checklist
│   ├── docs.py              Render README.md, INSTALLATION.md, AGENTS.md from a manifest
│   ├── scaffold.py [changed]  `vidyagym new` (and `new --from`): copy template/ or a package under a
│   │                          new id, rename placeholders, set manifest values; detect platform.
│   │                          No Python generated from strings
│   ├── traces.py   [changed]  Offline task tests: replay recorded traces through a Task.
│   │                          Recording goes through Rollout + TraceRecorder
│   └── template/   [new]      The new-package template, a real package with id `template`:
│       ├── vidyagym.yaml          commented manifest; values set per key when copied
│       ├── pyproject.toml         name, entry point, version pin set when copied
│       ├── .gitignore
│       ├── src/vidyagym_template/ renamed to vidyagym_<id> when copied
│       │   ├── __init__.py
│       │   ├── plugin.py          spaces + SimplePlugin.from_manifest; relative imports only
│       │   └── tasks.py           TemplateTask and TASKS (renamed to the chosen task)
│       ├── tests/
│       │   ├── test_tasks.py      offline trace replay
│       │   └── test_live.py       live rollout + qualify; reads the id from the plugin
│       └── bridge/README.md       (PROTOCOL.md and evidence/traces/ are added when copied)
│
├── launch/                  Running a game on this machine
│   ├── __init__.py
│   ├── game.py     [renamed]  was process.py. Game: resolve game_dir once (argument, receipt,
│   │                          candidates), pick the launcher, expand the command, guard, start ->
│   │                          LocalGame; stop_leftovers(); pidfile/guard/log names in one place.
│   │                          GameHandle interface, LocalGame
│   ├── launchers.py         Launcher interface; Native, CrossOver (macOS), Proton (Linux)
│   ├── guard.py             Guard: snapshot the game install/settings before launch, restore after
│   ├── runtime.py  [changed]  CrossOver bottle + Windows Steam check/setup; results as a Checklist
│   └── detect.py            Host OS info; detect a game's platform from binary headers
│
├── host/                    Reaching the machine: directly, or from the sandbox over HTTP
│   ├── __init__.py [changed]  Host interface and host(): RemoteHost in the sandbox, LocalHost
│   │                          otherwise. The only place that reads VIDYAGYM_HOST_URL.
│   │                          readiness(): the `vidyagym doctor` report
│   ├── local.py    [new]      LocalHost: does each operation on this machine
│   ├── remote.py   [new]      RemoteHost (HTTP client, was HostClient) and RemoteGame
│   │                          (GameHandle over HTTP); both moved out of launch/process.py
│   └── server.py   [renamed]  was service.py. HostServer: serves a LocalHost over HTTP with a route
│                              table; token, launch approval, workspace-only packages
│
├── qualification/           Is an environment correct and is its task valid?
│   ├── __init__.py
│   ├── runner.py   [changed]  qualify(): staged protocol/API/observation/rollout checks on a Checklist;
│   │                          check_env always; internals via env.unwrapped
│   └── validity.py [changed]  Do-nothing, random play, recorded agent runs; uses Rollout
│
├── sandbox/                 Docker builder sandbox for coding agents
│   ├── __init__.py
│   ├── Dockerfile
│   ├── entrypoint.sh
│   └── run.py      [changed]  Build image, write workspace briefing, start HostServer, run container.
│                              Sandbox pyproject dependencies read from package metadata
│
├── skills/                  Agent instructions shipped as files (SKILL.md each)
└── vendor/universal_modder/ Vendored game-scanning and modding knowledge tool
```

Removed by being absorbed:

- `package/loader.py` into `Package` in `package/package.py`.
- `launch/process.py` into `launch/game.py` (game launching) and `host/remote.py` (HTTP client).
- `host/service.py` into `host/server.py` (the HTTP part) and `host/local.py` (the operations).

Each concept lives in one place:

- Sandbox-vs-host branching: only in `host/__init__.py`.
- Connecting to a bridge: only in `bridge/connection.py`.
- Finding a package or its game folder: only in `package/package.py` and `launch/game.py`.
- Check running: only in `checks.py`.
- Rollout loops: only in `rollout.py`.

Decisions: `host/` is split into `__init__.py`, `local.py`, `remote.py` and `server.py`.
`checks.py` and `rollout.py` sit at the top level because qualification, bridge, package,
launch, session and the CLI all use them. The `Game` class in `launch/game.py` means only the
running game program; "the game" in the game/task sense is still the package's `GameAdapter`.

---

## 3. What `cli.py` becomes

Each command parses arguments, calls one method, and prints the result.

```mermaid
flowchart LR
    subgraph today["Today: commands hold the logic"]
        T1["bridge check<br/>~90 lines: build adapter, probe,<br/>launch, connect, log tail, check, print"]
        T2["runtime check<br/>branch on _remote(), call local or HTTP, print"]
        T3["platform<br/>branch on _remote(), glob for manifests,<br/>read receipt, detect, print"]
    end
    subgraph after["After: commands call one method"]
        N1["bridge check<br/>BridgeConnection.open(pkg) + check_bridge(conn)<br/>print_report()"]
        N2["runtime check<br/>host().runtime_check(id)<br/>print_report()"]
        N3["platform<br/>host().detect(id, path)<br/>print_platform()"]
    end
    T1 --> N1
    T2 --> N2
    T3 --> N3
```

---

## 4. What stays as is

- `VidyaEnv`, `GameAdapter`, `Task`, `AdapterPlugin`, `SimplePlugin`, `make()`, the registry,
  and the data models. These are the public API and are already clean.
- `Launcher` and its three implementations, `Guard`, `BridgeClient`, the wire codec, the fake
  bridge, and the dummy adapter.
- The folder layout. The classes go into the existing folders (`Host` in `host/`, `Game` in
  `launch/`, `Package` in `package/`, and so on).

Minor tidy-ups that can ride along but are not worth a class of their own:

- The PNG writer exists in `session.py` and is re-wrapped in `cli.py`.
- The pip-or-uv command is built in both `install` and `uninstall`.
- `qualify` special-cases `adapter_id == "dummy"`; the dummy plugin could supply its extra checks
  through an optional `qualification_checks()` method instead.
- Environment variables are each read in one or two places; collecting them into one settings
  object is optional.

---

## 5. Order of work

Each step lands on its own with the full test suite green.

```mermaid
flowchart LR
    S0["0. Gymnasium API test<br/>+ env.unwrapped everywhere"] --> S1
    S1["1. Host<br/>LocalHost / RemoteHost / HostServer"] --> S2["2. Package + Game"]
    S2 --> S3["3. BridgeConnection<br/>+ StepValidator"]
    S3 --> S4["4. Checklist<br/>+ one report printer"]
    S4 --> S5["5. Rollout + Recorder"]
    S5 --> S6["6. Template scaffold<br/>+ thin CLI"]
```

0. **Gymnasium API test** first: a test that runs `check_env` on `vidyagym.make(...)` in every
   `obs_mode`, wrapped and unwrapped. Every later step must keep it passing.
1. **Host**: it removes the most branching, and `Game` and `Package` are simpler without it.
2. **Package and Game** next: the lookups and game-directory resolution collapse.
3. **BridgeConnection and StepValidator**: the three connect paths become one, and the
   protocol rules are written once.
4. **Checklist**: one result type and one printer.
5. **Rollout and Recorder**: the rollout loops and recording formats.
6. **Template scaffold and thin CLI**: mostly follow from the steps above.
