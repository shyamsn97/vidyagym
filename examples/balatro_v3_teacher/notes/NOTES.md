# Build notes: balatro/full_run (v3, with teacher)

## Recon (2026-12-02)
- Host macOS 13.5 arm64 (not in the sandbox). Balatro 1.0.1o, Steam app 2379780, LÖVE 11 game
  (`Balatro.app/Contents/MacOS/love`). No anti-cheat, offline single-player.
- `games scan` route 1: Lovely + Lua injection. The kb holds one Balatro note (a Steamodded deck mod, Windows).
- Prior art: `../balatro/vidyagym-balatro` is a qualified package for the same goal. Its route was
  Lovely 0.9.0 from a package-private `LOVELY_MOD_DIR`, plus a LuaSocket TCP server polled in
  `love.update`. Reset builds the run as a synthetic challenge table through `G.FUNCS.start_run`.
  I reused that bridge and the task/catalog code as the base rather than rewriting them.

## Decisions
- id `balatro`, port 7796 (so it doesn't clash with the reference package's 7795).
- Input: `mode: bridge`. Balatro is a turn-based UI card game; actions go through the game's own
  `G.FUNCS` button callbacks.
- **Action space changed from the reference**: `Dict({"move": Discrete(113)})`, a flat table of
  named moves (`moves.py`). The bridge decodes `{move: n}` with the same table; the long form
  `{kind,index,target,cards}` is still accepted.
  - Why: VidyaGym's SB3 `VidyaActionAdapter` (vidyagym/train/wrappers.py) requires a Dict of
    *Discrete* subspaces. The reference's `cards: MultiBinary(24)` makes `vidyagym train` raise.
  - A single Discrete also lets `VidyaActionMasker` mask exactly from `legal_actions`
    (dict_single mode). A factorized kind/index/target mask could not express that.
  - The `cards` mask was redundant anyway: toggle selects, and play/discard act on the selection.
  - `move_hand` was dropped. Card order in hand barely matters in vanilla.
- Speed: the bridge accepts `options.speed` and sets `GAMESPEED = game_speed * speed` (capped at
  64). It claims `timescale: true`.
- Teacher (`src/vidyagym_balatro/teacher.py`): stateless and deterministic. It always selects the
  blind. It estimates every 1-5 card subset as (hand chips + card chips) x mult from the live hand
  levels, and plays the best one padded to 5 cards. It discards when it can't reach the blind,
  keeping the best hand and any 4-card flush draw. It buys affordable jokers and buy-and-uses
  planets when it has $5 spare, and takes jokers or planets from packs. It only emits moves that
  appear in `legal_actions`.
- Reward unchanged from the reference: blind +1, ante +1, win +10, loss -1, plus score shaping
  0.5 x new best fraction of the blind (pays 0 on noop, at most 0.5 per blind).

## VidyaGym issues
- `vidyagym.train.wrappers.VidyaActionAdapter` rejects Dict action spaces with any non-Discrete
  subspace (MultiBinary). Package-side workaround: a flat Discrete move table.
