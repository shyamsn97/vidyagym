// VidyaGym CS2 in-engine bridge (CS2 VScript / cs_script). Reusable and game-wide: it holds no task
// constants. The host side (launcher.py) sends `vg ...` console commands; this script answers with
// `VGS <json>` state lines (every think) and `VGE <json>` event lines on the console stream.
import { Instance as I, Console as C } from "cs_script/point_script";

const TICK = 0.05;
let cfg = { bots: null, player: null, enforce: true };
let epoch = 0, evseq = 0, rngState = 1, kills = 0, shots = 0, hits = 0, deaths = 0;
let t0 = 0;
const assigned = new Map(); // bot slot -> {x,y,z}

function rng() { // mulberry32
  rngState = (rngState + 0x6D2B79F5) | 0;
  let t = Math.imul(rngState ^ (rngState >>> 15), 1 | rngState);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}
const rv = (v) => v ? [Math.round(v.x * 100) / 100, Math.round(v.y * 100) / 100, Math.round(v.z * 100) / 100] : null;
const emit = (kind, payload) => C.Log("VGE " + JSON.stringify({ seq: evseq++, k: kind, t: I.GetGameTime(), ep: epoch, p: payload || {} }));

function ctrlOf(pawn) { try { return pawn.GetOriginalPlayerController(); } catch (e) { return undefined; } }
function isBot(pawn) { const c = ctrlOf(pawn); return !!c && c.IsBot(); }
function pawns() { return I.FindEntitiesByClass("player").filter((p) => p && p.IsValid()); }
function human() { return pawns().find((p) => !isBot(p)); }
function bots() { return pawns().filter((p) => isBot(p)); }
function slotOf(p) { const c = ctrlOf(p); return c ? c.GetPlayerSlot() : -1; }

function losClear(from, to, ignore) {
  const r = I.TraceLine({ start: from, end: to, ignoreEntity: ignore, ignorePlayers: true });
  return !r.didHit;
}

// Sample a bot position in a sector of annulus around region.center, clear of walls and other bots.
function sample(region, self, player) {
  const c = region.center, others = [];
  for (const [slot, a] of assigned) if (slot !== slotOf(self)) others.push(a);
  const eyeH = region.eye_height || 64;
  for (let i = 0; i < 60; i++) {
    const ang = (region.yaw + (rng() * 2 - 1) * region.half_fov) * Math.PI / 180;
    const d = region.min_dist + rng() * (region.max_dist - region.min_dist);
    const x = c[0] + Math.cos(ang) * d, y = c[1] + Math.sin(ang) * d, z = c[2];
    if (others.some((o) => Math.hypot(o.x - x, o.y - y) < region.min_sep)) continue;
    const down = I.TraceLine({ start: { x, y, z: z + 40 }, end: { x, y, z: z - 60 }, ignorePlayers: true });
    if (!down.didHit || Math.abs(down.end.z - z) > (region.ground_tol || 6)) continue;
    const eye = { x: c[0], y: c[1], z: c[2] + eyeH };
    if (!losClear(eye, { x, y, z: z + eyeH }, player ? [player, self] : self)) continue;
    if (!losClear(eye, { x, y, z: z + 8 }, player ? [player, self] : self)) continue;
    return { x, y, z };
  }
  return null;
}

function place(pawn) {
  const b = cfg.bots;
  if (!b || !pawn || !pawn.IsValid() || !pawn.IsAlive()) return;
  const spot = sample(b.region, pawn, human());
  if (!spot) { emit("place_failed", { slot: slotOf(pawn) }); return; }
  assigned.set(slotOf(pawn), spot);
  pawn.Teleport({ position: spot, angles: { pitch: 0, yaw: (b.region.yaw + 180) % 360, roll: 0 }, velocity: { x: 0, y: 0, z: 0 } });
  emit("bot_spawn", { slot: slotOf(pawn), pos: rv(spot) });
}

function doReset(o) {
  epoch++; evseq = 0; kills = 0; shots = 0; hits = 0; deaths = 0;
  rngState = (o.seed | 0) || 1; cfg = { bots: o.bots || null, player: o.player || null };
  assigned.clear(); t0 = I.GetGameTime();
  const me = human();
  if (me && cfg.player) {
    me.Reset();
    const pl = cfg.player;
    me.Teleport({ position: { x: pl.pos[0], y: pl.pos[1], z: pl.pos[2] }, angles: { pitch: pl.pitch || 0, yaw: pl.yaw || 0, roll: 0 }, velocity: { x: 0, y: 0, z: 0 } });
    me.SetEyeAngles({ pitch: pl.pitch || 0, yaw: pl.yaw || 0, roll: 0 });
    if (pl.loadout) {
      me.DestroyWeapons();
      for (const w of pl.loadout) me.GiveNamedItem(w, w === pl.loadout[0]);
    }
  }
  if (cfg.bots) for (const b of bots()) { if (!b.IsAlive()) b.Reset(); place(b); }
  emit("reset", { player: !!me, bots: bots().length });
}

function think() {
  try { thinkBody(); } catch (e) { C.Log("VGERR think " + e); }
  I.SetNextThink(I.GetGameTime() + TICK);
}

function thinkBody() {
  const me = human(), bs = bots(), t = I.GetGameTime();
  if (cfg.bots) for (const b of bs) {
    if (!b.IsAlive()) { assigned.delete(slotOf(b)); continue; }
    const a = assigned.get(slotOf(b));
    if (!a) { place(b); continue; }
    const o = b.GetAbsOrigin();
    if (Math.hypot(o.x - a.x, o.y - a.y) > 8) b.Teleport({ position: a, velocity: { x: 0, y: 0, z: 0 } });
  }
  const st = { t, el: t - t0, ep: epoch, kills, shots, hits, deaths, p: null, bots: [] };
  if (me && me.IsValid()) {
    const w = me.GetActiveWeapon ? me.GetActiveWeapon() : undefined;
    st.p = { pos: rv(me.GetAbsOrigin()), eye: rv(me.GetEyePosition()), ang: [me.GetEyeAngles().pitch, me.GetEyeAngles().yaw], vel: rv(me.GetAbsVelocity()), hp: me.GetHealth(), alive: me.IsAlive(), ammo: w ? w.GetClipAmmo() : -1 };
  }
  for (const b of bs) st.bots.push({ id: slotOf(b), alive: b.IsAlive(), hp: b.GetHealth(), pos: rv(b.GetAbsOrigin()), eye: rv(b.GetEyePosition()) });
  C.Log("VGS " + JSON.stringify(st));
}

I.OnPlayerReset(({ player }) => { if (isBot(player)) place(player); });
I.OnPlayerKill(({ player, attacker, weapon }) => {
  const vb = isBot(player), ab = attacker && attacker.GetClassName && attacker.GetClassName() === "player" ? isBot(attacker) : null;
  if (vb && ab === false) { kills++; emit("kill", { slot: slotOf(player), pos: rv(player.GetAbsOrigin()) }); }
  else if (!vb) { deaths++; emit("death", {}); }
});
I.OnPlayerDamage(({ player, attacker, damage, hitGroup }) => {
  if (isBot(player) && attacker && attacker.GetClassName && attacker.GetClassName() === "player" && isBot(attacker) === false) { hits++; emit("hit", { slot: slotOf(player), damage, hitGroup }); }
});
I.OnGunFire(({ weapon }) => { const o = weapon.GetOwner(); if (o && !isBot(o)) { shots++; emit("shot", {}); } });

// Console lines are length-limited, so large payloads arrive as `vg chunk <k> <n> <cmd> <piece>`.
let chunks = [];
C.RegisterCheatCommand("vg", (args) => {
  let s = String(args).trim(), i = s.indexOf(" "), cmd = i < 0 ? s : s.slice(0, i), rest = i < 0 ? "" : s.slice(i + 1);
  try {
    if (cmd === "chunk") {
      const m = /^(\d+) (\d+) (\w+) ?([\s\S]*)$/.exec(rest);
      if (m[1] === "0") chunks = [];
      chunks.push(m[4]);
      if (chunks.length < +m[2]) return;
      cmd = m[3]; rest = chunks.join(""); chunks = [];
    }
    if (cmd === "reset") doReset(JSON.parse(rest));
    else if (cmd === "ping") C.Log("VGP " + rest);
  } catch (e) { C.Log("VGERR " + cmd + " " + e); }
});

I.SetThink(think);
I.SetNextThink(I.GetGameTime() + 0.5);
C.Log("VGH bridge script live");
