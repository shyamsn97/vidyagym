// Game-thread side of the bridge: reset (build a fight from options), actions through the
// player's own input paths, readiness, events, and the state snapshot.
//
// Nothing here describes a task: the character, encounter, deck, relics, potions, HP and seed all
// arrive in reset options from tasks.py, and the bridge builds exactly that.

using System;
using System.Collections.Generic;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using MegaCrit.Sts2.Core.Assets;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Context;
using MegaCrit.Sts2.Core.Debug;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Potions;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.MonsterMoves.Intents;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Saves;
using MegaCrit.Sts2.Core.Unlocks;

namespace VidyagymSts2;

public static class Game
{
    // Observation layout limits; plugin.py declares the same shapes.
    public const int MaxHand = 10;
    public const int MaxEnemies = 6;
    public const int MaxPowers = 12;
    public const int MaxPotions = 5;
    public const int MaxChoices = 40;
    public const int MaxOrbs = 10;

    // Action kinds; plugin.py ACTION_KINDS lists the same names in the same order.
    const int Noop = 0, Play = 1, EndTurn = 2, Potion = 3, Choose = 4, Confirm = 5, Skip = 6;

    // Readiness: frames the combat must stay idle, and how long an action may take to show.
    const int StableFrames = 8;
    const int MinFramesAfterAction = 3;
    const int ActionTimeoutFrames = 900;
    const int EndFrames = 20;

    public static string GameVersion = "unknown";

    static readonly object Lock = new();
    // pending action (network thread writes, game thread reads)
    static (long seq, JsonObject action)? _pending;
    static long? _applied;
    static long _epoch;
    // events (game thread appends, network thread drains)
    static readonly List<(long seq, string kind, long tick, JsonObject payload, double at)> Events = new();
    static long _eventSeq;

    // game-thread state
    static bool _resetting;
    static TaskCompletionSource<JsonObject>? _resetDone;
    static JsonObject? _built;
    static string _fingerprintSeed = "";
    static int _resetWaitFrames;
    static int _framesSinceAction = 1000;
    static int _stableStreak;
    static Func<bool>? _expect;
    static int _expectFrames;
    static bool _won, _lost;
    static int _endFrames;
    static bool _ready;
    static string _summary = "";
    static int _summaryAge = 1000;
    static IDisposable? _selectorScope;
    // Every enemy seen this fight with the highest max HP it had (summons included, dead ones kept).
    static readonly Dictionary<Creature, int> SeenEnemies = new(ReferenceEqualityComparer.Instance);
    public static readonly AgentSelector Selector = new();

    public static void Init()
    {
        try { GameVersion = ReleaseInfoManager.Instance.ReleaseInfo?.Version ?? "unknown"; } catch { }
        CombatManager.Instance.CombatWon += _ => { if (!_resetting && !_won) { _won = true; Event("combat_won", new JsonObject()); } };
        CombatManager.Instance.TurnStarted += state =>
        {
            if (_resetting) return;
            try
            {
                if (state.CurrentSide == CombatSide.Player)
                    Event("turn_started", new JsonObject { ["round"] = state.RoundNumber });
            }
            catch { }
        };
    }

    // ---- inputs ---------------------------------------------------------------------------

    /// act(seq, action): store as pending; the game thread applies it on its next frame.
    public static void Act(long seq, JsonObject action)
    {
        lock (Lock) _pending = (seq, action);
    }

    /// Release held input: actions are one-shot, so this only drops an unapplied one.
    public static void ReleaseInputs()
    {
        lock (Lock) _pending = null;
    }

    public static void OnFrame()
    {
        if (_resetting)
        {
            ResetTick();
            return;
        }
        ApplyPending();
        UpdateReadiness();
    }

    static void ApplyPending()
    {
        (long seq, JsonObject action)? pending;
        lock (Lock) { pending = _pending; _pending = null; }
        if (pending == null) return;
        var (seq, action) = pending.Value;
        try { Apply(action); }
        catch (Exception e) { Invalid(e.Message); }
        lock (Lock) _applied = seq;
        _framesSinceAction = 0;
        _stableStreak = 0;
        _ready = false;
        _summaryAge = 1000;
    }

    static int Int(JsonObject a, string key)
    {
        var node = a[key];
        if (node == null) return 0;
        try { return node.GetValue<int>(); }
        catch { return (int)node.GetValue<double>(); }
    }

    static void Invalid(string reason)
    {
        _expect = null;
        Event("invalid_action", new JsonObject { ["reason"] = reason });
    }

    /// Apply one decision through the player's own input path (what the UI does on a click).
    static void Apply(JsonObject a)
    {
        int kind = Int(a, "kind");
        int index = Int(a, "index");
        int target = Int(a, "target");
        _expect = null;
        if (kind == Noop) return;
        var me = Me();
        if (me == null || !CombatManager.Instance.IsInProgress) { Invalid("not in combat"); return; }
        if (_won || _lost) { Invalid("combat is over"); return; }
        if (Selector.Pending)
        {
            switch (kind)
            {
                case Choose: Selector.Choose(index); break;
                case Confirm: Selector.Confirm(); break;
                case Skip: Selector.Skip(); break;
                default: Invalid("a card choice is open: choose, confirm or skip"); return;
            }
            Event("choice_answered", new JsonObject { ["kind"] = kind, ["index"] = index });
            var token = Selector.Token;
            _expect = () => !Selector.Pending || Selector.Token != token;
            return;
        }
        if (!PlayPhase(me)) { Invalid("not the player's turn"); return; }
        var pcs = me.PlayerCombatState!;
        var cs = CombatManager.Instance.DebugOnlyGetState()!;
        switch (kind)
        {
            case Play:
            {
                var hand = pcs.Hand.Cards;
                if (index < 0 || index >= hand.Count) { Invalid($"no card at hand index {index}"); return; }
                var card = hand[index];
                Creature? t = null;
                if (card.TargetType == TargetType.AnyEnemy)
                {
                    var enemies = cs.Enemies;
                    if (target < 0 || target >= enemies.Count || !enemies[target].IsHittable) { Invalid($"enemy {target} cannot be targeted"); return; }
                    t = enemies[target];
                }
                else if (card.TargetType == TargetType.AnyAlly)
                {
                    Invalid($"{card.Id.Entry} needs another player to target"); return;
                }
                // Every other card is played without a target (CardModel.IsValidTarget(null)).
                if (!card.CanPlay(out var reason, out _)) { Invalid($"{card.Id.Entry} cannot be played: {reason}"); return; }
                if (!card.TryManualPlay(t)) { Invalid($"{card.Id.Entry} cannot be played on that target"); return; }
                Event("card_played", new JsonObject { ["card"] = card.Id.Entry, ["target"] = t == null ? -1 : target });
                _expect = () => !pcs.Hand.Cards.Contains(card);
                return;
            }
            case EndTurn:
            {
                int turn = pcs.TurnNumber;
                PlayerCmd.EndTurn(me, canBackOut: false);
                Event("turn_ended", new JsonObject { ["turn"] = turn });
                _expect = () => me.PlayerCombatState == null || me.PlayerCombatState.TurnNumber != turn;
                return;
            }
            case Potion:
            {
                var slots = me.PotionSlots;
                if (index < 0 || index >= slots.Count || slots[index] == null) { Invalid($"no potion in slot {index}"); return; }
                var potion = slots[index]!;
                if (potion.IsQueued) { Invalid("potion already queued"); return; }
                if (potion.Usage is not (PotionUsage.CombatOnly or PotionUsage.AnyTime)) { Invalid($"{potion.Id.Entry} cannot be used by hand"); return; }
                if (!potion.PassesCustomUsabilityCheck) { Invalid($"{potion.Id.Entry} cannot be used now"); return; }
                Creature? t = null;
                if (potion.TargetType == TargetType.AnyEnemy)
                {
                    var enemies = cs.Enemies;
                    if (target < 0 || target >= enemies.Count || !enemies[target].IsHittable) { Invalid($"enemy {target} cannot be targeted"); return; }
                    t = enemies[target];
                }
                else if (potion.TargetType is TargetType.Self or TargetType.AnyPlayer or TargetType.AnyAlly)
                {
                    t = me.Creature;
                }
                potion.EnqueueManualUse(t);
                Event("potion_used", new JsonObject { ["potion"] = potion.Id.Entry, ["target"] = t == null || t == me.Creature ? -1 : target });
                _expect = () => !me.PotionSlots.Contains(potion);
                return;
            }
            default:
                Invalid(kind is Choose or Confirm or Skip ? "no card choice is open" : $"unknown action kind {kind}");
                return;
        }
    }

    // ---- readiness ------------------------------------------------------------------------

    static Player? Me()
    {
        try
        {
            var rs = RunManager.Instance.DebugOnlyGetState();
            return rs == null ? null : LocalContext.GetMe(rs);
        }
        catch { return null; }
    }

    static bool PlayPhase(Player me)
    {
        var cs = CombatManager.Instance.DebugOnlyGetState();
        return CombatManager.Instance.IsInProgress && cs != null && cs.CurrentSide == CombatSide.Player
               && me.PlayerCombatState?.Phase == PlayerTurnPhase.Play;
    }

    /// The combat is idle on the player's turn: nothing queued, running, or animating a card.
    static bool Idle(Player? me)
    {
        if (me == null || !PlayPhase(me)) return false;
        if (CombatManager.Instance.PlayerActionsDisabled || CombatManager.Instance.IsOverOrEnding) return false;
        var rm = RunManager.Instance;
        if (rm.ActionExecutor.IsRunning || !rm.ActionQueueSet.IsEmpty) return false;
        var hand = NPlayerHand.Instance;
        if (hand != null && (hand.InCardPlay || hand.CurrentMode != NPlayerHand.Mode.Play)) return false;
        return true;
    }

    static void UpdateReadiness()
    {
        _framesSinceAction++;
        _summaryAge++;
        var me = Me();
        if (!_lost && me != null && _built != null && me.Creature.IsDead)
        {
            _lost = true;
            Event("combat_lost", new JsonObject());
        }
        if (_expect != null)
        {
            bool met;
            try { met = _expect(); } catch { met = true; }
            if (met || Selector.Pending || _won || _lost) _expect = null;
            else if (++_expectFrames > ActionTimeoutFrames)
            {
                _expect = null;
                Event("action_timeout", new JsonObject());
            }
        }
        else _expectFrames = 0;

        bool wasReady = _ready;
        if (_won || _lost)
        {
            _endFrames++;
            _ready = _endFrames >= EndFrames && _framesSinceAction >= MinFramesAfterAction;
        }
        else if (Selector.Pending)
        {
            _stableStreak = 0;
            _ready = _framesSinceAction >= MinFramesAfterAction && _expect == null;
        }
        else
        {
            _stableStreak = Idle(me) ? _stableStreak + 1 : 0;
            _ready = _expect == null && _framesSinceAction >= MinFramesAfterAction && _stableStreak >= StableFrames;
        }
        if (_ready && !wasReady) _summaryAge = 1000;
    }

    // ---- events ---------------------------------------------------------------------------

    /// event(kind, payload): append with the game tick and the bridge clock.
    public static void Event(string kind, JsonObject payload)
    {
        lock (Lock)
        {
            Events.Add((_eventSeq++, kind, (long)Godot.Engine.GetProcessFrames(), payload, Bridge.NowMs));
        }
    }

    public static JsonArray DrainEvents(double nowMs)
    {
        var list = new JsonArray();
        lock (Lock)
        {
            foreach (var (seq, kind, tick, payload, at) in Events)
            {
                list.Add(new JsonObject
                {
                    ["seq"] = seq, ["kind"] = kind, ["tick"] = tick,
                    ["age_ms"] = Math.Round(Math.Max(0, nowMs - at), 2),
                    ["payload"] = payload.DeepClone(),
                });
            }
            Events.Clear();
        }
        return list;
    }

    // ---- reset ----------------------------------------------------------------------------

    /// reset(seed, options): tear down any run, build the fight the options describe, and reply
    /// once the player's first turn is idle.
    public static Task<JsonObject> Reset(long? seed, JsonObject options)
    {
        if (_resetting) throw new Exception("a reset is already running");
        ReleaseInputs();
        var spec = Spec.Parse(options);
        _resetting = true;
        _resetDone = new TaskCompletionSource<JsonObject>();
        _built = null;
        _won = _lost = false;
        _endFrames = 0;
        _expect = null;
        _ready = false;
        Selector.Abandon();
        SeenEnemies.Clear();
        var done = _resetDone;
        BuildFight(spec).ContinueWith(t =>
        {
            if (t.IsFaulted)
            {
                _resetting = false;
                done.TrySetException(t.Exception!.InnerException ?? t.Exception);
            }
            else
            {
                _built = spec.Echo();
                _fingerprintSeed = spec.Canonical();
                _resetWaitFrames = 0;
                _stableStreak = 0;
            }
        }, TaskScheduler.FromCurrentSynchronizationContext());
        return done.Task;
    }

    static async Task BuildFight(Spec spec)
    {
        var rm = RunManager.Instance;
        _selectorScope?.Dispose();
        _selectorScope = null;
        if (rm.DebugOnlyGetState() != null) rm.CleanUp();
        NModalContainer.Instance?.Clear();
        // The game's own animation-speed preference, set in memory only (never saved).
        SaveManager.Instance.PrefsSave.FastMode = spec.FastMode;
        // No first-time tutorial popups over the fight (in memory only; the progress file is not written).
        SaveManager.Instance.Progress.EnableFtues = false;

        var player = Player.CreateForNewRun(spec.Character, UnlockState.all, 1uL);
        player.Deck.Clear(silent: true);
        foreach (var (card, _) in spec.Deck)
        {
            var c = card.ToMutable();
            c.FloorAddedToDeck = 1;
            player.Deck.AddInternal(c, -1, silent: true);
        }
        foreach (var relic in player.Relics.ToList()) player.RemoveRelicInternal(relic, silent: true);
        foreach (var relic in spec.Relics)
        {
            var r = relic.ToMutable();
            r.FloorAddedToDeck = 1;
            player.AddRelicInternal(r, -1, silent: true);
        }
        if (spec.PotionSlots > player.MaxPotionCount) player.AddToMaxPotionCount(spec.PotionSlots - player.MaxPotionCount);
        else if (spec.PotionSlots < player.MaxPotionCount) player.SubtractFromMaxPotionCount(player.MaxPotionCount - spec.PotionSlots);
        foreach (var potion in spec.Potions) player.AddPotionInternal(potion.ToMutable(), -1, silent: true);

        var acts = ActModel.GetDefaultList().ToList();
        acts[spec.Act.Index] = spec.Act;
        var state = RunState.CreateForNewRun(new List<Player> { player }, acts.Select(a => a.ToMutable()).ToList(),
            Array.Empty<ModifierModel>(), GameMode.Standard, isCustom: false, spec.Ascension, spec.RunSeed);
        int i = 0;
        foreach (var card in player.Deck.Cards.ToList())
        {
            if (i >= spec.Deck.Count) break;
            for (int u = 0; u < spec.Deck[i].upgrades; u++)
            {
                card.UpgradeInternal(silent: true);
                card.FinalizeUpgradeInternal();
            }
            i++;
        }
        rm.SetUpNewSingleplayer(state, shouldSave: false);
        player.Creature.SetMaxHpInternal(spec.MaxHp);
        player.Creature.SetCurrentHpInternal(spec.Hp);
        _selectorScope = rm.CardSelectorStack.UseLocalSelector(Selector);

        await PreloadManager.LoadRunAssets(state.Players.Select(p => p.Character));
        await rm.FinalizeStartingRelics();
        rm.Launch();
        NGame.Instance!.RootSceneContainer.SetCurrentScene(NRun.Create(state));
        await rm.SetActInternal(spec.Act.Index);
        rm.RunLocationTargetedBuffer.OnLocationChanged(state.RunLocation);
        rm.MapSelectionSynchronizer.OnLocationChanged(state.MapLocation);
        var encounter = spec.Encounter.ToMutable();
        encounter.DebugSetRng(spec.EncounterSeed);
        await rm.EnterRoomDebug(spec.Encounter.RoomType, MapPointType.Unassigned, encounter, showTransition: false);
    }

    /// While resetting: wait for the first player turn to be idle, then reply with started().
    static void ResetTick()
    {
        if (_built == null) return;
        _resetWaitFrames++;
        var me = Me();
        _stableStreak = Idle(me) ? _stableStreak + 1 : 0;
        bool choice = Selector.Pending;
        if (_stableStreak >= StableFrames * 2 || (choice && _resetWaitFrames > StableFrames))
        {
            _resetting = false;
            _framesSinceAction = 1000;
            _ready = true;
            _summaryAge = 1000;
            _resetDone?.TrySetResult(Started());
        }
        else if (_resetWaitFrames > 60 * 90)
        {
            _resetting = false;
            _resetDone?.TrySetException(new Exception("the fight did not reach an idle player turn"));
        }
    }

    /// started(): bump epoch, zero seq and events, return the start of the episode.
    static JsonObject Started()
    {
        lock (Lock)
        {
            _epoch++;
            _applied = null;
            _pending = null;
            _eventSeq = 0;
            Events.Clear();
        }
        var snap = SnapshotState();
        return new JsonObject
        {
            ["epoch"] = _epoch,
            ["tick"] = (long)Godot.Engine.GetProcessFrames(),
            ["fingerprint"] = Fingerprint(),
            ["state"] = snap["state"]!.DeepClone(),
            ["info"] = new JsonObject { ["built"] = _built!.DeepClone() },
        };
    }

    /// fingerprint(): hash of the built spec plus the enemies and deck the game actually made.
    static string Fingerprint()
    {
        var sb = new StringBuilder(_fingerprintSeed);
        var me = Me();
        var cs = CombatManager.Instance.DebugOnlyGetState();
        if (cs != null)
            foreach (var e in cs.Enemies) sb.Append('|').Append(e.Monster?.Id.Entry).Append(':').Append(e.MaxHp);
        if (me != null)
            foreach (var c in me.Deck.Cards) sb.Append('|').Append(c.Id.Entry).Append('+').Append(c.CurrentUpgradeLevel);
        var hash = SHA256.HashData(Encoding.UTF8.GetBytes(sb.ToString()));
        return Convert.ToHexString(hash).ToLowerInvariant()[..16];
    }

    // ---- observation ----------------------------------------------------------------------

    static JsonArray Rows(int n, int width, Func<int, int[]?> row)
    {
        var rows = new JsonArray();
        for (int i = 0; i < n; i++)
        {
            var values = row(i) ?? new int[width];
            var r = new JsonArray();
            for (int k = 0; k < width; k++) r.Add(k < values.Length ? values[k] : 0);
            rows.Add(r);
        }
        return rows;
    }

    static int Clamp(int v, int lo, int hi) => Math.Max(lo, Math.Min(hi, v));

    static int[] Powers(Creature c, int i)
    {
        var visible = c.Powers.Where(p => p.IsVisible).ToList();
        if (i >= visible.Count) return new int[2];
        return new[] { Catalog.PowerIndex(visible[i].Id.Entry), Clamp(visible[i].DisplayAmount, -9999, 9999) };
    }

    static (int type, int damage, int hits) Intent(Creature enemy, ICombatState cs)
    {
        try
        {
            var intents = enemy.Monster?.NextMove?.Intents;
            if (intents == null || intents.Count == 0) return (0, 0, 0);
            var targets = cs.PlayerCreatures;
            foreach (var intent in intents)
            {
                if (intent is AttackIntent attack)
                {
                    int hits = Math.Max(1, attack.Repeats);
                    return ((int)IntentType.Attack + 1, attack.GetSingleDamage(targets, enemy), hits);
                }
            }
            return ((int)intents[0].IntentType + 1, 0, 0);
        }
        catch { return (0, 0, 0); }
    }

    /// snapshot_state(): the newest state for observe, built every frame on the game thread.
    public static JsonObject SnapshotState()
    {
        var me = Me();
        var cs = CombatManager.Instance.DebugOnlyGetState();
        var pcs = me?.PlayerCombatState;
        bool inCombat = me != null && cs != null && pcs != null && CombatManager.Instance.IsInProgress;
        int phase = _won ? 4 : _lost ? 5 : Selector.Pending ? 3 : !inCombat ? 0 : _ready ? 1 : 2;

        var hand = inCombat ? pcs!.Hand.Cards.ToList() : new List<CardModel>();
        var enemies = cs?.Enemies.ToList() ?? new List<Creature>();
        var potions = me?.PotionSlots.ToList() ?? new List<PotionModel?>();
        var choices = Selector.Options;
        if (!_resetting || _built != null)
            foreach (var e in enemies)
                SeenEnemies[e] = Math.Max(SeenEnemies.TryGetValue(e, out var m) ? m : 0, e.MaxHp);

        var state = new JsonObject
        {
            ["phase"] = phase,
            ["round"] = Clamp(cs?.RoundNumber ?? 0, 0, 999),
            ["hp"] = Clamp(me?.Creature.CurrentHp ?? 0, 0, 9999),
            ["max_hp"] = Clamp(me?.Creature.MaxHp ?? 0, 0, 9999),
            ["block"] = Clamp(me?.Creature.Block ?? 0, 0, 9999),
            ["energy"] = inCombat ? Clamp(pcs!.Energy, 0, 99) : 0,
            ["max_energy"] = inCombat ? Clamp(SafeInt(() => pcs!.MaxEnergy), 0, 99) : 0,
            ["stars"] = inCombat ? Clamp(pcs!.Stars, 0, 999) : 0,
            ["draw_count"] = inCombat ? Clamp(pcs!.DrawPile.Cards.Count, 0, 999) : 0,
            ["discard_count"] = inCombat ? Clamp(pcs!.DiscardPile.Cards.Count, 0, 999) : 0,
            ["exhaust_count"] = inCombat ? Clamp(pcs!.ExhaustPile.Cards.Count, 0, 999) : 0,
            ["hand_count"] = Clamp(hand.Count, 0, MaxHand),
            ["enemy_count"] = Clamp(enemies.Count, 0, MaxEnemies),
            // fight totals over every enemy seen so far (a dead enemy counts 0 HP, also once removed)
            ["enemy_hp"] = Clamp(SeenEnemies.Keys.Sum(e => e.IsDead ? 0 : Math.Max(0, e.CurrentHp)), 0, 99999),
            ["enemy_max_hp"] = Clamp(SeenEnemies.Values.Sum(), 0, 99999),
            // hand rows: card, energy cost (-1 = X), star cost (-1 none), upgrades, playable, target, type
            ["hand"] = Rows(MaxHand, 7, i =>
            {
                if (i >= hand.Count) return null;
                var c = hand[i];
                bool playable = phase == 1 && SafeBool(() => c.CanPlay(out _, out _));
                return new[]
                {
                    Catalog.CardIndex(c.Id.Entry),
                    c.EnergyCost.CostsX ? -1 : Clamp(SafeInt(() => c.EnergyCost.GetAmountToSpend()), 0, 99),
                    c.HasStarCostX ? 99 : c.CurrentStarCost >= 0 ? Clamp(SafeInt(() => c.GetStarCostWithModifiers()), 0, 98) : -1,
                    Clamp(c.CurrentUpgradeLevel, 0, 99),
                    playable ? 1 : 0,
                    (int)c.TargetType,
                    (int)c.Type,
                };
            }),
            // enemy rows: monster, hp, max hp, block, hittable, intent, damage per hit, hits
            ["enemies"] = Rows(MaxEnemies, 8, i =>
            {
                if (i >= enemies.Count || cs == null) return null;
                var e = enemies[i];
                var (it, dmg, hits) = Intent(e, cs);
                return new[]
                {
                    Catalog.MonsterIndex(e.Monster?.Id.Entry), Clamp(e.CurrentHp, 0, 99999), Clamp(e.MaxHp, 0, 99999),
                    Clamp(e.Block, 0, 9999), e.IsHittable ? 1 : 0, it, Clamp(dmg, 0, 9999), Clamp(hits, 0, 99),
                };
            }),
            ["player_powers"] = Rows(MaxPowers, 2, i => me == null ? null : Powers(me.Creature, i)),
            ["enemy_powers"] = EnemyPowers(enemies),
            // potion rows: potion, usable now, needs an enemy target
            ["potions"] = Rows(MaxPotions, 3, i =>
            {
                if (i >= potions.Count || potions[i] == null) return null;
                var p = potions[i]!;
                bool usable = phase == 1 && (p.Usage is PotionUsage.CombatOnly or PotionUsage.AnyTime) && !p.IsQueued && SafeBool(() => p.PassesCustomUsabilityCheck);
                return new[] { Catalog.PotionIndex(p.Id.Entry), usable ? 1 : 0, p.TargetType == TargetType.AnyEnemy ? 1 : 0 };
            }),
            ["potion_slots"] = Clamp(potions.Count, 0, MaxPotions),
            // orb rows (Defect), first to be evoked last: orb, passive value, evoke value
            ["orbs"] = Rows(MaxOrbs, 3, i =>
            {
                var orbs = inCombat ? pcs!.OrbQueue?.Orbs : null;
                if (orbs == null || i >= orbs.Count) return null;
                var o = orbs[i];
                return new[] { Catalog.OrbIndex(o.Id.Entry), Clamp(SafeInt(() => (int)o.PassiveVal), 0, 9999), Clamp(SafeInt(() => (int)o.EvokeVal), 0, 9999) };
            }),
            ["orb_slots"] = inCombat ? Clamp(SafeInt(() => pcs!.OrbQueue?.Capacity ?? 0), 0, MaxOrbs) : 0,
            // Osty, the Necrobinder's companion (0 when absent)
            ["osty_hp"] = Clamp(SafeInt(() => me?.Osty is { } osty && osty.IsAlive ? osty.CurrentHp : 0), 0, 9999),
            ["osty_max_hp"] = Clamp(SafeInt(() => me?.Osty?.MaxHp ?? 0), 0, 9999),
            // choice rows: card, upgrades, selected
            ["choice"] = Rows(MaxChoices, 3, i =>
            {
                if (i >= choices.Count) return null;
                var c = choices[i];
                return new[] { Catalog.CardIndex(c.Id.Entry), Clamp(c.CurrentUpgradeLevel, 0, 99), Selector.IsSelected(i) ? 1 : 0 };
            }),
            ["choice_count"] = Clamp(choices.Count, 0, MaxChoices),
            ["choice_min"] = Clamp(Selector.Min, 0, MaxChoices),
            ["choice_max"] = Clamp(Selector.Max, 0, MaxChoices),
            ["choice_selected"] = Clamp(Selector.SelectedCount, 0, MaxChoices),
            ["won"] = _won ? 1 : 0,
            ["lost"] = _lost ? 1 : 0,
        };
        if (_summaryAge >= 10)
        {
            _summary = Summary.Build(me, cs, phase, hand, enemies, potions, choices);
            _summaryAge = 0;
        }
        state["summary"] = _summary;
        long? applied;
        long epoch;
        lock (Lock) { applied = _applied; epoch = _epoch; }
        return new JsonObject
        {
            ["epoch"] = epoch,
            ["seq"] = applied,
            ["state"] = state,
            ["ready"] = !_resetting && _ready,
            ["info"] = new JsonObject(),
        };
    }

    static JsonArray EnemyPowers(List<Creature> enemies)
    {
        var all = new JsonArray();
        for (int e = 0; e < MaxEnemies; e++)
        {
            var creature = e < enemies.Count ? enemies[e] : null;
            all.Add(Rows(MaxPowers, 2, i => creature == null ? null : Powers(creature, i)));
        }
        return all;
    }

    static int SafeInt(Func<int> f) { try { return f(); } catch { return 0; } }
    static bool SafeBool(Func<bool> f) { try { return f(); } catch { return false; } }
}
