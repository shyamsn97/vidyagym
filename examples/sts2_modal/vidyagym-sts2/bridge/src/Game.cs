using System;
using System.Collections.Generic;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Godot;
using MegaCrit.Sts2.Core.Assets;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Context;
using MegaCrit.Sts2.Core.Debug;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Orbs;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Potions;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.MonsterMoves.Intents;
using MegaCrit.Sts2.Core.MonsterMoves.MonsterMoveStateMachine;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Saves;
using MegaCrit.Sts2.Core.TestSupport;
using MegaCrit.Sts2.Core.Unlocks;

namespace VidyagymSts2;

public static class Game
{
	public const int MaxHand = 10;

	public const int MaxEnemies = 6;

	public const int MaxPowers = 12;

	public const int MaxPotions = 5;

	public const int MaxChoices = 40;

	public const int MaxOrbs = 10;

	private const int Noop = 0;

	private const int Play = 1;

	private const int EndTurn = 2;

	private const int Potion = 3;

	private const int Choose = 4;

	private const int Confirm = 5;

	private const int Skip = 6;

	private const int StableFrames = 8;

	private const int MinFramesAfterAction = 3;

	private const int ActionTimeoutFrames = 900;

	private const int EndFrames = 20;

	public static string GameVersion = "unknown";

	private static readonly object Lock = new object();

	private static (long seq, JsonObject action)? _pending;

	private static long? _applied;

	private static long _epoch;

	private static readonly List<(long seq, string kind, long tick, JsonObject payload, double at)> Events = new List<(long, string, long, JsonObject, double)>();

	private static long _eventSeq;

	private static bool _resetting;

	private static TaskCompletionSource<JsonObject>? _resetDone;

	private static JsonObject? _built;

	private static string _fingerprintSeed = "";

	private static int _resetWaitFrames;

	private static int _framesSinceAction = 1000;

	private static int _stableStreak;

	private static Func<bool>? _expect;

	private static int _expectFrames;

	private static bool _won;

	private static bool _lost;

	private static int _endFrames;

	private static bool _ready;

	private static string _summary = "";

	private static int _summaryAge = 1000;

	private static IDisposable? _selectorScope;

	private static readonly Dictionary<Creature, int> SeenEnemies = new Dictionary<Creature, int>(ReferenceEqualityComparer.Instance);

	public static readonly AgentSelector Selector = new AgentSelector();

	public static void Init()
	{
		try
		{
			ReleaseInfo releaseInfo = ReleaseInfoManager.Instance.ReleaseInfo;
			GameVersion = ((releaseInfo != null) ? releaseInfo.Version : null) ?? "unknown";
		}
		catch
		{
		}
		CombatManager.Instance.CombatWon += delegate
		{
			if (!_resetting && !_won)
			{
				_won = true;
				Event("combat_won", new JsonObject());
			}
		};
		CombatManager.Instance.TurnStarted += delegate(CombatState state)
		{
			//IL_000a: Unknown result type (might be due to invalid IL or missing references)
			//IL_0010: Invalid comparison between Unknown and I4
			if (_resetting)
			{
				return;
			}
			try
			{
				if ((int)state.CurrentSide == 1)
				{
					Event("turn_started", new JsonObject { ["round"] = state.RoundNumber });
				}
			}
			catch
			{
			}
		};
	}

	public static void Act(long seq, JsonObject action)
	{
		lock (Lock)
		{
			_pending = (seq, action);
		}
	}

	public static void ReleaseInputs()
	{
		lock (Lock)
		{
			_pending = null;
		}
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

	private static void ApplyPending()
	{
		(long, JsonObject)? pending;
		lock (Lock)
		{
			pending = _pending;
			_pending = null;
		}
		if (pending.HasValue)
		{
			var (value, a) = pending.Value;
			try
			{
				Apply(a);
			}
			catch (Exception ex)
			{
				Invalid(ex.Message);
			}
			lock (Lock)
			{
				_applied = value;
			}
			_framesSinceAction = 0;
			_stableStreak = 0;
			_ready = false;
			_summaryAge = 1000;
		}
	}

	private static int Int(JsonObject a, string key)
	{
		JsonNode jsonNode = a[key];
		if (jsonNode == null)
		{
			return 0;
		}
		try
		{
			return jsonNode.GetValue<int>();
		}
		catch
		{
			return (int)jsonNode.GetValue<double>();
		}
	}

	private static void Invalid(string reason)
	{
		_expect = null;
		Event("invalid_action", new JsonObject { ["reason"] = reason });
	}

	private static void Apply(JsonObject a)
	{
		//IL_01f9: Unknown result type (might be due to invalid IL or missing references)
		//IL_01ff: Invalid comparison between Unknown and I4
		//IL_0271: Unknown result type (might be due to invalid IL or missing references)
		//IL_0277: Invalid comparison between Unknown and I4
		//IL_0497: Unknown result type (might be due to invalid IL or missing references)
		//IL_049c: Unknown result type (might be due to invalid IL or missing references)
		//IL_049e: Unknown result type (might be due to invalid IL or missing references)
		//IL_04a1: Unknown result type (might be due to invalid IL or missing references)
		//IL_04a3: Invalid comparison between Unknown and I4
		//IL_02dc: Unknown result type (might be due to invalid IL or missing references)
		//IL_050b: Unknown result type (might be due to invalid IL or missing references)
		//IL_0511: Invalid comparison between Unknown and I4
		//IL_0583: Unknown result type (might be due to invalid IL or missing references)
		//IL_0588: Unknown result type (might be due to invalid IL or missing references)
		//IL_058a: Unknown result type (might be due to invalid IL or missing references)
		//IL_058d: Invalid comparison between Unknown and I4
		//IL_058f: Unknown result type (might be due to invalid IL or missing references)
		//IL_0592: Unknown result type (might be due to invalid IL or missing references)
		//IL_0594: Invalid comparison between Unknown and I4
		int num = Int(a, "kind");
		int num2 = Int(a, "index");
		int num3 = Int(a, "target");
		_expect = null;
		if (num == 0)
		{
			return;
		}
		Player me = Me();
		if (me == null || !CombatManager.Instance.IsInProgress)
		{
			Invalid("not in combat");
			return;
		}
		if (_won || _lost)
		{
			Invalid("combat is over");
			return;
		}
		if (Selector.Pending)
		{
			switch (num)
			{
			case 4:
				Selector.Choose(num2);
				break;
			case 5:
				Selector.Confirm();
				break;
			case 6:
				Selector.Skip();
				break;
			default:
				Invalid("a card choice is open: choose, confirm or skip");
				return;
			}
			Event("choice_answered", new JsonObject
			{
				["kind"] = num,
				["index"] = num2
			});
			int token = Selector.Token;
			_expect = () => !Selector.Pending || Selector.Token != token;
			return;
		}
		if (!PlayPhase(me))
		{
			Invalid("not the player's turn");
			return;
		}
		PlayerCombatState pcs = me.PlayerCombatState;
		CombatState val = CombatManager.Instance.DebugOnlyGetState();
		bool flag;
		switch (num)
		{
		case 1:
		{
			IReadOnlyList<CardModel> cards = pcs.Hand.Cards;
			if (num2 < 0 || num2 >= cards.Count)
			{
				Invalid($"no card at hand index {num2}");
				return;
			}
			CardModel card = cards[num2];
			Creature val3 = null;
			if ((int)card.TargetType == 2)
			{
				IReadOnlyList<Creature> enemies2 = val.Enemies;
				if (num3 < 0 || num3 >= enemies2.Count || !enemies2[num3].IsHittable)
				{
					Invalid($"enemy {num3} cannot be targeted");
					return;
				}
				val3 = enemies2[num3];
			}
			else if ((int)card.TargetType == 6)
			{
				Invalid(((AbstractModel)card).Id.Entry + " needs another player to target");
				return;
			}
			UnplayableReason value = default(UnplayableReason);
			AbstractModel val4 = default(AbstractModel);
			if (!card.CanPlay(out value, out val4))
			{
				Invalid($"{((AbstractModel)card).Id.Entry} cannot be played: {value}");
				return;
			}
			if (!card.TryManualPlay(val3))
			{
				Invalid(((AbstractModel)card).Id.Entry + " cannot be played on that target");
				return;
			}
			Event("card_played", new JsonObject
			{
				["card"] = ((AbstractModel)card).Id.Entry,
				["target"] = ((val3 == null) ? (-1) : num3)
			});
			_expect = () => !pcs.Hand.Cards.Contains(card);
			return;
		}
		case 2:
		{
			int turn = pcs.TurnNumber;
			PlayerCmd.EndTurn(me, false, (Func<Task>)null);
			Event("turn_ended", new JsonObject { ["turn"] = turn });
			_expect = () => me.PlayerCombatState == null || me.PlayerCombatState.TurnNumber != turn;
			return;
		}
		case 3:
		{
			IReadOnlyList<PotionModel> potionSlots = me.PotionSlots;
			if (num2 < 0 || num2 >= potionSlots.Count || potionSlots[num2] == null)
			{
				Invalid($"no potion in slot {num2}");
				return;
			}
			PotionModel potion = potionSlots[num2];
			if (potion.IsQueued)
			{
				Invalid("potion already queued");
				return;
			}
			PotionUsage usage = potion.Usage;
			if ((uint)((int)usage - 1) > 1u)
			{
				Invalid(((AbstractModel)potion).Id.Entry + " cannot be used by hand");
				return;
			}
			if (!potion.PassesCustomUsabilityCheck)
			{
				Invalid(((AbstractModel)potion).Id.Entry + " cannot be used now");
				return;
			}
			Creature val2 = null;
			if ((int)potion.TargetType == 2)
			{
				IReadOnlyList<Creature> enemies = val.Enemies;
				if (num3 < 0 || num3 >= enemies.Count || !enemies[num3].IsHittable)
				{
					Invalid($"enemy {num3} cannot be targeted");
					return;
				}
				val2 = enemies[num3];
			}
			else
			{
				TargetType targetType = potion.TargetType;
				if (((int)targetType == 1 || (uint)((int)targetType - 5) <= 1u) ? true : false)
				{
					val2 = me.Creature;
				}
			}
			potion.EnqueueManualUse(val2);
			Event("potion_used", new JsonObject
			{
				["potion"] = ((AbstractModel)potion).Id.Entry,
				["target"] = ((val2 == null || val2 == me.Creature) ? (-1) : num3)
			});
			_expect = () => !me.PotionSlots.Contains(potion);
			return;
		}
		case 4:
		case 5:
		case 6:
			flag = true;
			break;
		default:
			flag = false;
			break;
		}
		Invalid(flag ? "no card choice is open" : $"unknown action kind {num}");
	}

	private static Player? Me()
	{
		try
		{
			RunState val = RunManager.Instance.DebugOnlyGetState();
			return (val == null) ? null : LocalContext.GetMe((IPlayerCollection)(object)val);
		}
		catch
		{
			return null;
		}
	}

	private static bool PlayPhase(Player me)
	{
		//IL_001b: Unknown result type (might be due to invalid IL or missing references)
		//IL_0021: Invalid comparison between Unknown and I4
		//IL_002f: Unknown result type (might be due to invalid IL or missing references)
		//IL_0035: Invalid comparison between Unknown and I4
		CombatState val = CombatManager.Instance.DebugOnlyGetState();
		if (CombatManager.Instance.IsInProgress && val != null && (int)val.CurrentSide == 1)
		{
			PlayerCombatState playerCombatState = me.PlayerCombatState;
			if (playerCombatState == null)
			{
				return false;
			}
			return (int)playerCombatState.Phase == 3;
		}
		return false;
	}

	private static bool Idle(Player? me)
	{
		//IL_005b: Unknown result type (might be due to invalid IL or missing references)
		//IL_0061: Invalid comparison between Unknown and I4
		if (me == null || !PlayPhase(me))
		{
			return false;
		}
		if (CombatManager.Instance.PlayerActionsDisabled || CombatManager.Instance.IsOverOrEnding)
		{
			return false;
		}
		RunManager instance = RunManager.Instance;
		if (instance.ActionExecutor.IsRunning || !instance.ActionQueueSet.IsEmpty)
		{
			return false;
		}
		NPlayerHand instance2 = NPlayerHand.Instance;
		if (instance2 != null && (instance2.InCardPlay || (int)instance2.CurrentMode != 1))
		{
			return false;
		}
		return true;
	}

	private static void UpdateReadiness()
	{
		_framesSinceAction++;
		_summaryAge++;
		Player val = Me();
		if (!_lost && val != null && _built != null && val.Creature.IsDead)
		{
			_lost = true;
			Event("combat_lost", new JsonObject());
		}
		if (_expect != null)
		{
			bool flag;
			try
			{
				flag = _expect();
			}
			catch
			{
				flag = true;
			}
			if (flag || Selector.Pending || _won || _lost)
			{
				_expect = null;
			}
			else if (++_expectFrames > 900)
			{
				_expect = null;
				Event("action_timeout", new JsonObject());
			}
		}
		else
		{
			_expectFrames = 0;
		}
		bool ready = _ready;
		if (_won || _lost)
		{
			_endFrames++;
			_ready = _endFrames >= 20 && _framesSinceAction >= 3;
		}
		else if (Selector.Pending)
		{
			_stableStreak = 0;
			_ready = _framesSinceAction >= 3 && _expect == null;
		}
		else
		{
			_stableStreak = (Idle(val) ? (_stableStreak + 1) : 0);
			_ready = _expect == null && _framesSinceAction >= 3 && _stableStreak >= 8;
		}
		if (_ready && !ready)
		{
			_summaryAge = 1000;
		}
	}

	public static void Event(string kind, JsonObject payload)
	{
		lock (Lock)
		{
			Events.Add((_eventSeq++, kind, (long)Engine.GetProcessFrames(), payload, Bridge.NowMs));
		}
	}

	public static JsonArray DrainEvents(double nowMs)
	{
		JsonArray jsonArray = new JsonArray();
		lock (Lock)
		{
			foreach (var (num, text, num2, jsonObject, num3) in Events)
			{
				jsonArray.Add(new JsonObject
				{
					["seq"] = num,
					["kind"] = text,
					["tick"] = num2,
					["age_ms"] = Math.Round(Math.Max(0.0, nowMs - num3), 2),
					["payload"] = jsonObject.DeepClone()
				});
			}
			Events.Clear();
			return jsonArray;
		}
	}

	public static Task<JsonObject> Reset(long? seed, JsonObject options)
	{
		if (_resetting)
		{
			throw new Exception("a reset is already running");
		}
		ReleaseInputs();
		Spec spec = Spec.Parse(options);
		_resetting = true;
		_resetDone = new TaskCompletionSource<JsonObject>();
		_built = null;
		_won = (_lost = false);
		_endFrames = 0;
		_expect = null;
		_ready = false;
		Selector.Abandon();
		SeenEnemies.Clear();
		TaskCompletionSource<JsonObject> done = _resetDone;
		BuildFight(spec).ContinueWith(delegate(Task t)
		{
			if (t.IsFaulted)
			{
				_resetting = false;
				done.TrySetException(t.Exception.InnerException ?? t.Exception);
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

	private static async Task BuildFight(Spec spec)
	{
		RunManager rm = RunManager.Instance;
		_selectorScope?.Dispose();
		_selectorScope = null;
		if (rm.DebugOnlyGetState() != null)
		{
			rm.CleanUp(true);
		}
		NModalContainer instance = NModalContainer.Instance;
		if (instance != null)
		{
			instance.Clear();
		}
		SaveManager.Instance.PrefsSave.FastMode = spec.FastMode;
		SaveManager.Instance.Progress.EnableFtues = false;
		Player val = Player.CreateForNewRun(spec.Character, UnlockState.all, 1uL);
		val.Deck.Clear(true);
		foreach (var item in spec.Deck)
		{
			CardModel val2 = item.card.ToMutable();
			val2.FloorAddedToDeck = 1;
			val.Deck.AddInternal(val2, -1, true);
		}
		foreach (RelicModel item2 in val.Relics.ToList())
		{
			val.RemoveRelicInternal(item2, true);
		}
		foreach (RelicModel relic in spec.Relics)
		{
			RelicModel val3 = relic.ToMutable();
			val3.FloorAddedToDeck = 1;
			val.AddRelicInternal(val3, -1, true);
		}
		if (spec.PotionSlots > val.MaxPotionCount)
		{
			val.AddToMaxPotionCount(spec.PotionSlots - val.MaxPotionCount);
		}
		else if (spec.PotionSlots < val.MaxPotionCount)
		{
			val.SubtractFromMaxPotionCount(val.MaxPotionCount - spec.PotionSlots);
		}
		foreach (PotionModel potion in spec.Potions)
		{
			val.AddPotionInternal(potion.ToMutable(), -1, true);
		}
		List<ActModel> list = ActModel.GetDefaultList().ToList();
		list[spec.Act.Index] = spec.Act;
		RunState state = RunState.CreateForNewRun((IReadOnlyList<Player>)new List<Player> { val }, (IReadOnlyList<ActModel>)list.Select((ActModel a) => a.ToMutable()).ToList(), (IReadOnlyList<ModifierModel>)Array.Empty<ModifierModel>(), (GameMode)1, false, spec.Ascension, spec.RunSeed);
		int num = 0;
		foreach (CardModel item3 in val.Deck.Cards.ToList())
		{
			if (num < spec.Deck.Count)
			{
				for (int num2 = 0; num2 < spec.Deck[num].upgrades; num2++)
				{
					item3.UpgradeInternal(true);
					item3.FinalizeUpgradeInternal();
				}
				num++;
				continue;
			}
			break;
		}
		rm.SetUpNewSingleplayer(state, false, (DateTimeOffset?)null);
		val.Creature.SetMaxHpInternal((decimal)spec.MaxHp);
		val.Creature.SetCurrentHpInternal((decimal)spec.Hp);
		_selectorScope = rm.CardSelectorStack.UseLocalSelector((ICardSelector)(object)Selector);
		await PreloadManager.LoadRunAssets(state.Players.Select((Player p) => p.Character));
		await rm.FinalizeStartingRelics();
		rm.Launch();
		NGame.Instance.RootSceneContainer.SetCurrentScene((Control)(object)NRun.Create(state));
		await rm.SetActInternal(spec.Act.Index);
		rm.RunLocationTargetedBuffer.OnLocationChanged(state.RunLocation);
		rm.MapSelectionSynchronizer.OnLocationChanged(state.MapLocation);
		EncounterModel val4 = spec.Encounter.ToMutable();
		val4.DebugSetRng(spec.EncounterSeed);
		await rm.EnterRoomDebug(spec.Encounter.RoomType, (MapPointType)0, (AbstractModel)(object)val4, false);
	}

	private static void ResetTick()
	{
		if (_built != null)
		{
			_resetWaitFrames++;
			_stableStreak = (Idle(Me()) ? (_stableStreak + 1) : 0);
			bool pending = Selector.Pending;
			if (_stableStreak >= 16 || (pending && _resetWaitFrames > 8))
			{
				_resetting = false;
				_framesSinceAction = 1000;
				_ready = true;
				_summaryAge = 1000;
				_resetDone?.TrySetResult(Started());
			}
			else if (_resetWaitFrames > 5400)
			{
				_resetting = false;
				_resetDone?.TrySetException(new Exception("the fight did not reach an idle player turn"));
			}
		}
	}

	private static JsonObject Started()
	{
		lock (Lock)
		{
			_epoch++;
			_applied = null;
			_pending = null;
			_eventSeq = 0L;
			Events.Clear();
		}
		JsonObject jsonObject = SnapshotState();
		return new JsonObject
		{
			["epoch"] = _epoch,
			["tick"] = (long)Engine.GetProcessFrames(),
			["fingerprint"] = Fingerprint(),
			["state"] = jsonObject["state"].DeepClone(),
			["info"] = new JsonObject { ["built"] = _built.DeepClone() }
		};
	}

	private static string Fingerprint()
	{
		StringBuilder stringBuilder = new StringBuilder(_fingerprintSeed);
		Player val = Me();
		CombatState val2 = CombatManager.Instance.DebugOnlyGetState();
		if (val2 != null)
		{
			foreach (Creature enemy in val2.Enemies)
			{
				StringBuilder stringBuilder2 = stringBuilder.Append('|');
				MonsterModel monster = enemy.Monster;
				stringBuilder2.Append((monster != null) ? ((AbstractModel)monster).Id.Entry : null).Append(':').Append(enemy.MaxHp);
			}
		}
		if (val != null)
		{
			foreach (CardModel card in val.Deck.Cards)
			{
				stringBuilder.Append('|').Append(((AbstractModel)card).Id.Entry).Append('+')
					.Append(card.CurrentUpgradeLevel);
			}
		}
		return Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(stringBuilder.ToString()))).ToLowerInvariant().Substring(0, 16);
	}

	private static JsonArray Rows(int n, int width, Func<int, int[]?> row)
	{
		JsonArray jsonArray = new JsonArray();
		for (int i = 0; i < n; i++)
		{
			int[] array = row(i) ?? new int[width];
			JsonArray jsonArray2 = new JsonArray();
			for (int j = 0; j < width; j++)
			{
				jsonArray2.Add((j < array.Length) ? array[j] : 0);
			}
			jsonArray.Add(jsonArray2);
		}
		return jsonArray;
	}

	private static int Clamp(int v, int lo, int hi)
	{
		return Math.Max(lo, Math.Min(hi, v));
	}

	private static int[] Powers(Creature c, int i)
	{
		List<PowerModel> list = c.Powers.Where((PowerModel p) => p.IsVisible).ToList();
		if (i >= list.Count)
		{
			return new int[2];
		}
		return new int[2]
		{
			Catalog.PowerIndex(((AbstractModel)list[i]).Id.Entry),
			Clamp(list[i].DisplayAmount, -9999, 9999)
		};
	}

	private static (int type, int damage, int hits) Intent(Creature enemy, ICombatState cs)
	{
		//IL_0094: Unknown result type (might be due to invalid IL or missing references)
		//IL_009a: Unknown result type (might be due to invalid IL or missing references)
		//IL_00a2: Expected I4, but got Unknown
		try
		{
			MonsterModel monster = enemy.Monster;
			object obj;
			if (monster == null)
			{
				obj = null;
			}
			else
			{
				MoveState nextMove = monster.NextMove;
				obj = ((nextMove != null) ? nextMove.Intents : null);
			}
			IReadOnlyList<AbstractIntent> readOnlyList = (IReadOnlyList<AbstractIntent>)obj;
			if (readOnlyList == null || readOnlyList.Count == 0)
			{
				return (type: 0, damage: 0, hits: 0);
			}
			IReadOnlyList<Creature> playerCreatures = cs.PlayerCreatures;
			foreach (AbstractIntent item2 in readOnlyList)
			{
				AttackIntent val = (AttackIntent)(object)((item2 is AttackIntent) ? item2 : null);
				if (val != null)
				{
					int item = Math.Max(1, val.Repeats);
					return (type: 1, damage: val.GetSingleDamage((IEnumerable<Creature>)playerCreatures, enemy), hits: item);
				}
			}
			return (type: (int)readOnlyList[0].IntentType + 1, damage: 0, hits: 0);
		}
		catch
		{
			return (type: 0, damage: 0, hits: 0);
		}
	}

	public static JsonObject SnapshotState()
	{
		Player me = Me();
		CombatState cs = CombatManager.Instance.DebugOnlyGetState();
		Player obj = me;
		PlayerCombatState pcs = ((obj != null) ? obj.PlayerCombatState : null);
		bool inCombat = me != null && cs != null && pcs != null && CombatManager.Instance.IsInProgress;
		int phase = (_won ? 4 : (_lost ? 5 : (Selector.Pending ? 3 : (inCombat ? (_ready ? 1 : 2) : 0))));
		List<CardModel> hand = (inCombat ? pcs.Hand.Cards.ToList() : new List<CardModel>());
		CombatState obj2 = cs;
		List<Creature> enemies = ((obj2 != null) ? obj2.Enemies.ToList() : null) ?? new List<Creature>();
		Player obj3 = me;
		List<PotionModel> potions = ((obj3 != null) ? obj3.PotionSlots.ToList() : null) ?? new List<PotionModel>();
		IReadOnlyList<CardModel> choices = Selector.Options;
		if (!_resetting || _built != null)
		{
			foreach (Creature item4 in enemies)
			{
				SeenEnemies[item4] = Math.Max(SeenEnemies.TryGetValue(item4, out var value) ? value : 0, item4.MaxHp);
			}
		}
		JsonObject obj4 = new JsonObject { ["phase"] = phase };
		CombatState obj5 = cs;
		obj4["round"] = Clamp((obj5 != null) ? obj5.RoundNumber : 0, 0, 999);
		Player obj6 = me;
		obj4["hp"] = Clamp((obj6 != null) ? obj6.Creature.CurrentHp : 0, 0, 9999);
		Player obj7 = me;
		obj4["max_hp"] = Clamp((obj7 != null) ? obj7.Creature.MaxHp : 0, 0, 9999);
		Player obj8 = me;
		obj4["block"] = Clamp((obj8 != null) ? obj8.Creature.Block : 0, 0, 9999);
		obj4["energy"] = (inCombat ? Clamp(pcs.Energy, 0, 99) : 0);
		obj4["max_energy"] = (inCombat ? Clamp(SafeInt(() => pcs.MaxEnergy), 0, 99) : 0);
		obj4["stars"] = (inCombat ? Clamp(pcs.Stars, 0, 999) : 0);
		obj4["draw_count"] = (inCombat ? Clamp(pcs.DrawPile.Cards.Count, 0, 999) : 0);
		obj4["discard_count"] = (inCombat ? Clamp(pcs.DiscardPile.Cards.Count, 0, 999) : 0);
		obj4["exhaust_count"] = (inCombat ? Clamp(pcs.ExhaustPile.Cards.Count, 0, 999) : 0);
		obj4["hand_count"] = Clamp(hand.Count, 0, 10);
		obj4["enemy_count"] = Clamp(enemies.Count, 0, 6);
		obj4["enemy_hp"] = Clamp(SeenEnemies.Keys.Sum((Creature e) => (!e.IsDead) ? Math.Max(0, e.CurrentHp) : 0), 0, 99999);
		obj4["enemy_max_hp"] = Clamp(SeenEnemies.Values.Sum(), 0, 99999);
		obj4["hand"] = Rows(10, 7, delegate(int i)
		{
			//IL_00f8: Unknown result type (might be due to invalid IL or missing references)
			//IL_00fe: Expected I4, but got Unknown
			//IL_0106: Unknown result type (might be due to invalid IL or missing references)
			//IL_010c: Expected I4, but got Unknown
			if (i < hand.Count)
			{
				CardModel c = hand[i];
				UnplayableReason val = default(UnplayableReason);
				AbstractModel val2 = default(AbstractModel);
				bool flag = phase == 1 && SafeBool(() => c.CanPlay(out val, out val2));
				return new int[7]
				{
					Catalog.CardIndex(((AbstractModel)c).Id.Entry),
					c.EnergyCost.CostsX ? (-1) : Clamp(SafeInt(() => c.EnergyCost.GetAmountToSpend()), 0, 99),
					c.HasStarCostX ? 99 : ((c.CurrentStarCost >= 0) ? Clamp(SafeInt(() => c.GetStarCostWithModifiers()), 0, 98) : (-1)),
					Clamp(c.CurrentUpgradeLevel, 0, 99),
					flag ? 1 : 0,
					(int)c.TargetType,
					(int)c.Type
				};
			}
			return (int[]?)null;
		});
		obj4["enemies"] = Rows(6, 8, delegate(int i)
		{
			if (i < enemies.Count && cs != null)
			{
				Creature val = enemies[i];
				(int type, int damage, int hits) tuple = Intent(val, (ICombatState)(object)cs);
				int item = tuple.type;
				int item2 = tuple.damage;
				int item3 = tuple.hits;
				int[] array = new int[8];
				MonsterModel monster = val.Monster;
				array[0] = Catalog.MonsterIndex((monster != null) ? ((AbstractModel)monster).Id.Entry : null);
				array[1] = Clamp(val.CurrentHp, 0, 99999);
				array[2] = Clamp(val.MaxHp, 0, 99999);
				array[3] = Clamp(val.Block, 0, 9999);
				array[4] = (val.IsHittable ? 1 : 0);
				array[5] = item;
				array[6] = Clamp(item2, 0, 9999);
				array[7] = Clamp(item3, 0, 99);
				return array;
			}
			return (int[]?)null;
		});
		obj4["player_powers"] = Rows(12, 2, (int i) => (me != null) ? Powers(me.Creature, i) : null);
		obj4["enemy_powers"] = EnemyPowers(enemies);
		obj4["potions"] = Rows(5, 3, delegate(int i)
		{
			//IL_0049: Unknown result type (might be due to invalid IL or missing references)
			//IL_004e: Unknown result type (might be due to invalid IL or missing references)
			//IL_004f: Unknown result type (might be due to invalid IL or missing references)
			//IL_0051: Unknown result type (might be due to invalid IL or missing references)
			//IL_0053: Invalid comparison between Unknown and I4
			//IL_00b2: Unknown result type (might be due to invalid IL or missing references)
			//IL_00b8: Invalid comparison between Unknown and I4
			if (i < potions.Count && potions[i] != null)
			{
				PotionModel p = potions[i];
				bool flag = phase == 1;
				if (flag)
				{
					PotionUsage usage = p.Usage;
					bool flag2 = (uint)((int)usage - 1) <= 1u;
					flag = flag2;
				}
				bool flag3 = flag && !p.IsQueued && SafeBool(() => p.PassesCustomUsabilityCheck);
				return new int[3]
				{
					Catalog.PotionIndex(((AbstractModel)p).Id.Entry),
					flag3 ? 1 : 0,
					((int)p.TargetType == 2) ? 1 : 0
				};
			}
			return (int[]?)null;
		});
		obj4["potion_slots"] = Clamp(potions.Count, 0, 5);
		obj4["orbs"] = Rows(10, 3, delegate(int i)
		{
			object obj9;
			if (!inCombat)
			{
				obj9 = null;
			}
			else
			{
				OrbQueue orbQueue = pcs.OrbQueue;
				obj9 = ((orbQueue != null) ? orbQueue.Orbs : null);
			}
			IReadOnlyList<OrbModel> readOnlyList = (IReadOnlyList<OrbModel>)obj9;
			if (readOnlyList != null && i < readOnlyList.Count)
			{
				OrbModel o = readOnlyList[i];
				return new int[3]
				{
					Catalog.OrbIndex(((AbstractModel)o).Id.Entry),
					Clamp(SafeInt(() => (int)o.PassiveVal), 0, 9999),
					Clamp(SafeInt(() => (int)o.EvokeVal), 0, 9999)
				};
			}
			return (int[]?)null;
		});
		obj4["orb_slots"] = (inCombat ? Clamp(SafeInt(delegate
		{
			OrbQueue orbQueue = pcs.OrbQueue;
			return (orbQueue != null) ? orbQueue.Capacity : 0;
		}), 0, 10) : 0);
		obj4["osty_hp"] = Clamp(SafeInt(delegate
		{
			Player obj9 = me;
			Creature val = ((obj9 != null) ? obj9.Osty : null);
			return (val != null && val.IsAlive) ? val.CurrentHp : 0;
		}), 0, 9999);
		obj4["osty_max_hp"] = Clamp(SafeInt(delegate
		{
			Player obj9 = me;
			int? obj10;
			if (obj9 == null)
			{
				obj10 = null;
			}
			else
			{
				Creature osty = obj9.Osty;
				obj10 = ((osty != null) ? new int?(osty.MaxHp) : ((int?)null));
			}
			int? num = obj10;
			return num.GetValueOrDefault();
		}), 0, 9999);
		obj4["choice"] = Rows(40, 3, delegate(int i)
		{
			if (i < choices.Count)
			{
				CardModel val = choices[i];
				return new int[3]
				{
					Catalog.CardIndex(((AbstractModel)val).Id.Entry),
					Clamp(val.CurrentUpgradeLevel, 0, 99),
					Selector.IsSelected(i) ? 1 : 0
				};
			}
			return (int[]?)null;
		});
		obj4["choice_count"] = Clamp(choices.Count, 0, 40);
		obj4["choice_min"] = Clamp(Selector.Min, 0, 40);
		obj4["choice_max"] = Clamp(Selector.Max, 0, 40);
		obj4["choice_selected"] = Clamp(Selector.SelectedCount, 0, 40);
		obj4["won"] = (_won ? 1 : 0);
		obj4["lost"] = (_lost ? 1 : 0);
		JsonObject jsonObject = obj4;
		if (_summaryAge >= 10)
		{
			_summary = Summary.Build(me, (ICombatState?)(object)cs, phase, hand, enemies, potions, choices);
			_summaryAge = 0;
		}
		jsonObject["summary"] = _summary;
		long? applied;
		long epoch;
		lock (Lock)
		{
			applied = _applied;
			epoch = _epoch;
		}
		return new JsonObject
		{
			["epoch"] = epoch,
			["seq"] = applied,
			["state"] = jsonObject,
			["ready"] = !_resetting && _ready,
			["info"] = new JsonObject()
		};
	}

	private static JsonArray EnemyPowers(List<Creature> enemies)
	{
		JsonArray jsonArray = new JsonArray();
		for (int i = 0; i < 6; i++)
		{
			Creature creature = ((i < enemies.Count) ? enemies[i] : null);
			jsonArray.Add(Rows(12, 2, (int i2) => (creature != null) ? Powers(creature, i2) : null));
		}
		return jsonArray;
	}

	private static int SafeInt(Func<int> f)
	{
		try
		{
			return f();
		}
		catch
		{
			return 0;
		}
	}

	private static bool SafeBool(Func<bool> f)
	{
		try
		{
			return f();
		}
		catch
		{
			return false;
		}
	}
}
