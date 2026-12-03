using System;
using System.Collections;
using System.Collections.Generic;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using HarmonyLib;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using Unity.Mathematics;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.SceneManagement;
using VampireSurvivors;
using VampireSurvivors.Data;
using VampireSurvivors.Data.Stage;
using VampireSurvivors.App.Objects;
using VampireSurvivors.Framework;
using VampireSurvivors.Objects;
using VampireSurvivors.Objects.Characters;
using VampireSurvivors.Objects.Pickups;
using VampireSurvivors.Signals;
using VampireSurvivors.UI;
using VSCharacter = VampireSurvivors.Objects.Characters.CharacterController;

namespace VidyagymVS
{
    /// <summary>What a reset builds; every field arrives in the reset options from tasks.py.</summary>
    public class RunSpec
    {
        public StageType Stage;
        public CharacterType Character;
        public bool Hyper, Hurry, Inverse, LimitBreak, RandomEvents, RandomLevels, Arcanas, Powerups, GoldenEggs;
        public string Levelup = "agent";   // agent | first | random
        public int Enemies = 16, Gems = 8;

        static readonly HashSet<string> Known = new HashSet<string>
        {
            "stage", "character", "hyper", "hurry", "inverse", "limit_break", "random_events",
            "random_levels", "arcanas", "powerups", "golden_eggs", "levelup", "enemies", "gems",
        };

        public static RunSpec Parse(JObject o)
        {
            foreach (var p in o.Properties())
                if (!Known.Contains(p.Name)) throw new ArgumentException($"unknown reset option '{p.Name}'");
            var spec = new RunSpec
            {
                Stage = ParseEnum<StageType>(Require(o, "stage"), "stage"),
                Character = ParseEnum<CharacterType>(Require(o, "character"), "character"),
                Hyper = Flag(o, "hyper"),
                Hurry = Flag(o, "hurry"),
                Inverse = Flag(o, "inverse"),
                LimitBreak = Flag(o, "limit_break"),
                RandomEvents = Flag(o, "random_events"),
                RandomLevels = Flag(o, "random_levels"),
                Arcanas = Flag(o, "arcanas"),
                Powerups = Flag(o, "powerups"),
                GoldenEggs = Flag(o, "golden_eggs"),
                Levelup = Require(o, "levelup"),
                Enemies = (int)Require<long>(o, "enemies"),
                Gems = (int)Require<long>(o, "gems"),
            };
            if (spec.Levelup != "agent" && spec.Levelup != "first" && spec.Levelup != "random")
                throw new ArgumentException($"levelup must be agent, first or random, not '{spec.Levelup}'");
            return spec;
        }

        static string Require(JObject o, string key) => Require<string>(o, key);

        static T Require<T>(JObject o, string key)
        {
            JToken token = o[key];
            if (token == null || token.Type == JTokenType.Null) throw new ArgumentException($"missing reset option '{key}'");
            return token.ToObject<T>();
        }

        static bool Flag(JObject o, string key) => Require<bool>(o, key);

        static T ParseEnum<T>(string value, string what) where T : struct
        {
            if (Enum.TryParse(value.Trim(), true, out T parsed) && Enum.IsDefined(typeof(T), parsed)) return parsed;
            throw new ArgumentException($"unknown {what} '{value}'");
        }

        public JObject Built() => new JObject
        {
            ["stage"] = Stage.ToString(),
            ["character"] = Character.ToString(),
            ["hyper"] = Hyper,
            ["hurry"] = Hurry,
            ["inverse"] = Inverse,
            ["limit_break"] = LimitBreak,
            ["random_events"] = RandomEvents,
            ["random_levels"] = RandomLevels,
            ["arcanas"] = Arcanas,
            ["powerups"] = Powerups,
            ["golden_eggs"] = GoldenEggs,
            ["levelup"] = Levelup,
            ["enemies"] = Enemies,
            ["gems"] = Gems,
        };
    }

    /// <summary>Everything that runs on the game thread: boot, reset, held input, menus, events,
    /// and the state snapshot.</summary>
    public static class Game
    {
        // Held input, written by apply_pending, read by the movement patch.
        public static volatile bool Controlling;
        public static Vector2 HeldDirection;
        static int _heldPick;
        static long? _appliedSeq;    // applied this episode; published with the next snapshot

        static RunSpec _spec = new RunSpec { Stage = StageType.FOREST, Character = CharacterType.ANTONIO };
        static System.Random _pickRng = new System.Random(0);
        static bool _episode;        // a reset finished and the run is live
        static Coroutine _resetRoutine;
        static Action<JObject> _resetDone;
        static int _gameplayLoads;

        // Menu driver state.
        static GameStateMachine _gsm;
        static string _gameState = "";
        static float _gameStateSince;
        static string _appState = "";
        static float _appStateSince;
        static bool _picked, _offered;
        static float _lastMenuPoke;
        static readonly HashSet<string> _logged = new HashSet<string>();

        // Event tracking.
        static int _lastLevel;
        static float _lastHp;
        static bool _lastDead;
        static bool _timeLimitReached;
        static bool _diedReported;
        static float _lastWindowFix = -100f;

        static Game()
        {
            SceneManager.sceneLoaded += (scene, mode) =>
            {
                _gsm = null;
                if (scene.name == "Gameplay") _gameplayLoads++;
                Plugin.Log($"scene loaded: {scene.name} ({mode})");
            };
        }

        public static void LogOnce(string key, string message)
        {
            if (_logged.Add(key)) Plugin.Log(message);
        }

        public static string Where()
        {
            string scene = SceneManager.GetActiveScene().name;
            return InGameplay() ? $"{scene} {_gameState} t={GM.Core.SurvivedSeconds:0}" : $"{scene} {_appState}";
        }

        public static void ReleaseHeld()
        {
            HeldDirection = Vector2.zero;
            _heldPick = 0;
        }

        // ---------------------------------------------------------------- per frame

        public static void Update()
        {
            KeepWindowed();
            DriveBoot();
            ApplyPending();
            if (InGameplay())
            {
                DriveMenus();
                TrackEvents();
            }
        }

        /// <summary>apply_pending(): move the newest action to held and record its seq.</summary>
        static void ApplyPending()
        {
            JObject action;
            long seq;
            lock (Server.Lock)
            {
                if (!Server.PendingSeq.HasValue) return;
                seq = Server.PendingSeq.Value;
                action = Server.PendingAction;
                Server.PendingSeq = null;
                Server.PendingAction = null;
            }
            int Key(string k) => action?[k] != null ? (int)action[k] : 0;
            int pick = Key("pick");
            // Like the arrow keys: opposite keys cancel; the game normalises diagonals.
            HeldDirection = new Vector2(Key("right") - Key("left"), Key("up") - Key("down"));
            _heldPick = pick;
            _appliedSeq = seq;
        }

        /// <summary>The game applies its saved (default: fullscreen) resolution at boot; switch it back
        /// to the launch size, in memory only. Changing the resolution stalls a frame, so only do it
        /// when the game is actually fullscreen.</summary>
        static void KeepWindowed()
        {
            if (Time.unscaledTime - _lastWindowFix < 2f) return;
            FullScreenMode mode = Screen.fullScreenMode;
            bool first = _lastWindowFix < 0f;
            if (!first && (mode == FullScreenMode.Windowed || mode == FullScreenMode.MaximizedWindow)) return;
            _lastWindowFix = Time.unscaledTime;
            Screen.SetResolution(Plugin.WindowWidth, Plugin.WindowHeight, FullScreenMode.Windowed);
            if (Plugin.Mute) AudioListener.volume = 0f;
            Plugin.Log($"window set to {Plugin.WindowWidth}x{Plugin.WindowHeight} windowed (was {mode} {Screen.width}x{Screen.height})");
        }

        /// <summary>Walk the title screens (warning, intro, landing) to the main menu.</summary>
        static void DriveBoot()
        {
            AppStateMachine app = AppStateMachine.Instance;
            if (app == null || app.CurrentState == null) return;
            string name = app.CurrentState.GetType().Name;
            if (name != _appState)
            {
                _appState = name;
                _appStateSince = Time.unscaledTime;
                Plugin.Log("app state: " + name);
            }
            float t = Time.unscaledTime - _appStateSince;
            if (t < 0.5f || Time.unscaledTime - _lastMenuPoke < 1f) return;
            switch (name)
            {
                case "AppWarningState":
                    _lastMenuPoke = Time.unscaledTime;
                    app.SignalBus.Fire<UISignals.WarningShownSignal>();
                    break;
                case "AppStartState":
                    _lastMenuPoke = Time.unscaledTime;
                    app.SignalBus.Fire<UISignals.IntroAnimCompletedSignal>();
                    break;
                case "AppLandingPageState":
                    _lastMenuPoke = Time.unscaledTime;
                    app.SignalBus.Fire<UISignals.LandingScreenCompletedSignal>();
                    break;
            }
        }

        static bool InMainMenu()
        {
            AppStateMachine app = AppStateMachine.Instance;
            return app != null && app.CurrentState != null && app.CurrentState.GetType().Name == "AppMainMenuState"
                && SceneManager.GetActiveScene().name == "MainMenu";
        }

        static bool InGameplay() => GM.Core != null && SceneManager.GetActiveScene().name == "Gameplay";

        static GameStateMachine StateMachine()
        {
            if (_gsm == null) _gsm = UnityEngine.Object.FindObjectOfType<GameStateMachine>();
            return _gsm;
        }

        static string GameStateName()
        {
            GameStateMachine gsm = StateMachine();
            return gsm != null && gsm.CurrentState != null ? gsm.CurrentState.GetType().Name : "";
        }

        // ---------------------------------------------------------------- menus

        /// <summary>Menus that are not decisions are confirmed; level-ups follow the spec's policy.</summary>
        static void DriveMenus()
        {
            string name = GameStateName();
            if (name != _gameState)
            {
                _gameState = name;
                _gameStateSince = Time.unscaledTime;
                _picked = false;
                _offered = false;
                Plugin.Log("game state: " + name);
                if (_episode && name == "GameStateTreasure") Server.Emit("chest_opened");
            }
            if (!Controlling) return;
            float t = Time.unscaledTime - _gameStateSince;
            switch (name)
            {
                case "GameStatePlaying":
                case "GameStateInitializing":
                case "GameStateGameOver":
                case "GameStateRecap":
                case "GameStateInactive":
                case "":
                    return;
                case "GameStateLevelUp":
                    DriveLevelUp(t);
                    return;
                case "GameStateTreasure":
                    DriveTreasure(t);
                    return;
                case "GameStateItemFound":
                    if (t > 0.4f && Poke(1.5f))
                    {
                        var page = UnityEngine.Object.FindObjectOfType<ItemFoundPage>();
                        if (page != null) page.Receive();
                    }
                    return;
                case "GameStatePaused":
                    if (t > 0.3f && Poke(1f)) GM.Core.SignalBus.Fire<UISignals.BackButtonPressedSignal>();
                    return;
                default:
                    // Character found, arcana, merchant, weapon selection, ...: confirm what is selected.
                    if (t > 1f && Poke(1.5f))
                    {
                        LogOnce("menu:" + name, $"confirming menu {name}");
                        Submit();
                    }
                    return;
            }
        }

        static bool Poke(float every)
        {
            if (Time.unscaledTime - _lastMenuPoke < every) return false;
            _lastMenuPoke = Time.unscaledTime;
            return true;
        }

        static void Submit()
        {
            EventSystem es = EventSystem.current;
            GameObject go = es != null ? es.currentSelectedGameObject : null;
            if (go == null) return;
            ExecuteEvents.Execute(go, new BaseEventData(es), ExecuteEvents.submitHandler);
        }

        static List<LevelUpItemUI> LevelUpItems()
        {
            LevelUpPage page = GM.Core != null ? GM.Core.LevelUpPage : null;
            if (page == null || !page.isActiveAndEnabled) return new List<LevelUpItemUI>();
            return page.LevelUpItems.Where(i => i != null && i.gameObject.activeInHierarchy).ToList();
        }

        static void DriveLevelUp(float t)
        {
            if (t < 0.35f) return;
            List<LevelUpItemUI> items = LevelUpItems();
            if (!_offered && items.Count > 0)
            {
                _offered = true;
                Server.Emit("levelup_offered", new JObject { ["choices"] = ChoicesText() });
            }
            if (_picked)
            {
                if (t > 4f) _picked = false;   // the pick did not take; allow another
                return;
            }
            if (items.Count == 0)
            {
                if (t > 1.5f && Poke(1.5f))
                {
                    LogOnce("levelup-empty", "level-up with no choices: skipping");
                    GM.Core.LevelUpPage?.LevelUpSkip();
                }
                return;
            }
            int index = -1;
            if (_spec.Levelup == "first") index = 0;
            else if (_spec.Levelup == "random") index = _pickRng.Next(items.Count);
            else if (_heldPick >= 1 && _heldPick <= items.Count) index = _heldPick - 1;
            if (index < 0) return;
            string chosen = ChoiceName(items[index]);
            _picked = true;
            items[index].Select();
            Server.Emit("levelup_picked", new JObject { ["index"] = index + 1, ["choice"] = chosen });
        }

        static void DriveTreasure(float t)
        {
            var page = UnityEngine.Object.FindObjectOfType<OpenTreasurePage>();
            if (page == null || t < 0.4f || !Poke(0.5f)) return;
            var tr = Traverse.Create(page);
            GameObject open = tr.Field("OpenButton").GetValue<GameObject>();
            GameObject done = tr.Field("DoneButton").GetValue<GameObject>();
            if (done != null && done.activeInHierarchy && done.transform.localScale.x > 0.95f)
            {
                page.ClaimTreasure();
                return;
            }
            if (open != null && open.activeInHierarchy && !tr.Field("_openButtonPressed").GetValue<bool>())
            {
                page.OpenTreasure();
                return;
            }
            if (tr.Field("_isPlaying").GetValue<bool>() && !tr.Field("_isSkipped").GetValue<bool>())
                tr.Method("PerformSkip").GetValue();
        }

        static string ChoiceName(LevelUpItemUI item)
        {
            var tr = Traverse.Create(item);
            WeaponType weapon = tr.Field("_type").GetValue<WeaponType>();
            bool limitBreak = tr.Field("_isLimitBreak").GetValue<bool>();
            bool isNew = tr.Field("_isNew").GetValue<bool>();
            string name = weapon != WeaponType.VOID ? weapon.ToString() : item.ItemType.ToString();
            if (limitBreak) return name + " (limit break)";
            return isNew ? name + " (new)" : name + " (upgrade)";
        }

        static string ChoicesText()
        {
            List<LevelUpItemUI> items = LevelUpItems();
            return string.Join("; ", items.Select((item, i) => $"{i + 1}: {ChoiceName(item)}"));
        }

        // ---------------------------------------------------------------- events

        static void TrackEvents()
        {
            if (!_episode) return;
            VSCharacter player = GM.Core.Player;
            if (player == null) return;
            int level = player.Level;
            if (level > _lastLevel) Server.Emit("level_up", new JObject { ["level"] = level });
            _lastLevel = level;
            float hp = player.CurrentHp;
            if (hp < _lastHp - 1e-3f) Server.Emit("hurt", new JObject { ["amount"] = _lastHp - hp, ["hp"] = hp });
            _lastHp = hp;
            bool dead = player.IsDead;
            if (_lastDead && !dead) Server.Emit("revived");
            _lastDead = dead;
            if (!_timeLimitReached && GM.Core.SurvivedSeconds >= TimeLimit())
            {
                _timeLimitReached = true;
                Server.Emit("time_limit_reached", new JObject { ["survived_s"] = GM.Core.SurvivedSeconds });
            }
            if (!_diedReported && _gameState == "GameStateGameOver")
            {
                _diedReported = true;
                Server.Emit("died", new JObject { ["survived_s"] = GM.Core.SurvivedSeconds, ["level"] = level });
            }
        }

        static float TimeLimit()
        {
            StageModifiers mods = GM.Core != null && GM.Core.Stage != null ? GM.Core.Stage.StageMods : null;
            return mods != null && mods.TimeLimit.HasValue ? mods.TimeLimit.Value : 1800f;
        }

        // ---------------------------------------------------------------- reset

        public static void BeginReset(int? seed, JObject options, Action<JObject> done)
        {
            RunSpec spec;
            try { spec = RunSpec.Parse(options); }
            catch (Exception e)
            {
                done(new JObject { ["error"] = e.Message });
                return;
            }
            CancelReset();
            _resetDone = done;
            _resetRoutine = Runner.Instance.StartCoroutine(ResetRoutine(seed ?? 0, spec));
        }

        public static void CancelReset()
        {
            if (_resetRoutine != null && Runner.Instance != null) Runner.Instance.StartCoroutine(StopLater(_resetRoutine));
            _resetRoutine = null;
            _resetDone = null;
        }

        static IEnumerator StopLater(Coroutine c)
        {
            yield return null;
            Runner.Instance.StopCoroutine(c);
        }

        static void Finish(JObject reply)
        {
            Action<JObject> done = _resetDone;
            _resetDone = null;
            _resetRoutine = null;
            done?.Invoke(reply);
        }

        static IEnumerator ResetRoutine(int seed, RunSpec spec)
        {
            _episode = false;
            Controlling = true;
            ReleaseHeld();
            float start = Time.unscaledTime;

            // 1. Wait until the game is at the main menu or in a run.
            while (!InMainMenu() && !InGameplay())
            {
                if (Time.unscaledTime - start > 120f) { Finish(Error("the game never reached the main menu")); yield break; }
                yield return null;
            }
            bool fromGameplay = InGameplay();
            PlayerOptions options = fromGameplay ? GM.Core.PlayerOptions : AppStateMachine.Instance.Options;
            DataManager data = fromGameplay ? GM.Core.DataManager : ResolveDataManager();
            if (data != null)
            {
                if (!data.GetConvertedStages().ContainsKey(spec.Stage)) { Finish(Error($"stage {spec.Stage} is not available in this install")); yield break; }
                if (!data.GetConvertedCharacterData().ContainsKey(spec.Character)) { Finish(Error($"character {spec.Character} is not available in this install")); yield break; }
            }

            // 2. Configure the run in memory (saving is patched out, so nothing persists).
            PlayerOptionsData config = options.Config;
            config.SelectedStage = spec.Stage;
            config.SelectedCharacter = spec.Character;
            config.SelectedHyper = spec.Hyper;
            config.SelectedHurry = spec.Hurry;
            config.SelectedInverse = spec.Inverse;
            config.SelectedLimitBreak = spec.LimitBreak;
            config.SelectedRandomEvents = spec.RandomEvents;
            config.SelectedRandomLevels = spec.RandomLevels;
            config.SelectedGoldenEggs = spec.GoldenEggs;
            if (!spec.Arcanas) config.SelectedArcana = 0;
            config.DisabledPowerups = spec.Powerups
                ? new List<PowerUpType>()
                : Enum.GetValues(typeof(PowerUpType)).Cast<PowerUpType>().ToList();
            if (data != null)
            {
                List<StageData> stage = data.GetConvertedStages()[spec.Stage];
                if (stage != null && stage.Count > 0 && stage[0] != null)
                {
                    config.SelectedBGM = stage[0].BGM;
                    config.SelectedBGMMod = BgmModType.Normal;
                }
            }
            options.ClearRunData();
            _spec = spec;
            _pickRng = new System.Random(seed);
            UnityEngine.Random.InitState(seed);

            // 3. Start the run: restart the gameplay scene, or start from the main menu.
            int loads = _gameplayLoads;
            if (fromGameplay) GM.Core.RestartGameScene();
            else AppStateMachine.Instance.FireEvent("START_GAME");

            // 4. Wait for the new run to be playing.
            float playingSince = -1f;
            while (true)
            {
                if (Time.unscaledTime - start > 150f) { Finish(Error($"the run did not start (game state '{GameStateName()}')")); yield break; }
                bool ready = _gameplayLoads > loads && InGameplay() && GM.Core.IsGameRunning && GM.Core.Player != null
                    && GameStateName() == "GameStatePlaying";
                if (!ready) playingSince = -1f;
                else if (playingSince < 0f) playingSince = Time.unscaledTime;
                else if (Time.unscaledTime - playingSince > 0.5f) break;
                yield return null;
            }

            // 5. Check what was built and start the episode.
            VSCharacter player = GM.Core.Player;
            if (GM.Core.PlayerOptions.Config.SelectedStage != spec.Stage || player.CharacterType != spec.Character)
            {
                Finish(Error($"built {GM.Core.PlayerOptions.Config.SelectedStage}/{player.CharacterType}, asked for {spec.Stage}/{spec.Character}"));
                yield break;
            }
            Finish(Started(seed, spec));
        }

        static DataManager ResolveDataManager()
        {
            try
            {
                if (Zenject.ProjectContext.HasInstance)
                {
                    var dm = Zenject.ProjectContext.Instance.Container.TryResolve<DataManager>();
                    if (dm != null) return dm;
                }
                foreach (var ctx in UnityEngine.Object.FindObjectsOfType<Zenject.SceneContext>())
                {
                    var dm = ctx.Container.TryResolve<DataManager>();
                    if (dm != null) return dm;
                }
            }
            catch (Exception e) { LogOnce("dm", "could not resolve DataManager: " + e.Message); }
            return null;
        }

        static JObject Error(string message)
        {
            Plugin.Log("reset failed: " + message);
            Controlling = false;
            return new JObject { ["error"] = message };
        }

        /// <summary>started(): bump the epoch, zero seq and events, return the start state.</summary>
        static JObject Started(int seed, RunSpec spec)
        {
            VSCharacter player = GM.Core.Player;
            _lastLevel = player.Level;
            _lastHp = player.CurrentHp;
            _lastDead = player.IsDead;
            _timeLimitReached = false;
            _diedReported = false;
            _episode = true;
            _appliedSeq = null;
            int epoch = Server.NewEpoch();
            TakeSnapshot();
            JObject built = spec.Built();
            var start = new JObject
            {
                ["built"] = built,
                ["seed"] = seed,
                ["stage"] = GM.Core.PlayerOptions.Config.SelectedStage.ToString(),
                ["character"] = player.CharacterType.ToString(),
                ["starting_weapon"] = player.StartingWeaponType.ToString(),
                ["time_limit_s"] = TimeLimit(),
            };
            string fingerprint;
            using (var sha = SHA1.Create())
                fingerprint = BitConverter.ToString(sha.ComputeHash(Encoding.UTF8.GetBytes(start.ToString(Formatting.None)))).Replace("-", "").Substring(0, 16).ToLowerInvariant();
            Plugin.Log($"episode {epoch} started: {spec.Stage} / {spec.Character} seed {seed}");
            lock (Server.Lock)
            {
                return new JObject
                {
                    ["epoch"] = epoch,
                    ["tick"] = Server.Tick,
                    ["fingerprint"] = fingerprint,
                    ["state"] = Server.Snapshot.DeepClone(),
                    ["choices"] = Server.Choices,
                    ["info"] = new JObject
                    {
                        ["built"] = built,
                        ["starting_weapon"] = player.StartingWeaponType.ToString(),
                        ["time_limit_s"] = TimeLimit(),
                    },
                };
            }
        }

        // ---------------------------------------------------------------- state

        /// <summary>snapshot_state(): read the state from the game into the latest snapshot.</summary>
        public static void TakeSnapshot()
        {
            var state = new JObject();
            string choices = "";
            VSCharacter player = InGameplay() ? GM.Core.Player : null;
            int menu = 4;
            if (player != null)
            {
                string gs = GameStateName();
                menu = gs == "GameStatePlaying" ? 0
                    : gs == "GameStateLevelUp" ? 1
                    : gs == "GameStateGameOver" || gs == "GameStateRecap" || gs == "GameStateInactive" ? 3
                    : 2;
                List<LevelUpItemUI> items = menu == 1 ? LevelUpItems() : new List<LevelUpItemUI>();
                if (menu == 1) choices = ChoicesText();
                float2 p = player.position;
                LevelUpFactory lf = GM.Core.LevelUpFactory;
                float span = lf != null ? lf.XpRequiredToLevelUp - lf.PreviousXpRequiredToLevelUp : 0f;
                float xpFrac = lf != null && span > 0 ? Mathf.Clamp01((player.Xp - lf.PreviousXpRequiredToLevelUp) / span) : 0f;
                PlayerOptionsData config = GM.Core.PlayerOptions.Config;
                state["survived_s"] = GM.Core.SurvivedSeconds;
                state["time_limit_s"] = TimeLimit();
                state["hp"] = player.CurrentHp;
                state["max_hp"] = player.MaxHp();
                state["level"] = (float)player.Level;
                state["xp_frac"] = xpFrac;
                state["kills"] = (float)config.RunEnemies;
                state["gold"] = config.RunCoins;
                state["x"] = p.x;
                state["y"] = p.y;
                state["dead"] = player.IsDead || menu == 3 ? 1 : 0;
                state["menu"] = menu;
                state["num_choices"] = Math.Min(items.Count, 4);
                state["enemy_count"] = (float)CountEnemies();
                state["enemies"] = Nearest(Enemies(), p, _spec.Enemies);
                state["gems"] = Nearest(Gems(), p, _spec.Gems);
            }
            else
            {
                state = EmptyState();
                state["menu"] = menu;
            }
            lock (Server.Lock)
            {
                Server.Snapshot = state;
                Server.Choices = choices;
                if (_appliedSeq.HasValue) Server.AppliedSeq = _appliedSeq;
                System.Threading.Monitor.PulseAll(Server.Lock);
            }
        }

        static JObject EmptyState() => new JObject
        {
            ["survived_s"] = 0f, ["time_limit_s"] = 0f, ["hp"] = 0f, ["max_hp"] = 0f, ["level"] = 0f,
            ["xp_frac"] = 0f, ["kills"] = 0f, ["gold"] = 0f, ["x"] = 0f, ["y"] = 0f, ["dead"] = 0,
            ["menu"] = 4, ["num_choices"] = 0, ["enemy_count"] = 0f,
            ["enemies"] = Nearest(Enumerable.Empty<float2>(), float2.zero, _spec.Enemies),
            ["gems"] = Nearest(Enumerable.Empty<float2>(), float2.zero, _spec.Gems),
        };

        static int CountEnemies()
        {
            int n = 0;
            foreach (PhaserGameObject o in GM.Core.EnemyGroup.getChildren())
                if (o is EnemyController e && e != null && e.active && !e.IsDead) n++;
            return n;
        }

        static IEnumerable<float2> Enemies()
        {
            foreach (PhaserGameObject o in GM.Core.EnemyGroup.getChildren())
                if (o is EnemyController e && e != null && e.active && !e.IsDead) yield return e.position;
        }

        static IEnumerable<float2> Gems()
        {
            foreach (Pickup g in GM.Core.Gems)
                if (g != null && g.active) yield return g.position;
        }

        /// <summary>The k nearest points relative to the player as rows of [dx, dy, present].</summary>
        static JArray Nearest(IEnumerable<float2> points, float2 origin, int k)
        {
            var rows = points.Select(q => q - origin).OrderBy(d => math.lengthsq(d)).Take(k).ToList();
            var arr = new JArray();
            for (int i = 0; i < k; i++)
            {
                if (i < rows.Count) arr.Add(new JArray(rows[i].x, rows[i].y, 1f));
                else arr.Add(new JArray(0f, 0f, 0f));
            }
            return arr;
        }
    }
}
