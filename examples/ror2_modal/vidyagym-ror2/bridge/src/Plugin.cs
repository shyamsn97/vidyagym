using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.Text;
using System.Threading;
using BepInEx;
using RoR2;
using RoR2.Navigation;
using UnityEngine;
using UnityEngine.Networking;
using UnityEngine.SceneManagement;

namespace VidyaGymBridge
{
    [BepInPlugin("vidyagym.ror2.generalbridge", "VidyaGym RoR2 General Bridge", "0.2.0")]
    public class Plugin : BaseUnityPlugin
    {
        public static Plugin I;
        public static void Log(string s) { if (I != null) I.Logger.LogInfo(s); }

        // ---- shared (guarded by L) ----
        readonly object L = new object();
        string stateJson = "{}", privJson = "{}";
        bool playable;
        long epoch;
        int eventSeq;
        long appliedSeq = -1, pendingSeq = -1;
        readonly List<Ev> events = new List<Ev>();
        float frameMs = 16.7f;
        class Ev { public int seq; public string kind; public long tick; public string payload; public float at; }

        // ---- game-thread only ----
        readonly Queue<Action> jobs = new Queue<Action>();
        float speed = 1f;
        int kills; double dmgDealt, dmgTaken;
        Server server; int port = 7777; bool serverStarted;
        float bootT; bool busyReset; bool lobbyStarted, titleSent; float sceneT; string lastScene = "";

        void Awake()
        {
            I = this;
            Application.runInBackground = true;
            string env = Environment.GetEnvironmentVariable("VIDYAGYM_BRIDGE_PORT");
            var args = Environment.GetCommandLineArgs();
            for (int i = 0; i < args.Length - 1; i++) if (args[i] == "-vidyagym-port") int.TryParse(args[i + 1], out port);
            if (!string.IsNullOrEmpty(env)) int.TryParse(env, out port);
            GlobalEventManager.onCharacterDeathGlobal += OnDeath;
            GlobalEventManager.onServerDamageDealt += OnDamage;
            GlobalEventManager.onCharacterLevelUp += b => { if (IsPlayer(b)) Emit("level_up", "{\"level\":" + (int)b.level + "}"); };
            GlobalEventManager.onCharacterPickupItem += (b, p, n) => { if (IsPlayer(b)) Emit("pickup", "{\"count\":" + n + "}"); };
            Stage.onStageStartGlobal += s => Emit("stage_start", "{\"scene\":" + Json.Quote(SceneManager.GetActiveScene().name) + "}");
            Log("VidyaGym bridge loaded; port=" + port);
        }

        /// <summary>A leftover plugin from an older build of this environment fights over menus/ports: switch it off (runtime only).</summary>
        void Start()
        {
            foreach (var kv in BepInEx.Bootstrap.Chainloader.PluginInfos)
            {
                var inst = kv.Value.Instance;
                if (inst && inst != this && inst.GetType().Assembly.GetName().Name == "VidyaBridge")
                {
                    Log("disabling stale plugin " + kv.Key);
                    UnityEngine.Object.Destroy(inst);
                }
            }
        }

        // ================= helpers =================
        static CharacterMaster PlayerMaster()
        {
            var l = PlayerCharacterMasterController.instances;
            return l.Count > 0 && l[0] ? l[0].master : null;
        }
        static CharacterBody PlayerBody() { var m = PlayerMaster(); return m ? m.GetBody() : null; }
        static bool IsPlayer(CharacterBody b) { var pb = PlayerBody(); return b && pb && b == pb; }

        void Emit(string kind, string payload)
        {
            lock (L)
            {
                events.Add(new Ev { seq = ++eventSeq, kind = kind, tick = Time.frameCount, payload = payload, at = Time.realtimeSinceStartup });
            }
        }

        void OnDeath(DamageReport r)
        {
            var pm = PlayerMaster();
            if (!pm || r == null) return;
            bool byPlayer = r.attackerMaster == pm || r.attackerOwnerMaster == pm;
            if (r.victimMaster == pm)
            {
                Emit("death", "{\"killer\":" + Json.Quote(r.attackerBody ? r.attackerBody.name : "") + "}");
            }
            else if (byPlayer)
            {
                kills++;
                Emit("kill", "{\"victim\":" + Json.Quote(r.victimBody ? r.victimBody.name : "") + ",\"elite\":" + (r.victimIsElite ? "true" : "false") +
                    ",\"boss\":" + (r.victimIsBoss ? "true" : "false") + "}");
            }
        }

        void OnDamage(DamageReport r)
        {
            var pm = PlayerMaster();
            if (!pm || r == null) return;
            if (r.victimMaster == pm)
            {
                dmgTaken += r.damageDealt;
                Emit("hurt", "{\"amount\":" + Json.Num(r.damageDealt) + ",\"by\":" + Json.Quote(r.attackerBody ? r.attackerBody.name : "") + "}");
            }
            else if (r.attackerMaster == pm || r.attackerOwnerMaster == pm)
            {
                dmgDealt += r.damageDealt;
                Emit("damage", "{\"amount\":" + Json.Num(r.damageDealt) + ",\"victim\":" + Json.Quote(r.victimBody ? r.victimBody.name : "") + "}");
            }
        }

        // ================= update loop =================
        void Update()
        {
            frameMs = Mathf.Lerp(frameMs, Time.unscaledDeltaTime * 1000f, 0.1f);
            string sc = SceneManager.GetActiveScene().name;
            if (sc != lastScene) { lastScene = sc; sceneT = Time.realtimeSinceStartup; }
            if (Time.timeScale != speed && !Paused()) Time.timeScale = speed;

            lock (L) { if (pendingSeq >= 0) appliedSeq = pendingSeq; }

            lock (jobs) { while (jobs.Count > 0) jobs.Dequeue()(); }

            if (!busyReset) AutoBoot();
            Snapshot();

            if (!serverStarted && playable)
            {
                serverStarted = true;
                server = new Server(port, Dispatch);
                server.Start();
            }
        }

        static bool Paused() { return RoR2.UI.PauseScreenController.instancesList != null && RoR2.UI.PauseScreenController.instancesList.Count > 0; }

        float lastBootCmd = -10f, lastDiag = -100f;

        /// <summary>Skip splash/intro/title/lobby: boot straight into a ClassicRun stage.</summary>
        void AutoBoot()
        {
            if (Run.instance) return;
            float now = Time.unscaledTime;
            if (now - lastBootCmd < 1.5f) return;
            float inScene = Time.realtimeSinceStartup - sceneT;
            if (now - lastDiag > 10f) { lastDiag = now; Log("boot: scene=" + lastScene + " inScene=" + (int)inScene + " console=" + (bool)RoR2.Console.instance + " user=" + (LocalUserManager.GetFirstLocalUser() != null) + " pregame=" + (bool)PreGameController.instance + " saveLoaded=" + PlatformSystems.saveSystem.isInitialLoadFinished + " fps=" + (int)(1000f / Mathf.Max(frameMs, 0.1f))); }
            switch (lastScene)
            {
                case "splash":
                case "intro":
                case "logbook":
                    if (inScene > 0.5f) { lastBootCmd = now + 20f; Log("skipping " + lastScene); SceneManager.LoadScene("title"); }
                    break;
                case "title":
                    if (inScene > 8f && RoR2.Console.instance && LocalUserManager.GetFirstLocalUser() == null && LocalUserManager.IsUserChangeSafe() &&
                        (PlatformSystems.saveSystem.isInitialLoadFinished || inScene > 150f))
                    {
                        lastBootCmd = now + 5f;
                        var prof = PlatformSystems.saveSystem.userProfile ?? PlatformSystems.saveSystem.CreateGuestProfile();
                        Log("title: no local user after " + inScene + "s -> signing in profile " + prof.fileName);
                        LocalUserManager.SetLocalUsers(new[] { new LocalUserManager.LocalUserInitializationInfo { profile = prof } });
                        break;
                    }
                    if (inScene > 3f && RoR2.Console.instance && LocalUserManager.GetFirstLocalUser() != null)
                    {
                        lastBootCmd = now; Log("title ready -> gamemode ClassicRun; host 0");
                        RoR2.Console.instance.SubmitCmd(null, "transition_command \"gamemode ClassicRun; host 0;\"");
                    }
                    break;
                case "lobby":
                    if (inScene > 2f && PreGameController.instance && NetworkUser.readOnlyLocalPlayersList.Count > 0)
                    {
                        lastBootCmd = now; Log("lobby ready -> StartLaunch");
                        NetworkUser.readOnlyLocalPlayersList[0].CallCmdSetBodyPreference(BodyCatalog.FindBodyIndex("CommandoBody"));
                        PreGameController.instance.StartLaunch();
                    }
                    break;
            }
        }

        // ================= snapshot (state + privileged) =================
        void Snapshot()
        {
            var run = Run.instance;
            var m = PlayerMaster();
            var b = m ? m.GetBody() : null;
            bool inStage = run && Stage.instance && m;
            var sb = new StringBuilder("{");
            var pb = new StringBuilder("{");
            float x = 0, y = 0, z = 0, yaw = 0, pitch = 0, vx = 0, vy = 0, vz = 0, hp = 0, mhp = 1, sh = 0, level = 1;
            int alive = 0, grounded = 0, enemies = 0; float nearest = 999f;
            if (b && b.healthComponent)
            {
                var p = b.footPosition; x = p.x; y = p.y; z = p.z;
                var aim = b.inputBank ? b.inputBank.aimDirection : b.transform.forward;
                yaw = Mathf.Atan2(aim.x, aim.z) * Mathf.Rad2Deg; pitch = Mathf.Asin(Mathf.Clamp(aim.y, -1f, 1f)) * Mathf.Rad2Deg;
                if (b.characterMotor) { var v = b.characterMotor.velocity; vx = v.x; vy = v.y; vz = v.z; grounded = b.characterMotor.isGrounded ? 1 : 0; }
                hp = b.healthComponent.health; mhp = b.maxHealth; sh = b.healthComponent.shield; level = b.level;
                alive = b.healthComponent.alive ? 1 : 0;
            }
            var enemyList = new StringBuilder("[");
            if (b)
            {
                var origin = b.inputBank ? b.inputBank.aimOrigin : b.corePosition;
                var aim = b.inputBank ? b.inputBank.aimDirection : b.transform.forward;
                float ay = Mathf.Atan2(aim.x, aim.z) * Mathf.Rad2Deg, ap = Mathf.Asin(Mathf.Clamp(aim.y, -1f, 1f)) * Mathf.Rad2Deg;
                var rows = new List<KeyValuePair<float, string>>();
                foreach (var tc in new List<TeamComponent>(TeamComponent.GetTeamMembers(TeamIndex.Monster)))
                {
                    if (!tc || !tc.body || !tc.body.healthComponent || !tc.body.healthComponent.alive) continue;
                    var eb = tc.body; var tp = eb.coreTransform ? eb.coreTransform.position : eb.corePosition;
                    var d = tp - origin; float dist = d.magnitude; enemies++; if (dist < nearest) nearest = dist;
                    float ey = Mathf.Atan2(d.x, d.z) * Mathf.Rad2Deg, ep = Mathf.Asin(Mathf.Clamp(d.y / Mathf.Max(dist, 0.001f), -1f, 1f)) * Mathf.Rad2Deg;
                    bool los = !Physics.Linecast(origin, tp, LayerIndex.world.mask);
                    var row = "{\"body\":" + Json.Quote(eb.name.Replace("(Clone)", "")) + ",\"x\":" + Json.Num(tp.x) + ",\"y\":" + Json.Num(tp.y) + ",\"z\":" + Json.Num(tp.z) +
                        ",\"dist\":" + Json.Num(dist) + ",\"yaw_err\":" + Json.Num(Mathf.DeltaAngle(ay, ey)) + ",\"pitch_err\":" + Json.Num(ep - ap) +
                        ",\"health\":" + Json.Num(eb.healthComponent.combinedHealth) + ",\"max_health\":" + Json.Num(eb.healthComponent.fullCombinedHealth) +
                        ",\"elite\":" + (eb.isElite ? "true" : "false") + ",\"los\":" + (los ? "true" : "false") + "}";
                    rows.Add(new KeyValuePair<float, string>(dist, row));
                }
                rows.Sort((a, c) => a.Key.CompareTo(c.Key));
                for (int i = 0; i < rows.Count && i < 16; i++) { if (i > 0) enemyList.Append(','); enemyList.Append(rows[i].Value); }
            }
            enemyList.Append(']');
            var skills = new float[8];
            if (b && b.skillLocator)
            {
                var sl = b.skillLocator; var arr = new[] { sl.primary, sl.secondary, sl.utility, sl.special };
                for (int i = 0; i < 4; i++) if (arr[i]) { skills[i * 2] = arr[i].stock; skills[i * 2 + 1] = arr[i].cooldownRemaining; }
            }
            double rt = run ? run.GetRunStopwatch() : 0;
            sb.Append("\"x\":").Append(Json.Num(x)).Append(",\"y\":").Append(Json.Num(y)).Append(",\"z\":").Append(Json.Num(z))
              .Append(",\"yaw\":").Append(Json.Num(yaw)).Append(",\"pitch\":").Append(Json.Num(pitch))
              .Append(",\"vx\":").Append(Json.Num(vx)).Append(",\"vy\":").Append(Json.Num(vy)).Append(",\"vz\":").Append(Json.Num(vz))
              .Append(",\"health\":").Append(Json.Num(hp)).Append(",\"max_health\":").Append(Json.Num(mhp)).Append(",\"shield\":").Append(Json.Num(sh))
              .Append(",\"level\":").Append(Json.Num(level)).Append(",\"alive\":").Append(alive).Append(",\"grounded\":").Append(grounded)
              .Append(",\"money\":").Append(m ? (int)m.money : 0)
              .Append(",\"kills\":").Append(kills).Append(",\"damage_dealt\":").Append(Json.Num(dmgDealt)).Append(",\"damage_taken\":").Append(Json.Num(dmgTaken))
              .Append(",\"enemies\":").Append(enemies).Append(",\"nearest_enemy\":").Append(Json.Num(nearest))
              .Append(",\"stage_clear_count\":").Append(run ? run.stageClearCount : 0).Append(",\"run_time\":").Append(Json.Num(rt))
              .Append(",\"items\":").Append(b && b.inventory ? ItemTotal(b.inventory) : 0)
              .Append(",\"skill_stock\":[").Append(Json.Num(skills[0])).Append(',').Append(Json.Num(skills[2])).Append(',').Append(Json.Num(skills[4])).Append(',').Append(Json.Num(skills[6]))
              .Append("],\"skill_cooldown\":[").Append(Json.Num(skills[1])).Append(',').Append(Json.Num(skills[3])).Append(',').Append(Json.Num(skills[5])).Append(',').Append(Json.Num(skills[7])).Append("]}");
            pb.Append("\"enemies\":").Append(enemyList).Append(",\"scene\":").Append(Json.Quote(SceneManager.GetActiveScene().name))
              .Append(",\"body\":").Append(Json.Quote(b ? b.name.Replace("(Clone)", "") : ""))
              .Append(",\"difficulty\":").Append(run ? (int)run.selectedDifficulty : -1).Append('}');
            bool ok = inStage && b && b.healthComponent && !busyReset && !loading;
            lock (L) { stateJson = sb.ToString(); privJson = pb.ToString(); playable = ok || (playable && !busyReset && inStage); }
        }

        static int ItemTotal(Inventory inv)
        {
            int n = 0;
            foreach (var i in inv.itemAcquisitionOrder.ToArray()) n += inv.GetItemCountPermanent(i);
            return n;
        }

        bool loading { get { return SceneManager.sceneCount > 1 && !Stage.instance; } }

        // ================= dispatch =================
        string Dispatch(string cmd, Dictionary<string, object> req)
        {
            switch (cmd)
            {
                case "hello":
                    return "{\"protocol\":3,\"game\":\"ror2\",\"game_version\":" + Json.Quote(Application.version) + ",\"bridge_version\":\"0.1.0\",\"capabilities\":" +
                           "{\"reset\":\"construct\",\"events_lossless\":true,\"deterministic\":false,\"ready\":false,\"frame_times\":true,\"timescale\":true}}";
                case "act":
                    {
                        long s = Convert.ToInt64(req["seq"]);
                        lock (L) { pendingSeq = s; }
                        return "{\"seq\":" + s + "}";
                    }
                case "observe": return Observe();
                case "reset": return DoReset(req);
                case "close":
                    return "{\"ok\":true}";
                default: return "{\"error\":" + Json.Quote("unknown cmd " + cmd) + "}";
            }
        }

        string Observe()
        {
            var t0 = DateTime.UtcNow;
            while (true)
            {
                lock (L) { if (pendingSeq == appliedSeq) break; }
                if ((DateTime.UtcNow - t0).TotalSeconds > 1.0) break;
                Thread.Sleep(2);
            }
            lock (L)
            {
                var sb = new StringBuilder();
                float now = Time.realtimeSinceStartup;
                sb.Append("{\"epoch\":").Append(epoch).Append(",\"seq\":").Append(appliedSeq < 0 ? "null" : appliedSeq.ToString())
                  .Append(",\"tick\":").Append(Time.frameCount).Append(",\"state\":").Append(stateJson).Append(",\"events\":[");
                for (int i = 0; i < events.Count; i++)
                {
                    var e = events[i]; if (i > 0) sb.Append(',');
                    sb.Append("{\"seq\":").Append(e.seq).Append(",\"kind\":").Append(Json.Quote(e.kind)).Append(",\"age_ms\":").Append(Json.Num((now - e.at) * 1000.0))
                      .Append(",\"tick\":").Append(e.tick).Append(",\"payload\":").Append(e.payload).Append('}');
                }
                events.Clear();
                sb.Append("],\"frame_interval_ms\":").Append(Json.Num(frameMs)).Append(",\"frames\":").Append(Time.frameCount)
                  .Append(",\"ready\":true,\"info\":{\"privileged\":").Append(privJson).Append("}}");
                return sb.ToString();
            }
        }

        // ================= reset =================
        static readonly HashSet<string> Known = new HashSet<string> { "stage", "survivor", "difficulty", "enemies", "items", "equipment", "spawn", "spawn_yaw", "director", "money", "clear_enemies", "speed", "settle_s" };

        string DoReset(Dictionary<string, object> req)
        {
            var opts = req.ContainsKey("options") && req["options"] is Dictionary<string, object> d ? d : new Dictionary<string, object>();
            foreach (var k in opts.Keys) if (!Known.Contains(k)) return "{\"error\":" + Json.Quote("unknown reset option: " + k) + "}";
            long seed = req.ContainsKey("seed") && req["seed"] != null ? Convert.ToInt64(req["seed"]) : 0;
            string result = null, err = null;
            var done = new ManualResetEventSlim(false);
            lock (jobs)
            {
                jobs.Enqueue(() => StartCoroutine(ResetCo(opts, seed, r => { result = r; done.Set(); }, e => { err = e; done.Set(); })));
            }
            if (!done.Wait(TimeSpan.FromSeconds(150))) return "{\"error\":\"reset timed out inside game\"}";
            if (err != null) return "{\"error\":" + Json.Quote(err) + "}";
            return result;
        }

        static double Dbl(Dictionary<string, object> o, string k, double def) { return o.ContainsKey(k) && o[k] != null ? Convert.ToDouble(o[k], CultureInfo.InvariantCulture) : def; }
        static string Str(Dictionary<string, object> o, string k, string def) { return o.ContainsKey(k) && o[k] != null ? (string)o[k] : def; }

        IEnumerator ResetCo(Dictionary<string, object> o, long seed, Action<string> ok, Action<string> fail)
        {
            busyReset = true; lock (L) { playable = false; }
            string error = null;
            var inner = ResetInner(o, seed, e => error = e);
            while (true)
            {
                bool more;
                try { more = inner.MoveNext(); }
                catch (Exception e) { error = e.ToString(); break; }
                if (!more || error != null) break;
                yield return inner.Current;
            }
            busyReset = false;
            if (error != null) { fail(error); yield break; }
            // started()
            Snapshot();
            lock (L)
            {
                epoch++; eventSeq = 0; events.Clear(); appliedSeq = -1; pendingSeq = -1;
                var built = Json.Write(o);
                var fp = Fnv(built + "|" + SceneManager.GetActiveScene().name + "|" + (PlayerBody() ? PlayerBody().name : ""));
                ok("{\"epoch\":" + epoch + ",\"tick\":" + Time.frameCount + ",\"fingerprint\":\"" + fp + "\",\"state\":" + stateJson +
                   ",\"info\":{\"built\":" + built + ",\"privileged\":" + privJson + "}}");
            }
        }

        static string Fnv(string s) { ulong h = 1469598103934665603UL; foreach (char c in s) { h ^= c; h *= 1099511628211UL; } return h.ToString("x16"); }

        IEnumerator ResetInner(Dictionary<string, object> o, long seed, Action<string> setErr)
        {
            speed = (float)Dbl(o, "speed", 1.0);
            if (speed <= 0f) { setErr("speed must be > 0"); yield break; }
            float t0 = Time.realtimeSinceStartup;
            // 1. be in a run (boot machine does the menus)
            kills = 0; dmgDealt = 0; dmgTaken = 0;
            busyReset = false; // let AutoBoot work while waiting for the first run
            while (!(Run.instance && Stage.instance && PlayerBody()))
            {
                AutoBoot();
                if (Time.realtimeSinceStartup - t0 > 120f) { busyReset = true; setErr("run did not start (scene=" + lastScene + ")"); yield break; }
                yield return null;
            }
            busyReset = true;
            typeof(Run).GetProperty("preventGameOver").SetValue(Run.instance, true, null);
            // 2. stage
            string stage = Str(o, "stage", "");
            if (stage != "" && SceneManager.GetActiveScene().name != stage)
            {
                var sd = SceneCatalog.GetSceneDefFromSceneName(stage);
                if (!sd) { setErr("unknown stage '" + stage + "'"); yield break; }
                Run.instance.AdvanceStage(sd);
                float t1 = Time.realtimeSinceStartup;
                yield return new WaitForSecondsRealtime(1f);
                while (!(SceneManager.GetActiveScene().name == stage && Stage.instance && PlayerBody() && PlayerBody().healthComponent && Time.realtimeSinceStartup - sceneT > 1f))
                {
                    if (Time.realtimeSinceStartup - t1 > 100f) { setErr("stage load timeout: " + stage); yield break; }
                    yield return null;
                }
                yield return new WaitForSecondsRealtime(1.5f);
            }
            // 3. difficulty
            string diff = Str(o, "difficulty", "");
            if (diff != "")
            {
                int di = diff.ToLowerInvariant() == "easy" || diff.ToLowerInvariant() == "drizzle" ? 0 : diff.ToLowerInvariant() == "hard" || diff.ToLowerInvariant() == "monsoon" ? 2 : 1;
                Run.instance.selectedDifficulty = (DifficultyIndex)di;
            }
            // 4. director + enemies cleanup
            bool director = o.ContainsKey("director") && o["director"] is bool bd && bd;
            foreach (var cd in UnityEngine.Object.FindObjectsOfType<CombatDirector>()) cd.enabled = director;
            bool clear = !(o.ContainsKey("clear_enemies") && o["clear_enemies"] is bool bc) || bc;
            var pm = PlayerMaster();
            if (clear)
            {
                foreach (var cm in new List<CharacterMaster>(CharacterMaster.readOnlyInstancesList))
                {
                    if (cm && cm != pm && cm.teamIndex != TeamIndex.Player) { var body = cm.GetBody(); if (body) UnityEngine.Object.Destroy(body.gameObject); NetworkServer.Destroy(cm.gameObject); }
                }
                yield return new WaitForSecondsRealtime(0.3f);
            }
            // 5. player (re)spawn: survivor, spawn pos, loadout
            string surv = Str(o, "survivor", "CommandoBody");
            var prefab = BodyCatalog.FindBodyPrefab(surv);
            if (!prefab) { setErr("unknown survivor body '" + surv + "'"); yield break; }
            Vector3 pos; Quaternion rot;
            var sp = o.ContainsKey("spawn") ? o["spawn"] as List<object> : null;
            float yawDeg = (float)Dbl(o, "spawn_yaw", 0);
            if (sp != null && sp.Count == 3) { pos = new Vector3(Convert.ToSingle(sp[0]), Convert.ToSingle(sp[1]), Convert.ToSingle(sp[2])); }
            else if (SpawnPoint.readOnlyInstancesList.Count > 0) { pos = SpawnPoint.readOnlyInstancesList[0].transform.position; }
            else pos = PlayerBody().footPosition;
            rot = Quaternion.Euler(0, yawDeg, 0);
            var oldBody = pm.GetBody();
            if (oldBody) pm.DestroyBody();
            pm.bodyPrefab = prefab;
            yield return null;
            var nb = pm.Respawn(pos, rot);
            float t2 = Time.realtimeSinceStartup;
            while (!(PlayerBody() && PlayerBody().healthComponent && PlayerBody().healthComponent.alive && PlayerBody().inputBank))
            {
                if (Time.realtimeSinceStartup - t2 > 20f) { setErr("player body did not respawn"); yield break; }
                yield return null;
            }
            var pb = PlayerBody();
            // loadout
            var inv = pm.inventory;
            foreach (var i in inv.itemAcquisitionOrder.ToArray()) inv.RemoveItemPermanent(i, inv.GetItemCountPermanent(i));
            inv.SetEquipmentIndex(EquipmentIndex.None);
            if (o.ContainsKey("items") && o["items"] is Dictionary<string, object> items)
                foreach (var kv in items)
                {
                    var ii = ItemCatalog.FindItemIndex(kv.Key);
                    if (ii == ItemIndex.None) { setErr("unknown item '" + kv.Key + "'"); yield break; }
                    inv.GiveItemPermanent(ii, Convert.ToInt32(kv.Value));
                }
            string eq = Str(o, "equipment", "");
            if (eq != "")
            {
                var ei = EquipmentCatalog.FindEquipmentIndex(eq);
                if (ei == EquipmentIndex.None) { setErr("unknown equipment '" + eq + "'"); yield break; }
                inv.SetEquipmentIndex(ei);
            }
            pm.money = (uint)Dbl(o, "money", 0);
            // 6. enemies
            var rng = new Xoroshiro128Plus((ulong)(seed * 2654435761L + 12345));
            int want = 0;
            var spawned = new List<GameObject>();
            if (o.ContainsKey("enemies") && o["enemies"] is List<object> el)
            {
                foreach (var eo in el)
                {
                    var e = (Dictionary<string, object>)eo;
                    string mname = Str(e, "master", "");
                    var mp = MasterCatalog.FindMasterPrefab(mname);
                    if (!mp) { setErr("unknown enemy master '" + mname + "'"); yield break; }
                    int count = (int)Dbl(e, "count", 1);
                    var card = ScriptableObject.CreateInstance<CharacterSpawnCard>();
                    card.name = "vg_" + mname; card.prefab = mp; card.sendOverNetwork = true; card.hullSize = HullClassification.Human;
                    card.nodeGraphType = MapNodeGroup.GraphType.Ground; card.forbiddenFlags = NodeFlags.NoCharacterSpawn; card.noElites = !(e.ContainsKey("elite") && e["elite"] is bool be && be);
                    card.loadout = new SerializableLoadout();
                    for (int n = 0; n < count; n++)
                    {
                        want++;
                        GameObject g = null;
                        for (int attempt = 0; attempt < 5 && !g; attempt++)
                        {
                            var rule = new DirectorPlacementRule { placementMode = DirectorPlacementRule.PlacementMode.Approximate, spawnOnTarget = pb.transform,
                                minDistance = (float)Dbl(e, "min_dist", 12), maxDistance = (float)Dbl(e, "max_dist", 25) };
                            g = DirectorCore.instance.TrySpawnObject(new DirectorSpawnRequest(card, rule, rng) { teamIndexOverride = TeamIndex.Monster, ignoreTeamMemberLimit = true });
                        }
                        if (!g) { setErr("failed to spawn enemy " + mname); yield break; }
                        spawned.Add(g);
                    }
                }
            }
            float t3 = Time.realtimeSinceStartup; int have = 0;
            while (true)
            {
                have = 0;
                foreach (var tc in TeamComponent.GetTeamMembers(TeamIndex.Monster)) if (tc && tc.body && tc.body.healthComponent && tc.body.healthComponent.alive) have++;
                if (have >= want) break;
                if (Time.realtimeSinceStartup - t3 > 15f) { setErr("enemy count " + have + " < " + want); yield break; }
                yield return null;
            }
            // 7. settle
            float settle = (float)Dbl(o, "settle_s", 1.5);
            float t4 = Time.realtimeSinceStartup;
            while (Time.realtimeSinceStartup - t4 < settle || !(pb.characterMotor == null || pb.characterMotor.isGrounded))
            {
                if (Time.realtimeSinceStartup - t4 > 8f) break;
                yield return null;
            }
            if (!(PlayerBody() && PlayerBody().healthComponent.alive)) { setErr("player not alive after reset"); yield break; }
            PlayerBody().healthComponent.HealFraction(1f, default(ProcChainMask));
            kills = 0; dmgDealt = 0; dmgTaken = 0;
        }
    }
}
