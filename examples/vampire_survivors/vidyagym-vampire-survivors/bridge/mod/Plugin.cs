using System;
using System.Reflection;
using BepInEx;
using BepInEx.Logging;
using HarmonyLib;
using UnityEngine;
using VampireSurvivors.Framework;
using VSCharacter = VampireSurvivors.Objects.Characters.CharacterController;

namespace VidyagymVS
{
    /// <summary>BepInEx entry point: reads the port, applies the Harmony patches, starts the server
    /// and a persistent runner object that does all game-thread work.</summary>
    [BepInPlugin("dev.vidyagym.vampiresurvivors", "VidyaGym bridge", Server.BridgeVersion)]
    public class Plugin : BaseUnityPlugin
    {
        static ManualLogSource _log;
        public static int WindowWidth = 1280, WindowHeight = 720;
        public static bool Mute = true;

        public static void Log(string message)
        {
            if (_log != null) _log.LogInfo(message);
            else Debug.Log("[vidyagym] " + message);
        }

        void Awake()
        {
            _log = Logger;
            int port = 7793;
            string envPort = Environment.GetEnvironmentVariable("VIDYAGYM_BRIDGE_PORT");
            if (!string.IsNullOrEmpty(envPort) && int.TryParse(envPort, out int parsed)) port = parsed;
            string window = Environment.GetEnvironmentVariable("VIDYAGYM_WINDOW");
            if (!string.IsNullOrEmpty(window))
            {
                string[] parts = window.ToLowerInvariant().Split('x');
                if (parts.Length == 2 && int.TryParse(parts[0], out int w) && int.TryParse(parts[1], out int h))
                {
                    WindowWidth = w;
                    WindowHeight = h;
                }
            }
            Mute = Environment.GetEnvironmentVariable("VIDYAGYM_MUTE") != "0";
            Server.GameVersion = Application.version;
            Patches.Apply(new Harmony("dev.vidyagym.vampiresurvivors"));
            var go = new GameObject("VidyagymBridge");
            DontDestroyOnLoad(go);
            go.hideFlags = HideFlags.HideAndDontSave;
            go.AddComponent<Runner>();
            Server.Start(port);
            Log($"vidyagym bridge {Server.BridgeVersion} loaded (game {Server.GameVersion}, {RuntimeInformationArch()})");
        }

        static string RuntimeInformationArch()
        {
            try { return System.Runtime.InteropServices.RuntimeInformation.ProcessArchitecture.ToString(); }
            catch { return "unknown arch"; }
        }
    }

    /// <summary>Runs every frame on Unity's main thread.</summary>
    public class Runner : MonoBehaviour
    {
        public static Runner Instance;
        int _gcs;

        void Awake() { Instance = this; }

        void Update()
        {
            float dt = Time.unscaledDeltaTime * 1000f;
            int gcs = GC.CollectionCount(0);
            if (dt > 60f && Time.frameCount > 10)
                Plugin.Log($"hitch: frame took {dt:0} ms ({gcs - _gcs} GC, heap {GC.GetTotalMemory(false) >> 20} MB) {Game.Where()}");
            _gcs = gcs;
            lock (Server.Lock)
            {
                Server.Frames += 1;
                Server.Tick = Time.frameCount;
                Server.FrameIntervalMs = Server.FrameIntervalMs <= 0 ? dt : Server.FrameIntervalMs * 0.9 + dt * 0.1;
            }
            GameThread.Pump();
            try { Game.Update(); }
            catch (Exception e) { Game.LogOnce("update", "update failed: " + e); }
        }

        void LateUpdate()
        {
            try { Game.TakeSnapshot(); }
            catch (Exception e) { Game.LogOnce("snapshot", "snapshot failed: " + e); }
        }
    }

    /// <summary>Harmony patches. Each one is applied on its own so one game update breaking a
    /// signature only disables that patch (and logs it).</summary>
    public static class Patches
    {
        static Action<VSCharacter> _processRawDirection;

        public static void Apply(Harmony harmony)
        {
            Patch(harmony, typeof(VSCharacter), "HandlePlayerInput", nameof(HandlePlayerInputPrefix));
            // Never write the user's save or touch their Steam profile from an agent's run.
            Patch(harmony, typeof(VampireSurvivors.Objects.PlayerOptions), "Save", nameof(SkipPrefix));
            Patch(harmony, AccessTools.TypeByName("VampireSurvivors.Framework.Platforms.SteamworksIntegration.SteamworksAchievementsManager"), "ReportProgressAsync", nameof(SkipPrefix));
            Patch(harmony, AccessTools.TypeByName("Steamworks.Data.Achievement"), "Trigger", nameof(SkipPrefix));
            Patch(harmony, AccessTools.TypeByName("Steamworks.SteamUserStats"), "StoreStats", nameof(SkipTruePrefix));
            Patch(harmony, AccessTools.TypeByName("Steamworks.SteamUserStats"), "AddStat", nameof(SkipTruePrefix));
            Patch(harmony, AccessTools.TypeByName("Steamworks.SteamUserStats"), "SetStat", nameof(SkipTruePrefix));
            MethodInfo process = AccessTools.Method(typeof(VSCharacter), "ProcessRawDirection");
            if (process != null) _processRawDirection = AccessTools.MethodDelegate<Action<VSCharacter>>(process);
            else Plugin.Log("patch: ProcessRawDirection not found");
        }

        static void Patch(Harmony harmony, Type type, string method, string prefix)
        {
            try
            {
                if (type == null) { Plugin.Log($"patch: type for {method} not found"); return; }
                int patched = 0;
                foreach (MethodInfo target in AccessTools.GetDeclaredMethods(type))
                {
                    if (target.Name != method || target.IsAbstract || target.IsGenericMethodDefinition) continue;
                    if (prefix == nameof(SkipTruePrefix) && target.ReturnType != typeof(bool)) continue;
                    harmony.Patch(target, prefix: new HarmonyMethod(typeof(Patches), prefix));
                    patched++;
                }
                Plugin.Log($"patch: {type.Name}.{method} x{patched}");
            }
            catch (Exception e)
            {
                Plugin.Log($"patch: {type?.Name}.{method} failed: {e}");
            }
        }

        /// <summary>The player's movement comes from the agent's held action while an episode runs.</summary>
        static bool HandlePlayerInputPrefix(VSCharacter __instance, ref Vector2 ____currentDirectionRaw)
        {
            if (!Game.Controlling || _processRawDirection == null || __instance.DeficiencyControl != null) return true;
            if (GM.Core == null || __instance != GM.Core.Player) return true;
            ____currentDirectionRaw = Game.HeldDirection;
            _processRawDirection(__instance);
            return false;
        }

        static bool SkipPrefix() => false;

        static bool SkipTruePrefix(ref bool __result)
        {
            __result = true;
            return false;
        }
    }
}
