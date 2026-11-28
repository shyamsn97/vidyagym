// Keep the player's account untouched while VidyaGym drives the game: no Steam Cloud uploads or
// deletions, no achievements, no global stat uploads. Local files the game writes are restored by
// VidyaGym after each launch (settings_dirs); the cloud and Steam account are not, so they are
// blocked here.

using System;
using System.Reflection;
using System.Threading.Tasks;
using HarmonyLib;
using MegaCrit.Sts2.Core.Platform;
using MegaCrit.Sts2.Core.Platform.Steam;

namespace VidyagymSts2;

public static class Patches
{
    public static void Apply()
    {
        var harmony = new Harmony("vidyagym.sts2");
        var skip = new HarmonyMethod(typeof(Patches).GetMethod(nameof(Skip), BindingFlags.Static | BindingFlags.NonPublic));
        var skipTask = new HarmonyMethod(typeof(Patches).GetMethod(nameof(SkipTask), BindingFlags.Static | BindingFlags.NonPublic));
        var store = typeof(SteamRemoteSaveStore);
        Patch(harmony, AccessTools.Method(store, "WriteFile", new[] { typeof(string), typeof(string) }), skip);
        Patch(harmony, AccessTools.Method(store, "WriteFile", new[] { typeof(string), typeof(byte[]) }), skip);
        Patch(harmony, AccessTools.Method(store, "WriteFileAsync", new[] { typeof(string), typeof(string) }), skipTask);
        Patch(harmony, AccessTools.Method(store, "WriteFileAsync", new[] { typeof(string), typeof(byte[]) }), skipTask);
        Patch(harmony, AccessTools.Method(store, "DeleteFile"), skip);
        Patch(harmony, AccessTools.Method(store, "RenameFile"), skip);
        Patch(harmony, AccessTools.Method(store, "ForgetFile"), skip);
        Patch(harmony, AccessTools.Method(typeof(AchievementsUtil), "Unlock"), skip);
        Patch(harmony, AccessTools.Method(typeof(SteamStatsManager), "IncrementArchitectDamage"), skip);
    }

    static void Patch(Harmony harmony, MethodBase? method, HarmonyMethod prefix)
    {
        if (method == null)
        {
            Bridge.Log("guard patch target not found; skipping one guard");
            return;
        }
        try { harmony.Patch(method, prefix: prefix); }
        catch (Exception e) { Bridge.Log($"guard patch {method.Name} failed: {e.Message}"); }
    }

    static bool Skip() => false;

    static bool SkipTask(ref Task __result)
    {
        __result = Task.CompletedTask;
        return false;
    }
}
