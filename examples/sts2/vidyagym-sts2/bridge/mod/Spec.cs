// The reset options sent by tasks.py, validated against the game's model database.
// Unknown keys and unknown ids are errors: the bridge builds exactly what it is sent.

using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json.Nodes;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Settings;

namespace VidyagymSts2;

public sealed class Spec
{
    static readonly HashSet<string> Keys = new()
    {
        "character", "encounter", "act", "deck", "relics", "potions", "potion_slots",
        "max_hp", "hp", "ascension", "seed", "fast_mode",
    };

    public CharacterModel Character = null!;
    public EncounterModel Encounter = null!;
    public ActModel Act = null!;
    public List<(CardModel card, int upgrades)> Deck = new();
    public List<RelicModel> Relics = new();
    public List<PotionModel> Potions = new();
    public int PotionSlots, MaxHp, Hp, Ascension;
    public long Seed;
    public FastModeType FastMode;
    JsonObject _options = new();

    public string RunSeed => Base36((ulong)Seed);
    public ulong EncounterSeed => (ulong)Seed;

    static string Str(JsonObject o, string key) =>
        o[key]?.GetValue<string>() ?? throw new Exception($"reset option '{key}' is required");

    static int IntOf(JsonNode? n, string key)
    {
        if (n == null) throw new Exception($"reset option '{key}' is required");
        try { return n.GetValue<int>(); }
        catch
        {
            double d = n.GetValue<double>();
            if (Math.Abs(d - Math.Round(d)) > 1e-9) throw new Exception($"reset option '{key}' must be an integer");
            return (int)Math.Round(d);
        }
    }

    public static Spec Parse(JsonObject o)
    {
        foreach (var kv in o)
            if (!Keys.Contains(kv.Key)) throw new Exception($"unknown reset option '{kv.Key}'");
        var s = new Spec { _options = (JsonObject)o.DeepClone() };

        string ch = Str(o, "character");
        s.Character = ModelDb.AllCharacters.FirstOrDefault(c => c.Id.Entry == ch)
                      ?? throw new Exception($"unknown character '{ch}'");
        string enc = Str(o, "encounter");
        s.Encounter = ModelDb.AllEncounters.FirstOrDefault(e => e.Id.Entry == enc)
                      ?? throw new Exception($"unknown encounter '{enc}'");
        string act = Str(o, "act");
        s.Act = ModelDb.Acts.FirstOrDefault(a => a.Id.Entry == act) ?? throw new Exception($"unknown act '{act}'");
        if (s.Act.Index < 0) throw new Exception($"act '{act}' has no index");

        var cards = ModelDb.AllCards.ToDictionary(c => c.Id.Entry, c => c);
        foreach (var entry in o["deck"] as JsonArray ?? throw new Exception("reset option 'deck' must be a list"))
        {
            var e = entry as JsonObject ?? throw new Exception("deck entries are {id, upgrades}");
            foreach (var kv in e)
                if (kv.Key is not ("id" or "upgrades")) throw new Exception($"unknown deck entry key '{kv.Key}'");
            string id = Str(e, "id");
            if (!cards.TryGetValue(id, out var card)) throw new Exception($"unknown card '{id}'");
            int up = e["upgrades"] == null ? 0 : IntOf(e["upgrades"], "upgrades");
            if (up < 0 || up > card.MaxUpgradeLevel) throw new Exception($"card '{id}' takes 0..{card.MaxUpgradeLevel} upgrades, not {up}");
            s.Deck.Add((card, up));
        }
        if (s.Deck.Count == 0) throw new Exception("the deck is empty");

        var relics = ModelDb.AllRelics.ToDictionary(r => r.Id.Entry, r => r);
        foreach (var r in o["relics"] as JsonArray ?? new JsonArray())
        {
            string id = r!.GetValue<string>();
            s.Relics.Add(relics.TryGetValue(id, out var relic) ? relic : throw new Exception($"unknown relic '{id}'"));
        }
        var potions = ModelDb.AllPotions.ToDictionary(p => p.Id.Entry, p => p);
        foreach (var p in o["potions"] as JsonArray ?? new JsonArray())
        {
            string id = p!.GetValue<string>();
            s.Potions.Add(potions.TryGetValue(id, out var potion) ? potion : throw new Exception($"unknown potion '{id}'"));
        }
        s.PotionSlots = IntOf(o["potion_slots"], "potion_slots");
        if (s.PotionSlots < 0 || s.PotionSlots > Game.MaxPotions) throw new Exception($"potion_slots must be 0..{Game.MaxPotions}");
        if (s.Potions.Count > s.PotionSlots) throw new Exception("more potions than potion slots");
        s.MaxHp = IntOf(o["max_hp"], "max_hp");
        s.Hp = IntOf(o["hp"], "hp");
        if (s.MaxHp < 1 || s.Hp < 1 || s.Hp > s.MaxHp) throw new Exception("need 1 <= hp <= max_hp");
        s.Ascension = IntOf(o["ascension"], "ascension");
        if (s.Ascension < 0 || s.Ascension > 10) throw new Exception("ascension must be 0..10");
        var seedNode = o["seed"] ?? throw new Exception("reset option 'seed' is required");
        s.Seed = seedNode.GetValue<long>();
        if (s.Seed < 0) throw new Exception("seed must be >= 0");
        string fast = Str(o, "fast_mode");
        s.FastMode = fast switch
        {
            "normal" => FastModeType.Normal,
            "fast" => FastModeType.Fast,
            "instant" => FastModeType.Instant,
            _ => throw new Exception("fast_mode must be normal, fast or instant"),
        };
        return s;
    }

    /// info.built: the options exactly as applied.
    public JsonObject Echo() => (JsonObject)_options.DeepClone();

    public string Canonical() => _options.ToJsonString();

    static string Base36(ulong v)
    {
        const string digits = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
        if (v == 0) return "0";
        var chars = new List<char>();
        while (v > 0) { chars.Add(digits[(int)(v % 36)]); v /= 36; }
        chars.Reverse();
        return new string(chars.ToArray());
    }
}
