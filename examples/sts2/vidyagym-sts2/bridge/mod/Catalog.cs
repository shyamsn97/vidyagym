// Stable integer ids for observations, and the `catalog` command that lists the game's ids so
// tasks.py can sample decks, bosses, relics and potions. Index = 1 + rank of the id in the
// ordinal-sorted id list of its kind (0 means "empty"); catalog.py uses the same order.

using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json.Nodes;
using MegaCrit.Sts2.Core.Models;

namespace VidyagymSts2;

public static class Catalog
{
    static Dictionary<string, int>? _cards, _monsters, _powers, _potions, _orbs;

    static Dictionary<string, int> Index(IEnumerable<string> ids) =>
        ids.Distinct().OrderBy(s => s, StringComparer.Ordinal).Select((id, i) => (id, i)).ToDictionary(t => t.id, t => t.i + 1);

    static int Lookup(ref Dictionary<string, int>? map, Func<IEnumerable<string>> ids, string? id)
    {
        map ??= Index(ids());
        return id != null && map.TryGetValue(id, out var i) ? i : 0;
    }

    public static int CardIndex(string? id) => Lookup(ref _cards, () => ModelDb.AllCards.Select(c => c.Id.Entry), id);
    public static int MonsterIndex(string? id) => Lookup(ref _monsters, () => ModelDb.Monsters.Select(m => m.Id.Entry), id);
    public static int PowerIndex(string? id) => Lookup(ref _powers, () => ModelDb.AllPowers.Select(p => p.Id.Entry), id);
    public static int PotionIndex(string? id) => Lookup(ref _potions, () => ModelDb.AllPotions.Select(p => p.Id.Entry), id);
    public static int OrbIndex(string? id) => Lookup(ref _orbs, () => ModelDb.Orbs.Select(o => o.Id.Entry), id);

    static T Safe<T>(Func<T> f, T fallback) { try { return f(); } catch { return fallback; } }

    static JsonArray Ids(IEnumerable<string> ids) => new(ids.Distinct().OrderBy(s => s, StringComparer.Ordinal).Select(s => (JsonNode)s).ToArray());

    public static JsonObject Build()
    {
        var acts = new JsonArray();
        foreach (var a in ModelDb.Acts)
            acts.Add(new JsonObject { ["id"] = a.Id.Entry, ["index"] = a.Index, ["default"] = Safe(() => a.IsDefault, false) });

        var characters = new JsonArray();
        foreach (var c in ModelDb.AllCharacters)
        {
            characters.Add(new JsonObject
            {
                ["id"] = c.Id.Entry,
                ["starting_hp"] = c.StartingHp,
                ["max_energy"] = c.MaxEnergy,
                ["card_pool"] = c.CardPool.Id.Entry,
                ["relic_pool"] = Safe(() => c.RelicPool.Id.Entry, ""),
                ["potion_pool"] = Safe(() => c.PotionPool.Id.Entry, ""),
                ["starting_deck"] = new JsonArray(c.StartingDeck.Select(x => (JsonNode)x.Id.Entry).ToArray()),
                ["starting_relics"] = new JsonArray(c.StartingRelics.Select(x => (JsonNode)x.Id.Entry).ToArray()),
            });
        }

        var cards = new JsonArray();
        var pools = new Dictionary<string, string>();
        foreach (var pool in ModelDb.AllCardPools)
            foreach (var card in pool.AllCards)
                pools.TryAdd(card.Id.Entry, pool.Id.Entry);
        foreach (var c in ModelDb.AllCards.OrderBy(c => c.Id.Entry, StringComparer.Ordinal))
        {
            cards.Add(new JsonObject
            {
                ["id"] = c.Id.Entry,
                ["pool"] = pools.TryGetValue(c.Id.Entry, out var p) ? p : Safe(() => c.Pool.Id.Entry, ""),
                ["type"] = c.Type.ToString(),
                ["rarity"] = c.Rarity.ToString(),
                ["target"] = c.TargetType.ToString(),
                ["max_upgrade"] = c.MaxUpgradeLevel,
                ["cost"] = Safe(() => c.EnergyCost.CostsX ? -1 : c.EnergyCost.Canonical, -2),
            });
        }

        var encounters = new JsonArray();
        foreach (var a in ModelDb.Acts)
        {
            foreach (var e in a.AllEncounters)
            {
                encounters.Add(new JsonObject
                {
                    ["id"] = e.Id.Entry,
                    ["room"] = e.RoomType.ToString(),
                    ["act"] = a.Id.Entry,
                    ["weak"] = Safe(() => e.IsWeak, false),
                    ["monsters"] = new JsonArray(Safe(() => e.AllPossibleMonsters.Select(m => (JsonNode)m.Id.Entry).ToArray(), Array.Empty<JsonNode>())),
                });
            }
        }

        var relicPools = new Dictionary<string, string>();
        foreach (var pool in ModelDb.AllRelicPools)
            foreach (var r in pool.AllRelics)
                relicPools.TryAdd(r.Id.Entry, pool.Id.Entry);
        var relics = new JsonArray();
        foreach (var r in ModelDb.AllRelics.OrderBy(r => r.Id.Entry, StringComparer.Ordinal))
            relics.Add(new JsonObject
            {
                ["id"] = r.Id.Entry,
                ["rarity"] = r.Rarity.ToString(),
                ["pool"] = relicPools.TryGetValue(r.Id.Entry, out var rp) ? rp : "",
            });

        var potions = new JsonArray();
        foreach (var p in ModelDb.AllPotions.OrderBy(p => p.Id.Entry, StringComparer.Ordinal))
            potions.Add(new JsonObject
            {
                ["id"] = p.Id.Entry,
                ["rarity"] = p.Rarity.ToString(),
                ["pool"] = Safe(() => p.Pool.Id.Entry, ""),
                ["usage"] = p.Usage.ToString(),
                ["target"] = p.TargetType.ToString(),
            });

        return new JsonObject
        {
            ["game_version"] = Game.GameVersion,
            ["acts"] = acts,
            ["characters"] = characters,
            ["cards"] = cards,
            ["encounters"] = encounters,
            ["relics"] = relics,
            ["potions"] = potions,
            ["monsters"] = Ids(ModelDb.Monsters.Select(m => m.Id.Entry)),
            ["powers"] = Ids(ModelDb.AllPowers.Select(p => p.Id.Entry)),
            ["orbs"] = Ids(ModelDb.Orbs.Select(o => o.Id.Entry)),
        };
    }
}
