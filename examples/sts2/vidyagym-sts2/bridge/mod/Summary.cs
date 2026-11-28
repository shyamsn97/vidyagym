// The `summary` text in the state: what the screen shows in words (card text, intents, powers),
// read from the running game in its own language and stripped to printable ASCII.

using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Localization;
using MegaCrit.Sts2.Core.Models;

namespace VidyagymSts2;

public static class Summary
{
    public const int MaxLength = 4000;
    static readonly Regex Tags = new(@"\[/?[a-zA-Z_]+[^\]]*\]", RegexOptions.Compiled);
    static readonly string[] Phases = { "loading", "your turn", "resolving", "card choice", "won", "lost" };

    static string Text(Func<object?> f)
    {
        try
        {
            var v = f();
            string s = v is LocString l ? l.GetFormattedText() : v?.ToString() ?? "";
            return Clean(s);
        }
        catch { return ""; }
    }

    static readonly Regex Images = new(@"\[img[^\]]*\](.*?)\[/img\]", RegexOptions.Compiled);

    /// An inline icon ([img]res://.../defect_energy_icon.png[/img]) becomes a word: energy, star, ...
    static string IconWord(Match m)
    {
        string stem = System.IO.Path.GetFileNameWithoutExtension(m.Groups[1].Value).ToLowerInvariant();
        if (stem.Contains("energy")) return "energy";
        if (stem.Contains("star")) return "star";
        return stem.Replace("_icon", "").Replace('_', ' ');
    }

    public static string Clean(string s)
    {
        s = Images.Replace(s, IconWord);
        s = Tags.Replace(s, "").Replace('\n', ' ').Replace('\t', ' ');
        var sb = new StringBuilder(s.Length);
        foreach (char ch in s)
            sb.Append(ch >= 32 && ch < 127 ? ch : ch switch { '’' => '\'', '—' => '-', '–' => '-', _ => ' ' });
        return Regex.Replace(sb.ToString(), " +", " ").Trim();
    }

    static string PowerList(Creature c)
    {
        var parts = c.Powers.Where(p => p.IsVisible).Select(p => $"{Text(() => p.Title)} {p.DisplayAmount}").ToList();
        return parts.Count == 0 ? "none" : string.Join(", ", parts);
    }

    static string Card(CardModel c, PileType pile)
    {
        string cost = c.EnergyCost.CostsX ? "X" : SafeInt(() => c.EnergyCost.GetAmountToSpend()).ToString();
        string stars = c.HasStarCostX ? " +X stars" : c.CurrentStarCost > 0 ? $" +{SafeInt(() => c.GetStarCostWithModifiers())} stars" : "";
        string desc = "";
        try { desc = Clean(c.GetDescriptionForPile(pile)); } catch { }
        return $"{Text(() => c.Title)} [{cost}{stars}] {c.Type}: {desc}";
    }

    static int SafeInt(Func<int> f) { try { return f(); } catch { return 0; } }

    public static string Build(Player? me, ICombatState? cs, int phase, List<CardModel> hand, List<Creature> enemies,
        List<PotionModel?> potions, IReadOnlyList<CardModel> choices)
    {
        if (me == null || cs == null) return "No fight in progress.";
        var sb = new StringBuilder();
        var pcs = me.PlayerCombatState;
        sb.Append($"Round {cs.RoundNumber}, {Phases[Math.Clamp(phase, 0, Phases.Length - 1)]}. ");
        sb.Append($"{Text(() => me.Character.Title)}: HP {me.Creature.CurrentHp}/{me.Creature.MaxHp}, block {me.Creature.Block}");
        if (pcs != null)
        {
            sb.Append($", energy {pcs.Energy}/{SafeInt(() => pcs.MaxEnergy)}");
            if (pcs.Stars > 0 || me.Character.ShouldAlwaysShowStarCounter) sb.Append($", stars {pcs.Stars}");
            sb.Append($". Draw {pcs.DrawPile.Cards.Count}, discard {pcs.DiscardPile.Cards.Count}, exhaust {pcs.ExhaustPile.Cards.Count}.");
        }
        sb.Append($" Powers: {PowerList(me.Creature)}.");
        try
        {
            var queue = pcs?.OrbQueue;
            if (queue != null && queue.Capacity > 0)
            {
                var orbs = queue.Orbs.Select(o => $"{Text(() => o.Title)} (passive {(int)o.PassiveVal}, evoke {(int)o.EvokeVal})");
                sb.Append($" Orbs {queue.Orbs.Count}/{queue.Capacity}, oldest first: {(queue.Orbs.Count == 0 ? "none" : string.Join(", ", orbs))}.");
            }
            var osty = me.Osty;
            if (osty != null)
                sb.Append(osty.IsAlive ? $" Osty: HP {osty.CurrentHp}/{osty.MaxHp}, block {osty.Block}, powers: {PowerList(osty)}." : " Osty is dead.");
        }
        catch { }
        sb.Append('\n');
        for (int i = 0; i < enemies.Count && i < Game.MaxEnemies; i++)
        {
            var e = enemies[i];
            string intent = "";
            try
            {
                var targets = cs.PlayerCreatures;
                var labels = e.Monster?.NextMove?.Intents.Select(it =>
                {
                    string label = Text(() => it.GetIntentLabel(targets, e));
                    return label.Length > 0 ? $"{it.IntentType} {label}" : it.IntentType.ToString();
                });
                if (labels != null) intent = string.Join(" + ", labels);
            }
            catch { }
            sb.Append($"Enemy {i}: {Text(() => e.Monster?.Title)} HP {e.CurrentHp}/{e.MaxHp}, block {e.Block}");
            sb.Append(e.IsHittable ? "" : " (not targetable)");
            sb.Append($"; intends {(intent.Length > 0 ? intent : "nothing")}; powers: {PowerList(e)}.\n");
        }
        sb.Append("Hand:\n");
        for (int i = 0; i < hand.Count; i++) sb.Append($"  {i}: {Card(hand[i], PileType.Hand)}\n");
        var held = potions.Select((p, i) => (p, i)).Where(t => t.p != null).ToList();
        if (held.Count > 0)
        {
            sb.Append("Potions: ");
            sb.Append(string.Join("; ", held.Select(t => $"{t.i}: {Text(() => t.p!.Title)} ({Text(() => t.p!.DynamicDescription)})")));
            sb.Append('\n');
        }
        if (choices.Count > 0)
        {
            sb.Append($"Choose {Game.Selector.Min}-{Game.Selector.Max} card(s):\n");
            for (int i = 0; i < choices.Count; i++)
                sb.Append($"  {i}{(Game.Selector.IsSelected(i) ? "*" : "")}: {Card(choices[i], PileType.None)}\n");
        }
        var text = sb.ToString();
        return text.Length > MaxLength ? text[..MaxLength] : text;
    }
}
