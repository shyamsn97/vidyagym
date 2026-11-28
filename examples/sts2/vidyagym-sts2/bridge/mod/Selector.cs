// In-combat card choices ("exhaust a card", "choose 1 of 3", "put a card on top of your draw
// pile") go to the game's local card selector. This one parks the choice until the agent answers
// with choose/confirm/skip actions, one decision per step.

using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.TestSupport;

namespace VidyagymSts2;

public sealed class AgentSelector : ICardSelector
{
    TaskCompletionSource<IEnumerable<CardModel>>? _tcs;
    List<CardModel> _options = new();
    readonly SortedSet<int> _selected = new();

    public bool Pending => _tcs != null;
    public int Token { get; private set; }
    public int Min { get; private set; }
    public int Max { get; private set; }
    public IReadOnlyList<CardModel> Options => _options;
    public int SelectedCount => _selected.Count;
    public bool IsSelected(int i) => _selected.Contains(i);

    public Task<IEnumerable<CardModel>> GetSelectedCards(IEnumerable<CardModel> options, int minSelect, int maxSelect)
    {
        var list = options.ToList();
        if (list.Count == 0) return Task.FromResult<IEnumerable<CardModel>>(Array.Empty<CardModel>());
        Abandon();
        _options = list.Take(Game.MaxChoices).ToList();
        Max = Math.Max(1, Math.Min(maxSelect, _options.Count));
        Min = Math.Max(0, Math.Min(minSelect, Max));
        _selected.Clear();
        Token++;
        _tcs = new TaskCompletionSource<IEnumerable<CardModel>>();
        Game.Event("choice_opened", new JsonObject { ["options"] = _options.Count, ["min"] = Min, ["max"] = Max });
        return _tcs.Task;
    }

    public CardRewardSelection GetSelectedCardReward(IReadOnlyList<CardCreationResult> options, IReadOnlyList<CardRewardAlternative> alternatives)
    {
        // Card rewards only appear after a fight, when the episode has ended.
        return default;
    }

    /// Toggle option `i`; a single-pick choice is answered by the pick itself.
    public void Choose(int i)
    {
        if (i < 0 || i >= _options.Count) throw new Exception($"no choice option {i}");
        if (Max == 1)
        {
            _selected.Clear();
            _selected.Add(i);
            Finish();
            return;
        }
        if (!_selected.Remove(i))
        {
            if (_selected.Count >= Max) throw new Exception($"already {Max} selected");
            _selected.Add(i);
        }
    }

    public void Confirm()
    {
        if (_selected.Count < Min || _selected.Count > Max) throw new Exception($"select {Min}..{Max} options first");
        Finish();
    }

    public void Skip()
    {
        if (Min > 0) throw new Exception("this choice cannot be skipped");
        _selected.Clear();
        Finish();
    }

    void Finish()
    {
        var tcs = _tcs;
        var chosen = _selected.Select(i => _options[i]).ToList();
        _tcs = null;
        _options = new List<CardModel>();
        _selected.Clear();
        Min = Max = 0;
        Game.Event("choice_closed", new JsonObject { ["chosen"] = chosen.Count });
        tcs?.TrySetResult(chosen);
    }

    /// Drop an open choice without answering it (the run it belongs to is being torn down).
    public void Abandon()
    {
        _tcs = null;
        _options = new List<CardModel>();
        _selected.Clear();
        Min = Max = 0;
    }
}
