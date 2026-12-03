"""Observation-only baseline for sts2/boss: powers first, block when threatened, otherwise attack."""

ATTACK, SKILL, POWER = 1, 2, 3  # card type column of state["hand"]
ANY_ENEMY = 2


def make_policy(env):
    def act(kind, index=0, target=0):
        return env.encode({"kind": kind, "index": index, "target": target})

    def policy(obs):
        s = obs["state"]
        phase = int(s["phase"])
        if phase == 3:  # card choice
            if int(s["choice_selected"]) >= max(1, int(s["choice_min"])) and int(s["choice_max"]) > 1:
                return act(5)
            for i in range(int(s["choice_count"])):
                if not int(s["choice"][i][2]):
                    return act(4, i)
            return act(5)
        if phase != 1:
            return act(0)
        enemies = [(int(e[1]), i) for i, e in enumerate(s["enemies"]) if int(e[2]) > 0 and int(e[1]) > 0 and int(e[4])]
        target = min(enemies)[1] if enemies else 0
        incoming = sum(int(e[6]) * max(1, int(e[7])) for e in s["enemies"] if int(e[1]) > 0 and int(e[5]) == 1)
        need_block = incoming > int(s["block"])
        hand = [(i, c) for i, c in enumerate(s["hand"]) if int(c[0]) and int(c[4])]
        def pick(types):
            for i, c in hand:
                if int(c[6]) in types:
                    return act(1, i, target if int(c[5]) == ANY_ENEMY else 0)
            return None
        for order in ([(POWER,), (SKILL,), (ATTACK,)] if need_block else [(POWER,), (ATTACK,), (SKILL,)]):
            a = pick(order)
            if a is not None:
                return a
        for i, c in hand:
            return act(1, i, target if int(c[5]) == ANY_ENEMY else 0)
        potions = [i for i, p in enumerate(s["potions"]) if int(p[0]) and int(p[1])]
        if potions and int(s["hp"]) * 3 < int(s["max_hp"]):
            i = potions[0]
            return act(3, i, target if int(s["potions"][i][2]) else 0)
        return act(2)

    return policy
