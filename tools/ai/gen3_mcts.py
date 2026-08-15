"""MCTS teacher for Gen 3 battles.

Same shape as the Gen 1 teacher and for the same two reasons - simultaneous
moves rule out alternating UCT, and heavy stochasticity rules out enumerating
chance nodes - so this is open-loop decoupled MCTS with optional regret
matching. What changes for Gen 3:

  * **The field is part of the state.** Weather, screens, Safeguard and Spikes
    persist across turns and across switches, so they are cloned with the teams
    and folded into the transposition key. A search that forgets the weather it
    just set will not value Sunny Day.
  * **Nine root actions instead of six.** A full 6v6 team gives four moves and
    five switch targets. With a fixed iteration budget that is a real dilution,
    which is why the prior below matters more here than it did in Gen 1.
  * **The prior understands items and abilities**, because expected damage now
    depends on both.

Values are from the enemy's perspective: +1 win, -1 loss, HP differential at
the depth cap.
"""
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen3_battle as BT
import gen3_data as D

C_UCB = 1.2
# 40, not the Gen 1 value of 12. Measured on a 40-battle pool against a fixed
# opponent, with the teacher played directly rather than distilled:
#
#     greedy                     25.0%
#     status                     27.5%
#     MCTS iters=200 depth=12    17.5%   <- the Gen 1 defaults
#     MCTS iters=200 depth=40    22.5%
#     MCTS iters=800 depth=12    25.0%
#     MCTS iters=800 depth=40    27.5%
#
# Both knobs matter and neither is sufficient alone. The head here has nine
# root actions against Gen 1's six, so the same budget buys noticeably less;
# and in a position the enemy is losing, a 12-turn rollout almost never reaches
# a terminal state, so every leaf returns the same heuristic estimate and the
# root distribution is mostly noise.
ROLLOUT_DEPTH = 40
WIN_DISCOUNT = 0.98
SELF_HP_WEIGHT = 0.5


def state_signature(E, P, field):
    """Compact but complete-enough state key for transpositions.

    HP is bucketed to eighths so nearby damage rolls share evidence. Everything
    that changes which action is correct - status and its counters, all seven
    stage values, the held item (a consumed berry is a different position), the
    current ability (Trace and Skill Swap rewrite it), and the whole field -
    stays distinct.
    """
    def mon_sig(m):
        st = m.get('stages', {})
        return (m['species'], m['hp'] * 8 // max(1, m['maxhp']), m['status'],
                m.get('sleep_turns', 0), m.get('toxic_counter', 0),
                m.get('item', 0), m.get('ability', 0),
                m.get('substitute', 0), m.get('confusion', 0),
                tuple(st.get(k, 0) for k in range(8)))

    def side_sig(side):
        return (side.active, tuple(mon_sig(m) for m in side.mons))

    fsig = (field['weather'],
            tuple((s['reflect'] > 0, s['light_screen'] > 0,
                   s['safeguard'] > 0, s['spikes']) for s in field['sides']))
    return side_sig(E), side_sig(P), fsig


def _rm_strategy(regret):
    tot = sum(r for r in regret if r > 0.0)
    if tot <= 0.0:
        u = 1.0 / len(regret)
        return [u] * len(regret)
    return [(r / tot if r > 0.0 else 0.0) for r in regret]


def _sample(strategy, rng):
    r, acc = rng.random(), 0.0
    for i, p in enumerate(strategy):
        acc += p
        if r <= acc:
            return i
    return len(strategy) - 1


# How strongly a node's prior biases its opening play. Regret matching plays in
# proportion to positive regret, so seeding the regret vector with the prior
# makes the search *start* from the heuristic's opinion and move away only as
# evidence accumulates. 2.0 is roughly "worth two iterations of evidence" and is
# deliberately weak: the prior is a cheap damage estimate, not an oracle.
PRIOR_STRENGTH = 2.0

# How much of the root prior is reserved for the baseline policy's own choice.
# The search is trying to improve on `StatusBrain`; starting from that policy's
# opinion means it refines a known-good action instead of rediscovering it, and
# the budget goes on finding exceptions rather than on relearning the rule.
BASELINE_PRIOR = 0.60

# How much better a deviating action's mean value must be before the search is
# allowed to override the baseline. Expressed in the same units as the leaf
# value, which spans [-1, 1]. Without this the search happily swaps a known-good
# action for one that scored marginally higher on a handful of noisy rollouts,
# which is exactly how a teacher ends up *below* the policy it samples from.
DEVIATION_MARGIN = 0.05
MIN_DEVIATION_VISITS = 8


class Node:
    __slots__ = ('kids', 'ne', 'np', 'we', 'wp', 'n', 'eacts', 'pacts', 're',
                 'rp', 'prior')

    def __init__(self, eacts, pacts):
        self.eacts, self.pacts = eacts, pacts
        self.ne = [0] * len(eacts)
        self.np = [0] * len(pacts)
        self.we = [0.0] * len(eacts)
        self.wp = [0.0] * len(pacts)
        self.re = [0.0] * len(eacts)
        self.rp = [0.0] * len(pacts)
        self.n = 0
        self.kids = {}
        self.prior = None

    def seed_prior(self, prior):
        """Bias this node toward a cheap heuristic's opinion.

        This is the fix for a defect that made the prior dead code: it was only
        consulted on the `opponent_model` path, which is off by default, so
        every search with regret matching - which is to say every search that
        generated training data - explored nine root actions uniformly with no
        domain knowledge at all. With that many actions and a few hundred
        iterations, uniform exploration is close to noise.

        Seeding the regret vector works for both selection rules, unlike the
        PUCT exploration term it replaces, which only applied to one.

        MEASURED: fixing this was worth approximately nothing. On a 200-battle
        pool the teacher scored 21.5% without the prior and 21.0% with it - the
        same within noise, and with longer battles. The leaf evaluation, not
        this, is what moved the teacher off its floor. Kept because it is
        correct and nearly free, not because it helped.
        """
        if not prior or len(prior) != len(self.re):
            return
        self.prior = prior
        mean = sum(prior) / len(prior)
        for i, p in enumerate(prior):
            self.re[i] = (p - mean) * PRIOR_STRENGTH

    def select(self, rng):
        def pick(counts, wins, sign):
            if self.n == 0:
                return rng.randrange(len(counts))
            best, bv = 0, -1e18
            logn = math.log(self.n + 1)
            for i, c in enumerate(counts):
                if c == 0:
                    return i
                explore = C_UCB * math.sqrt(logn / c)
                if self.prior is not None and len(self.prior) == len(counts):
                    explore *= (0.25 + self.prior[i])
                v = sign * (wins[i] / c) + explore
                if v > bv:
                    best, bv = i, v
            return best
        return pick(self.ne, self.we, 1.0), pick(self.np, self.wp, -1.0)

    def select_enemy(self, rng, prior=None):
        """PUCT over the enemy's actions only.

        With nine root actions and a few hundred iterations, uniform
        exploration gives each switch target ~30 visits - not enough to
        distinguish them. The prior concentrates the budget on the handful that
        a cheap heuristic already rates.
        """
        if self.n == 0:
            return rng.randrange(len(self.ne))
        best, bv = 0, -1e18
        logn = math.log(self.n + 1)
        for i, c in enumerate(self.ne):
            if c == 0:
                return i
            explore = C_UCB * math.sqrt(logn / c)
            if prior is not None:
                explore *= (0.25 + prior[i])
            v = self.we[i] / c + explore
            if v > bv:
                best, bv = i, v
        return best

    def select_rm(self, rng):
        for i, c in enumerate(self.ne):
            if c == 0:
                return i, _sample(_rm_strategy(self.rp), rng)
        for j, c in enumerate(self.np):
            if c == 0:
                return _sample(_rm_strategy(self.re), rng), j
        return (_sample(_rm_strategy(self.re), rng),
                _sample(_rm_strategy(self.rp), rng))

    def update(self, ei, pi, value):
        self.n += 1
        self.ne[ei] += 1
        self.np[pi] += 1
        self.we[ei] += value
        self.wp[pi] += value

    def update_rm(self, ei, pi, value):
        self.update(ei, pi, value)
        se, sp = _rm_strategy(self.re), _rm_strategy(self.rp)
        qe = [self.we[i] / self.ne[i] if self.ne[i] else 0.0
              for i in range(len(self.ne))]
        qp = [-self.wp[i] / self.np[i] if self.np[i] else 0.0
              for i in range(len(self.np))]
        ve = sum(s * q for s, q in zip(se, qe))
        vp = sum(s * q for s, q in zip(sp, qp))
        for i in range(len(self.re)):
            self.re[i] += qe[i] - ve
        for i in range(len(self.rp)):
            self.rp[i] += qp[i] - vp


def terminal_value(E, P, turns=0):
    """Wins are discounted by how long they took; losses are not.

    Discounting both would make a delayed loss better than an immediate one,
    which is a direct incentive to stall - and Gen 3 gives far more ways to
    stall than Gen 1 did (Protect, Substitute, Leftovers, Toxic, Wish).
    """
    e, p = len(E.alive()), len(P.alive())
    if p == 0 and e > 0:
        return WIN_DISCOUNT ** turns
    if e == 0 and p > 0:
        return -1.0
    if e == 0 and p == 0:
        return 0.0
    return None


def _hp_fraction(team):
    tot = sum(m['maxhp'] for m in team.mons)
    return sum(m['hp'] for m in team.mons) / max(1, tot)


def _active_matchup(E, P, field):
    """How the current active pairing trades: log-ratio of best damage each way.

    Bounded and signed, so a favourable matchup is positive and a hopeless one
    negative. This is the term that lets the search value a *position* rather
    than only a health total - without it, switching into a wall and switching
    into a counter look identical at the leaf.
    """
    import math as _m
    me, foe = E.cur, P.cur
    if me['hp'] <= 0 or foe['hp'] <= 0:
        return 0.0
    out = max((BT.expected_damage(D.MOVES[mv], me, foe, field)
               for mv in me['moves']), default=0.0)
    inc = max((BT.expected_damage(D.MOVES[mv], foe, me, field)
               for mv in foe['moves']), default=0.0)
    # turns-to-kill each way is the decision-relevant quantity, not raw damage
    t_out = foe['hp'] / max(1e-6, out)
    t_inc = me['hp'] / max(1e-6, inc)
    return max(-1.0, min(1.0, _m.log((t_inc + 1e-6) / (t_out + 1e-6)) / 2.0))


_STATUS_COST = {'slp': 0.30, 'frz': 0.30, 'par': 0.15,
                'tox': 0.15, 'brn': 0.12, 'psn': 0.10}


def _status_term(team):
    """A statused active Pokemon is worth less than its HP bar suggests."""
    m = team.cur
    return _STATUS_COST.get(m.get('status'), 0.0) if m['hp'] > 0 else 0.0


def _red_progress(E, P):
    """The Gen 1 teacher's leaf value, unchanged.

        lost(P) - 0.5 * lost(E)

    The asymmetry is the point and it is easy to miss: damage dealt to the
    player counts at full weight, damage taken at half. That is an aggression
    bias. A symmetric form scores "preserve my HP" and "damage theirs" equally,
    so trading evenly looks neutral and stalling looks safe - and the Gen 3
    teacher built that way stalled, where this one did not.

    It also removes the incentive to heal: Recover leaves the first term
    untouched, so it cannot look like progress.
    """
    def lost(t):
        tot = sum(m['maxhp'] for m in t.mons)
        return 1.0 - sum(m['hp'] for m in t.mons) / max(1, tot)
    return lost(P) - SELF_HP_WEIGHT * lost(E)


def heuristic_value(E, P, field=None, mode='red_plus'):
    """A static estimate of the eventual result, in roughly [-1, 1].

    Three forms, selectable so they can be compared rather than argued about:

      'red'       exactly the Gen 1 teacher's value. Asymmetric progress only.
      'gen3'      symmetric HP difference plus Gen 3 terms (alive count, active
                  matchup, status). Measured better than HP alone, but it is
                  symmetric and the teacher built on it never beat its own
                  rollout policy.
      'red_plus'  the Gen 1 asymmetry *plus* the Gen 3 terms - the aggression
                  bias that worked in Gen 1, extended with the state Gen 3 added.

    `red_plus` is the default because the Gen 1 asymmetry is the one part of
    that pipeline with a track record, and nothing in the Gen 3 rewrite
    reproduced it.
    """
    field = field or BT.new_field()

    def hp_frac(t):
        tot = sum(m['maxhp'] for m in t.mons)
        return sum(m['hp'] for m in t.mons) / max(1, tot)

    def alive_frac(t):
        return len(t.alive()) / max(1, len(t.mons))

    if mode == 'red':
        return max(-1.0, min(1.0, _red_progress(E, P)))

    alive = alive_frac(E) - alive_frac(P)
    matchup = _active_matchup(E, P, field)
    status = _status_term(P) - _status_term(E)

    if mode == 'gen3':
        hp = hp_frac(E) - hp_frac(P)
        v = 0.55 * hp + 0.25 * alive + 0.15 * matchup + 0.05 * status
    else:                                  # red_plus
        v = (0.55 * _red_progress(E, P) + 0.25 * alive
             + 0.15 * matchup + 0.05 * status)
    return max(-1.0, min(1.0, v))


def rollout(E, P, field, brain, rng, depth=ROLLOUT_DEPTH, turns=0,
            leaf='red_plus'):
    for _ in range(depth):
        v = terminal_value(E, P, turns)
        if v is not None:
            return v
        ea = brain.choose(E, P, field, rng)
        pa = brain.choose(P, E, field, rng)
        turns += 1
        if not BT.step(E, P, ea, pa, field, rng):
            break
    v = terminal_value(E, P, turns)
    return v if v is not None else heuristic_value(E, P, field, leaf)


class MCTSBrain:
    """Chooses the enemy's action by open-loop decoupled MCTS."""
    label = 'MCTS'

    def __init__(self, iterations=300, rollout_brain=None, allow_switch=True,
                 seed=0, regret_matching=False, rollout_depth=ROLLOUT_DEPTH,
                 opponent_model=False, use_prior=True, state_keyed=False,
                 reuse_tree=False, baseline_anchor=True,
                 leaf='red_plus'):
        self.iterations = iterations
        self.rollout_brain = rollout_brain
        self.allow_switch = allow_switch
        self.rng = random.Random(seed)
        # Decoupled UCB by default, not regret matching. Regret matching is the
        # better-motivated rule for a simultaneous-move game - it converges to a
        # Nash equilibrium where UCB converges to a fixed point that a reply can
        # exploit - and the Gen 3 rewrite switched to it on that reasoning alone.
        # Measured on 150 battles it costs about 3 points, consistently, across
        # two different leaf values:
        #
        #     red leaf       RM 20.7%   UCB 23.3%
        #     red_plus leaf  RM 21.3%   UCB 24.7%
        #
        # The Gen 1 teacher used UCB and it is what the results here came from.
        # Theory lost to measurement; keep UCB unless a larger sample overturns
        # this.
        self.regret_matching = regret_matching
        self.rollout_depth = rollout_depth
        self.opponent_model = opponent_model
        self.use_prior = use_prior
        # Anchor the search on the rollout policy: prior mass on its choice, and
        # a margin it must clear before the search may deviate. Turn off to
        # measure what the anchoring is worth.
        self.baseline_anchor = baseline_anchor
        # Which leaf value to use; see heuristic_value().
        self.leaf = leaf
        self._last_baseline = None
        self.state_keyed = state_keyed
        self.reuse_tree = reuse_tree and state_keyed
        self._state_nodes = {}

    def reset_tree(self):
        self._state_nodes.clear()

    def _node_for_state(self, side, other, field):
        sig = state_signature(side, other, field)
        eacts = BT.legal_actions(side, self.allow_switch)
        pacts = BT.legal_actions(other, self.allow_switch)
        node = self._state_nodes.get(sig)
        if node is not None and node.eacts == eacts and node.pacts == pacts:
            return node, False
        node = Node(eacts, pacts)
        self._state_nodes[sig] = node
        return node, True

    def _prior(self, E, P, field, node, baseline_act=None):
        """Cheap preference over the enemy's actions, normalised to sum to 1.

        Switching is rated by how much better the incoming Pokemon's best move
        is than the current one's - in Gen 3 a switch is often the correct
        answer to an ability or a type wall, so a flat low prior on every switch
        (as in the Gen 1 version) systematically under-searches them.
        """
        me = E.cur
        cur_best = max((BT.expected_damage(D.MOVES[mv], me, P.cur, field)
                        for mv in me['moves']), default=0.0)
        vals = []
        for a in node.eacts:
            if isinstance(a, tuple):
                cand = E.mons[a[1]]
                cand_best = max((BT.expected_damage(D.MOVES[mv], cand, P.cur, field)
                                 for mv in cand['moves']), default=0.0)
                vals.append(0.10 + max(0.0, cand_best - cur_best))
            elif a < len(me['moves']):
                vals.append(0.15 + BT.expected_damage(
                    D.MOVES[me['moves'][a]], me, P.cur, field))
            else:
                vals.append(0.0)
        tot = sum(vals) or 1.0
        prior = [v / tot for v in vals]

        # Reserve most of the prior for whatever the baseline policy would do.
        # This is the difference between "search from scratch and hope to match
        # the heuristic" and "search for improvements on the heuristic". The
        # former measured *below* the heuristic; see nn_teacher_gate_g3.py.
        if baseline_act is not None:
            try:
                bi = node.eacts.index(baseline_act)
            except ValueError:
                return prior
            prior = [(1.0 - BASELINE_PRIOR) * p for p in prior]
            prior[bi] += BASELINE_PRIOR
        return prior

    def search(self, side, other, field):
        root_e = BT.legal_actions(side, self.allow_switch)
        root_p = BT.legal_actions(other, self.allow_switch)
        if self.reuse_tree:
            root, fresh = self._node_for_state(side, other, field)
        else:
            root, fresh = Node(root_e, root_p), True
        baseline_act = None
        if self.baseline_anchor and self.rollout_brain is not None:
            try:
                baseline_act = self.rollout_brain.choose(side, other, field,
                                                         self.rng)
            except Exception:                       # noqa: BLE001
                baseline_act = None
        if fresh and self.use_prior and root.prior is None:
            root.seed_prior(self._prior(side, other, field, root, baseline_act))
        self._last_baseline = baseline_act

        for _ in range(self.iterations):
            E, P = BT.clone_team(side), BT.clone_team(other)
            F = BT.clone_field(field)
            path, node, depth = [], root, 0
            while True:
                if self.opponent_model:
                    pact = self.rollout_brain.choose(P, E, F, self.rng)
                    try:
                        pi = node.pacts.index(pact)
                    except ValueError:
                        pi = 0
                    prior = self._prior(E, P, F, node) if self.use_prior else None
                    ei = node.select_enemy(self.rng, prior)
                elif self.regret_matching:
                    ei, pi = node.select_rm(self.rng)
                else:
                    ei, pi = node.select(self.rng)
                path.append((node, ei, pi))
                alive = BT.step(E, P, node.eacts[ei], node.pacts[pi], F, self.rng)
                depth += 1
                v = terminal_value(E, P, depth)
                if v is not None or not alive or (self.reuse_tree and depth >= 24):
                    value = v if v is not None else heuristic_value(E, P, F, self.leaf)
                    break
                key = ((ei, pi, state_signature(E, P, F)) if self.state_keyed
                       else (ei, pi))
                kid = node.kids.get(key)
                if kid is None:
                    if self.reuse_tree:
                        kid, new = self._node_for_state(E, P, F)
                    else:
                        kid = Node(BT.legal_actions(E, self.allow_switch),
                                   BT.legal_actions(P, self.allow_switch))
                        new = True
                    node.kids[key] = kid
                    if new:
                        if self.use_prior and kid.prior is None:
                            kid.seed_prior(self._prior(E, P, F, kid))
                        value = rollout(E, P, F, self.rollout_brain, self.rng,
                                        depth=self.rollout_depth, turns=depth,
                                        leaf=self.leaf)
                        break
                node = kid
                # A faint or a Disable mid-descent changes the action space, and
                # a cached node's action list then names actions the current
                # Pokemon does not have. Comparing lengths is not enough - a
                # four-move mon with no bench and a two-move mon with two live
                # benchmates both give four actions with entirely different
                # meanings. Compare the lists themselves, on both sides.
                if (node.eacts != BT.legal_actions(E, self.allow_switch)
                        or node.pacts != BT.legal_actions(P, self.allow_switch)):
                    value = rollout(E, P, F, self.rollout_brain, self.rng,
                                    depth=self.rollout_depth, turns=depth,
                                    leaf=self.leaf)
                    break
            for nd, ei, pi in path:
                if self.regret_matching:
                    nd.update_rm(ei, pi, value)
                else:
                    nd.update(ei, pi, value)
        return root, root_e

    def _guarded_best(self, root, root_e):
        """The search's choice, unless it cannot justify leaving the baseline.

        Open-loop MCTS over nine actions with a few hundred noisy rollouts will
        regularly rank some action fractionally above the baseline's on a
        handful of visits. Acting on that is how a teacher ends up *worse* than
        the policy it samples from - which is exactly what happened here: the
        search scored 18.3% against a greedy baseline's 28.3%.

        So deviating requires evidence: the alternative must have been visited
        enough times to mean something, and its mean value must clear the
        baseline's by a margin. Otherwise the baseline's action stands.

        MEASURED: this did not help. On a 150-battle pool the teacher scored
        18.0% with anchoring and 18.7% without - the same within noise, with
        identical turn counts (9.2 against 9.0). An earlier 40-battle reading
        appeared to show anchoring cutting battle length from 13 turns to 6;
        that did not survive the larger sample. Kept because the reasoning is
        sound and the cost is negligible, but it is not the fix, and it is the
        third plausible-sounding change here to measure as no better.

        Returns (index, deviated).
        """
        best = max(range(len(root_e)), key=lambda i: root.ne[i])
        base_act = self._last_baseline
        if not self.baseline_anchor or base_act is None:
            return best, False
        try:
            bi = root_e.index(base_act)
        except ValueError:
            return best, False
        if bi == best:
            return best, False

        q = lambda i: (root.we[i] / root.ne[i]) if root.ne[i] else -1e18
        if root.ne[best] < MIN_DEVIATION_VISITS:
            return bi, False
        if q(best) < q(bi) + DEVIATION_MARGIN:
            return bi, False
        return best, True

    def choose(self, side, other, field, rng):
        acts = BT.legal_actions(side, self.allow_switch)
        if len(acts) <= 1:
            return acts[0] if acts else 0
        root, root_e = self.search(side, other, field)
        best, _ = self._guarded_best(root, root_e)
        return root_e[best]

    def action_values(self, side, other, field):
        """Per-action mean value from the full tree. Unvisited actions return
        None so training can mask them instead of learning a fabricated zero."""
        root, root_e = self.search(side, other, field)
        return [(root.we[i] / root.ne[i]) if root.ne[i] else None
                for i in range(len(root_e))], root_e

    def visit_policy(self, side, other, field):
        """Normalised root visit counts - the robust training target.

        Mean action values are unusable as labels for actions the search
        dislikes: they get ~1 visit, so one lucky rollout reports a high value
        for an obviously bad move. A move explored once out of 800 gets a
        near-zero visit target whatever that rollout returned.

        The deviation guard is applied here too. If it is only applied in
        `choose`, the recorded labels describe a policy the teacher does not
        actually play, and the distilled network learns the unguarded one.
        """
        root, root_e = self.search(side, other, field)
        counts = list(root.ne)
        best, deviated = self._guarded_best(root, root_e)
        if self.baseline_anchor and not deviated:
            # Move the label mass onto the action the teacher would really pick.
            top = max(range(len(counts)), key=lambda i: counts[i])
            if top != best:
                counts[best], counts[top] = counts[top], counts[best]
        tot = sum(counts) or 1
        return [c / tot for c in counts], root_e
