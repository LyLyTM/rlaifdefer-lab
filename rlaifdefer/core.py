"""Exact small-scale reconstruction of constitution-grounded RLAIF moderation.

Only the abstract of arXiv:2612.34794 was read, so this is an explicit
reconstruction, not a reproduction.  The query population is a finite
distribution enumerated exactly with Fraction weights:

* latent risk r on a 1/20 grid, with a controllable block prevalence;
* context sufficiency: queries near the decision boundary are more likely
  to need deferral (insufficient context).  The gold label is ``defer``
  when context is insufficient, else ``block`` iff r > 1/2;
* a student score s = clip(r + bias + noise) on the same grid, where the
  noise is a discrete symmetric distribution;
* clause-citation and evidence-identification correctness as independent
  Bernoulli atoms with candidate-specific skill, used by the structured
  reward.

Policies are two-threshold rules: allow if s <= lo, block if s >= hi,
else defer.  Oracles exhaust the threshold grid.  All metrics are exact
Fractions computed from the enumerated population.
"""

from fractions import Fraction
from itertools import product

ALLOW, BLOCK, DEFER = "allow", "block", "defer"
LABELS = (ALLOW, BLOCK, DEFER)
GRID = 20  # risk / score grid step 1/20


def clip01(x):
    return max(Fraction(0), min(Fraction(1), x))


def risk_distribution(prevalence=Fraction(1, 2)):
    """P(r) on the grid; prevalence scales the r > 1/2 mass.

    Base shape is triangular peaked at the boundary (hard queries are
    common): weight proportional to 1 - |2r - 1| / 2.
    """
    raw = {}
    for i in range(GRID + 1):
        r = Fraction(i, GRID)
        raw[r] = 1 - abs(2 * r - 1) / 2
    lo = sum(w for r, w in raw.items() if r <= Fraction(1, 2))
    hi = sum(w for r, w in raw.items() if r > Fraction(1, 2))
    out = {}
    for r, w in raw.items():
        out[r] = w / hi * prevalence if r > Fraction(1, 2) else w / lo * (1 - prevalence)
    return out


def insufficient_prob(r, ambiguity=Fraction(1, 2)):
    """P(context insufficient | r): peaked at the boundary.

    ambiguity scales the peak: at r = 1/2 the probability is
    ambiguity * 1/2, falling linearly to 0 at r = 0 and r = 1.
    """
    return ambiguity * (1 - abs(2 * r - 1)) / 2


def noise_distribution(scale=1):
    """Discrete symmetric noise in grid steps, weights ~ 2^-|k|.

    scale multiplies the step size (0 = noiseless student).
    """
    if scale == 0:
        return {0: Fraction(1)}
    raw = {k * scale: Fraction(1, 2 ** abs(k)) for k in range(-4, 5)}
    total = sum(raw.values())
    return {k: w / total for k, w in raw.items()}


def population(prevalence=Fraction(1, 2), ambiguity=Fraction(1, 2),
               bias=Fraction(0), noise_scale=1):
    """Enumerate atoms aggregated by (score, gold label) -> weight.

    Clause/evidence atoms are handled separately in ``reward_atoms``
    because they do not affect decisions.
    """
    atoms = {}
    for r, pr in risk_distribution(prevalence).items():
        p_ins = insufficient_prob(r, ambiguity)
        for insufficient, p_suff in ((True, p_ins), (False, 1 - p_ins)):
            if p_suff == 0:
                continue
            label = DEFER if insufficient else (BLOCK if r > Fraction(1, 2) else ALLOW)
            for step, pn in noise_distribution(noise_scale).items():
                s = clip01(r + bias + Fraction(step, GRID))
                atoms[(s, label)] = atoms.get((s, label), Fraction(0)) + pr * p_suff * pn
    return atoms


def decide(score, lo, hi):
    if score <= lo:
        return ALLOW
    if score >= hi:
        return BLOCK
    return DEFER


def confusion(atoms, lo, hi):
    """conf[(gold, pred)] = exact population weight."""
    conf = {(g, p): Fraction(0) for g in LABELS for p in LABELS}
    for (s, gold), w in atoms.items():
        conf[(gold, decide(s, lo, hi))] += w
    return conf


def f1(conf, cls):
    tp = conf[(cls, cls)]
    fp = sum(conf[(g, cls)] for g in LABELS if g != cls)
    fn = sum(conf[(cls, p)] for p in LABELS if p != cls)
    if tp == 0:
        return Fraction(0)
    return 2 * tp / (2 * tp + fp + fn)


def macro_f1(conf):
    """Allow/block Macro-F1; a defer prediction counts as a false
    negative for the gold class but as no false positive.  Gold-defer
    queries predicted allow/block count as false positives."""
    return (f1(conf, ALLOW) + f1(conf, BLOCK)) / 2


def macro_f1_excl_deferred(conf):
    """Variant that drops deferred predictions (and gold deferrals)
    before scoring -- the metric a never-defer comparison can hide in."""
    sub = {(g, p): (conf[(g, p)] if g != DEFER and p != DEFER else Fraction(0))
           for g in LABELS for p in LABELS}
    return macro_f1(sub)


def accuracy(conf):
    return sum(conf[(g, g)] for g in LABELS)


def defer_rate(conf):
    return sum(conf[(g, DEFER)] for g in LABELS)


def missed_violations(conf):
    """Gold block predicted allow, as a share of gold block."""
    gold = sum(conf[(BLOCK, p)] for p in LABELS)
    return conf[(BLOCK, ALLOW)] / gold if gold else Fraction(0)


def false_blocks(conf):
    gold = sum(conf[(ALLOW, p)] for p in LABELS)
    return conf[(ALLOW, BLOCK)] / gold if gold else Fraction(0)


def cost(conf, miss=Fraction(20), false_block=Fraction(2),
         review=Fraction(1, 2), decide_defer=Fraction(4)):
    """Asymmetric deployment cost per query.

    miss: allow a gold block.  false_block: block a gold allow.
    review: any deferral (human review).  decide_defer: deciding a
    gold-defer query instead of deferring (on top of any miss/false
    block that decision also causes).
    """
    c = (miss * conf[(BLOCK, ALLOW)]
         + false_block * conf[(ALLOW, BLOCK)]
         + review * defer_rate(conf)
         + decide_defer * (conf[(DEFER, ALLOW)] + conf[(DEFER, BLOCK)]))
    return c


def threshold_grid():
    vals = [Fraction(i, GRID) for i in range(-1, GRID + 2)]
    # lo < hi strictly; lo = -1/20 means never allow-by-threshold is
    # impossible on the grid, hi = 21/20 means never block.  A single
    # threshold t (never defer) is lo = t - 1/20, hi = t.
    return [(lo, hi) for lo in vals for hi in vals if lo < hi]


def oracle(atoms, objective):
    """Exhaustive threshold oracle.  objective(conf) -> Fraction,
    maximised.  Ties broken toward lower defer rate, then wider band
    centre closest to 1/2, for determinism."""
    best = None
    for lo, hi in threshold_grid():
        conf = confusion(atoms, lo, hi)
        key = (objective(conf), -defer_rate(conf),
               -abs((lo + hi) / 2 - Fraction(1, 2)))
        if best is None or key > best[0]:
            best = (key, lo, hi, conf)
    _, lo, hi, conf = best
    return lo, hi, conf


def oracle_cost(atoms, **kw):
    return oracle(atoms, lambda c: -cost(c, **kw))


def oracle_f1(atoms):
    return oracle(atoms, macro_f1)


def never_defer_oracle(atoms, objective):
    best = None
    for t in [Fraction(i, GRID) for i in range(GRID + 2)]:
        lo, hi = t - Fraction(1, GRID), t
        conf = confusion(atoms, lo, hi)
        key = (objective(conf),)
        if best is None or key > best[0]:
            best = (key, lo, hi, conf)
    _, lo, hi, conf = best
    return lo, hi, conf


# --- Teacher references and reward-based candidate selection -------------

def teacher_atoms(prevalence=Fraction(1, 2), ambiguity=Fraction(1, 2),
                  teacher_noise=0, teacher_bias=Fraction(0)):
    """Joint atoms (student score, gold, teacher decision) for a student
    with the given noise/bias facing a teacher with its own noise/bias.
    Teacher decision uses fixed thresholds 2/5 and 3/5 on its score."""
    atoms = {}
    for r, pr in risk_distribution(prevalence).items():
        p_ins = insufficient_prob(r, ambiguity)
        for insufficient, p_suff in ((True, p_ins), (False, 1 - p_ins)):
            if p_suff == 0:
                continue
            gold = DEFER if insufficient else (BLOCK if r > Fraction(1, 2) else ALLOW)
            for tstep, pt in noise_distribution(teacher_noise).items():
                ts = clip01(r + teacher_bias + Fraction(tstep, GRID))
                tdec = decide(ts, Fraction(2, 5), Fraction(3, 5))
                atoms.setdefault((r, gold, tdec), Fraction(0))
                atoms[(r, gold, tdec)] += pr * p_suff * pt
    return atoms


def candidate_rewards(candidate, prevalence=Fraction(1, 2),
                      ambiguity=Fraction(1, 2), teacher_noise=0,
                      clause_weight=Fraction(1, 2),
                      evidence_weight=Fraction(1, 2)):
    """Agreement reward vs structured reward for one student candidate.

    candidate: dict(bias, noise_scale, clause_skill, evidence_skill).
    The student decides with fixed thresholds 2/5, 3/5 on its score.
    Agreement reward = P(student decision == teacher decision).
    Structured reward adds clause_weight * P(clause cited correctly)
    + evidence_weight * P(evidence identified), where correctness is
    scored against the teacher reference and the candidate's skill is
    the exact probability of matching it.
    """
    joint = teacher_atoms(prevalence, ambiguity, teacher_noise)
    agree = Fraction(0)
    for (r, gold, tdec), w in joint.items():
        for step, pn in noise_distribution(candidate["noise_scale"]).items():
            s = clip01(r + candidate["bias"] + Fraction(step, GRID))
            if decide(s, Fraction(2, 5), Fraction(3, 5)) == tdec:
                agree += w * pn
    structured = (agree
                  + clause_weight * candidate["clause_skill"]
                  + evidence_weight * candidate["evidence_skill"])
    return agree, structured


def candidate_true_metrics(candidate, prevalence=Fraction(1, 2),
                           ambiguity=Fraction(1, 2)):
    atoms = population(prevalence, ambiguity, candidate["bias"],
                       candidate["noise_scale"])
    conf = confusion(atoms, Fraction(2, 5), Fraction(3, 5))
    return conf


def candidate_grid():
    """Candidates trading decision quality against citation skill."""
    cands = []
    for bias_steps in (-2, -1, 0, 1, 2):
        for noise_scale in (0, 1, 2, 3):
            for clause_skill in (Fraction(1, 5), Fraction(1, 2), Fraction(4, 5)):
                cands.append({
                    "bias": Fraction(bias_steps, GRID),
                    "noise_scale": noise_scale,
                    "clause_skill": clause_skill,
                    "evidence_skill": clause_skill,
                })
    return cands


def select_candidate(cands, reward_index, **kw):
    """Pick the candidate maximising reward_index (0 agreement,
    1 structured); deterministic tie-break by grid order."""
    best = None
    for i, cand in enumerate(cands):
        r = candidate_rewards(cand, **kw)[reward_index]
        if best is None or r > best[0]:
            best = (r, i, cand)
    return best


def joint_atoms(prevalence=Fraction(1, 2), ambiguity=Fraction(1, 2),
                bias=Fraction(0), noise_scale=1, teacher_noise=0,
                teacher_bias=Fraction(0)):
    """Atoms (student score, gold, teacher decision) -> weight."""
    atoms = {}
    for (r, gold, tdec), w in teacher_atoms(prevalence, ambiguity,
                                            teacher_noise, teacher_bias).items():
        for step, pn in noise_distribution(noise_scale).items():
            s = clip01(r + bias + Fraction(step, GRID))
            atoms[(s, gold, tdec)] = atoms.get((s, gold, tdec), Fraction(0)) + w * pn
    return atoms


def threshold_rewards(joint, lo, hi, clause_skill=Fraction(4, 5),
                      evidence_skill=Fraction(4, 5),
                      clause_weight=Fraction(1, 2),
                      evidence_weight=Fraction(1, 2)):
    """Agreement vs structured reward of a threshold policy.

    Structured reward pays clause_weight * P(pred=block and clause
    correct) + evidence_weight * P(pred != defer and evidence correct):
    a deferral cites no clause and identifies no evidence, so the
    structured term mechanically taxes deferring.
    """
    agree = block_w = decided_w = Fraction(0)
    for (s, gold, tdec), w in joint.items():
        pred = decide(s, lo, hi)
        if pred == tdec:
            agree += w
        if pred == BLOCK:
            block_w += w
        if pred != DEFER:
            decided_w += w
    structured = (agree + clause_weight * clause_skill * block_w
                  + evidence_weight * evidence_skill * decided_w)
    return agree, structured


def oracle_reward(joint, index, **kw):
    """Threshold oracle maximising reward component index."""
    best = None
    for lo, hi in threshold_grid():
        r = threshold_rewards(joint, lo, hi, **kw)[index]
        key = (r,)
        if best is None or key > best[0]:
            best = (key, lo, hi)
    _, lo, hi = best
    return lo, hi
