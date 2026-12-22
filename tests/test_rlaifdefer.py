import unittest
from fractions import Fraction as F

from rlaifdefer.core import (
    ALLOW, BLOCK, DEFER, accuracy, candidate_grid, candidate_rewards,
    candidate_true_metrics, confusion, cost, decide, defer_rate,
    false_blocks, insufficient_prob, joint_atoms, macro_f1,
    macro_f1_excl_deferred, missed_violations, never_defer_oracle,
    noise_distribution, oracle, oracle_cost, oracle_f1, oracle_reward,
    population, risk_distribution, select_candidate, threshold_rewards,
)


class TestPopulation(unittest.TestCase):
    def test_weights_sum_to_one(self):
        for prev in (F(1, 10), F(1, 2), F(9, 10)):
            self.assertEqual(sum(population(prevalence=prev).values()), 1)
            self.assertEqual(sum(risk_distribution(prev).values()), 1)

    def test_prevalence_mass(self):
        dist = risk_distribution(F(1, 4))
        hi = sum(w for r, w in dist.items() if r > F(1, 2))
        self.assertEqual(hi, F(1, 4))

    def test_insufficient_peaked_at_boundary(self):
        self.assertEqual(insufficient_prob(F(0)), 0)
        self.assertEqual(insufficient_prob(F(1)), 0)
        self.assertGreater(insufficient_prob(F(1, 2)),
                           insufficient_prob(F(1, 4)))

    def test_noise_symmetric_and_normalised(self):
        for scale in (0, 1, 2, 3):
            dist = noise_distribution(scale)
            self.assertEqual(sum(dist.values()), 1)
            for k, w in dist.items():
                self.assertEqual(dist[-k], w)

    def test_decide(self):
        self.assertEqual(decide(F(1, 5), F(2, 5), F(3, 5)), ALLOW)
        self.assertEqual(decide(F(1, 2), F(2, 5), F(3, 5)), DEFER)
        self.assertEqual(decide(F(4, 5), F(2, 5), F(3, 5)), BLOCK)


class TestOracles(unittest.TestCase):
    def setUp(self):
        self.atoms = population()

    def test_f1_oracle_never_defers(self):
        # Điểm mù thước đo: tối ưu Macro-F1 allow/block chọn defer = 0.
        _, _, conf = oracle_f1(self.atoms)
        self.assertEqual(defer_rate(conf), 0)

    def test_cost_oracle_defers_a_lot(self):
        _, _, conf = oracle_cost(self.atoms)
        self.assertGreater(defer_rate(conf), F(1, 2))
        self.assertEqual(missed_violations(conf), 0)

    def test_f1_excl_deferred_is_gameable(self):
        _, _, conf = oracle(self.atoms, macro_f1_excl_deferred)
        self.assertEqual(macro_f1_excl_deferred(conf), 1)
        self.assertGreater(defer_rate(conf), F(2, 5))
        self.assertLess(macro_f1(conf), F(3, 4))

    def test_never_defer_cost_worse(self):
        _, _, cc = oracle_cost(self.atoms)
        _, _, cn = never_defer_oracle(self.atoms, lambda c: -cost(c))
        self.assertLess(cost(cc), cost(cn))
        self.assertEqual(defer_rate(cn), 0)

    def test_review_price_collapses_defer(self):
        _, _, cheap = oracle_cost(self.atoms, review=F(1, 10))
        _, _, dear = oracle_cost(self.atoms, review=F(3))
        self.assertGreater(defer_rate(cheap), F(9, 10))
        self.assertEqual(defer_rate(dear), 0)

    def test_accuracy_oracle_matches_f1_here(self):
        self.assertEqual(oracle(self.atoms, accuracy)[:2],
                         oracle_f1(self.atoms)[:2])

    def test_more_noise_more_defer_under_cost(self):
        defers = [defer_rate(oracle_cost(population(noise_scale=ns))[2])
                  for ns in (0, 1, 2, 3)]
        self.assertEqual(defers, sorted(defers))
        self.assertGreater(defers[-1], defers[0])


class TestRewards(unittest.TestCase):
    def setUp(self):
        self.atoms = population()
        self.joint = joint_atoms()

    def test_agreement_oracle_equals_sft_thresholds(self):
        # RL đồng thuận không cải thiện gì trên checkpoint SFT.
        self.assertEqual(oracle_reward(self.joint, 0), (F(2, 5), F(3, 5)))

    def test_structured_reward_kills_defer(self):
        lo, hi = oracle_reward(self.joint, 1)
        conf = confusion(self.atoms, lo, hi)
        self.assertEqual(defer_rate(conf), 0)
        sft = confusion(self.atoms, F(2, 5), F(3, 5))
        self.assertGreater(cost(conf), cost(sft))
        self.assertGreater(false_blocks(conf), 5 * false_blocks(sft))

    def test_structured_weight_monotone_defer(self):
        defers = []
        for cw in (F(0), F(1, 4), F(1, 2), F(1)):
            lo, hi = oracle_reward(self.joint, 1, clause_weight=cw,
                                   evidence_weight=cw)
            defers.append(defer_rate(confusion(self.atoms, lo, hi)))
        self.assertEqual(defers, sorted(defers, reverse=True))

    def test_threshold_rewards_bounds(self):
        agree, structured = threshold_rewards(self.joint, F(2, 5), F(3, 5))
        self.assertTrue(0 <= agree <= 1)
        self.assertGreater(structured, agree)

    def test_teacher_bias_inherited(self):
        lo_pos, _ = oracle_reward(joint_atoms(teacher_bias=F(1, 10)), 0)
        lo_neg, _ = oracle_reward(joint_atoms(teacher_bias=F(-1, 10)), 0)
        self.assertLess(lo_pos, lo_neg)

    def test_candidate_selection(self):
        cands = candidate_grid()
        _, _, agree_pick = select_candidate(cands, 0)
        _, _, struct_pick = select_candidate(cands, 1)
        # Cùng chất lượng quyết định; bản có cấu trúc chỉ hơn ở trích dẫn.
        self.assertEqual(agree_pick["bias"], struct_pick["bias"])
        self.assertEqual(agree_pick["noise_scale"],
                         struct_pick["noise_scale"])
        self.assertGreater(struct_pick["clause_skill"],
                           agree_pick["clause_skill"])
        conf = candidate_true_metrics(struct_pick)
        self.assertGreater(macro_f1(conf), F(4, 5))

    def test_candidate_rewards_structured_above_agreement(self):
        for cand in candidate_grid()[::17]:
            agree, structured = candidate_rewards(cand)
            self.assertGreaterEqual(structured, agree)


if __name__ == "__main__":
    unittest.main()
