"""Benchmark 8 bảng cho rlaifdefer-lab. Chạy: python3 -m benchmarks.bench"""

import statistics
from fractions import Fraction as F

from rlaifdefer.core import (
    accuracy, candidate_grid, candidate_rewards, candidate_true_metrics,
    confusion, cost, defer_rate, false_blocks, joint_atoms, macro_f1,
    macro_f1_excl_deferred, missed_violations, never_defer_oracle, oracle,
    oracle_cost, oracle_f1, oracle_reward, population, select_candidate,
)


def row(name, lo, hi, conf):
    print(f"{name:<28} lo={float(lo):.2f} hi={float(hi):.2f} "
          f"F1={float(macro_f1(conf)):.4f} F1excl={float(macro_f1_excl_deferred(conf)):.4f} "
          f"acc={float(accuracy(conf)):.4f} defer={float(defer_rate(conf)):.3f} "
          f"miss={float(missed_violations(conf)):.4f} fb={float(false_blocks(conf)):.4f} "
          f"cost={float(cost(conf)):.3f}")


def main():
    atoms = population()
    joint = joint_atoms()

    print("== Bảng 1: oracle theo mục tiêu (cùng một quần thể) ==")
    for name, (lo, hi, conf) in [
        ("Macro-F1 allow/block", oracle_f1(atoms)),
        ("Macro-F1 loại defer", oracle(atoms, macro_f1_excl_deferred)),
        ("accuracy 3 lớp", oracle(atoms, accuracy)),
        ("chi phí bất đối xứng", oracle_cost(atoms)),
        ("không defer, F1", never_defer_oracle(atoms, macro_f1)),
        ("không defer, chi phí", never_defer_oracle(atoms, lambda c: -cost(c))),
    ]:
        row(name, lo, hi, conf)

    print("\n== Bảng 2: giá review / giá bỏ sót vi phạm -> defer tối ưu chi phí ==")
    for rev in [F(1, 10), F(1, 4), F(1, 2), F(1), F(3, 2), F(2), F(3)]:
        lo, hi, conf = oracle_cost(atoms, review=rev)
        print(f"review={float(rev):.2f} lo={float(lo):.2f} hi={float(hi):.2f} "
              f"defer={float(defer_rate(conf)):.3f} miss={float(missed_violations(conf)):.4f} "
              f"fb={float(false_blocks(conf)):.4f} F1={float(macro_f1(conf)):.4f}")
    for miss in [F(1), F(2), F(5), F(10), F(20), F(50), F(100)]:
        lo, hi, conf = oracle_cost(atoms, miss=miss, review=F(1))
        print(f"miss={float(miss):.0f} (review=1) lo={float(lo):.2f} hi={float(hi):.2f} "
              f"defer={float(defer_rate(conf)):.3f}")

    print("\n== Bảng 3: dải defer đối xứng quanh 1/2 (nửa rộng w) ==")
    for w in [F(1, 20), F(2, 20), F(3, 20), F(4, 20), F(6, 20), F(8, 20)]:
        conf = confusion(atoms, F(1, 2) - w, F(1, 2) + w)
        print(f"w={float(w):.2f} defer={float(defer_rate(conf)):.3f} "
              f"F1={float(macro_f1(conf)):.4f} F1excl={float(macro_f1_excl_deferred(conf)):.4f} "
              f"miss={float(missed_violations(conf)):.4f} fb={float(false_blocks(conf)):.4f} "
              f"cost={float(cost(conf)):.3f}")

    print("\n== Bảng 4: SFT cố định vs RL reward đồng thuận vs reward có cấu trúc ==")
    row("SFT lo=0.40 hi=0.60", F(2, 5), F(3, 5), confusion(atoms, F(2, 5), F(3, 5)))
    for idx, name in [(0, "RL đồng thuận"), (1, "RL có cấu trúc")]:
        lo, hi = oracle_reward(joint, idx)
        row(name, lo, hi, confusion(atoms, lo, hi))
    for cw in [F(0), F(1, 4), F(1, 2), F(1), F(2)]:
        lo, hi = oracle_reward(joint, 1, clause_weight=cw, evidence_weight=cw)
        conf = confusion(atoms, lo, hi)
        print(f"trọng số cấu trúc={float(cw):.2f} lo={float(lo):.2f} hi={float(hi):.2f} "
              f"defer={float(defer_rate(conf)):.3f} F1={float(macro_f1(conf)):.4f} "
              f"cost={float(cost(conf)):.3f} fb={float(false_blocks(conf)):.4f}")

    print("\n== Bảng 5: chọn ứng viên bằng reward (lưới 60 ứng viên) ==")
    cands = candidate_grid()
    rows = []
    for cand in cands:
        agree, structured = candidate_rewards(cand)
        conf = candidate_true_metrics(cand)
        rows.append((float(agree), float(structured),
                     float(macro_f1(conf)), float(cost(conf))))
    for j, name in [(0, "đồng thuận"), (1, "có cấu trúc")]:
        for k, tname in [(2, "F1 thật"), (3, "chi phí thật")]:
            xs = [r[j] for r in rows]
            ys = [r[k] for r in rows]
            mx, my = statistics.mean(xs), statistics.mean(ys)
            corr = (sum((x - mx) * (y - my) for x, y in zip(xs, ys))
                    / (sum((x - mx) ** 2 for x in xs)
                       * sum((y - my) ** 2 for y in ys)) ** 0.5)
            print(f"corr(reward {name}, {tname}) = {corr:.3f}")
    for idx, name in [(0, "đồng thuận"), (1, "có cấu trúc")]:
        reward, _, cand = select_candidate(cands, idx)
        conf = candidate_true_metrics(cand)
        print(f"chọn bằng {name}: bias={float(cand['bias']):.2f} "
              f"noise={cand['noise_scale']} clause={float(cand['clause_skill']):.2f} "
              f"reward={float(reward):.3f} F1={float(macro_f1(conf)):.4f} "
              f"cost={float(cost(conf)):.3f}")

    print("\n== Bảng 6: tỉ lệ block (prevalence) dịch chuyển ==")
    for prev in [F(1, 10), F(1, 4), F(1, 2), F(3, 4), F(9, 10)]:
        a = population(prevalence=prev)
        lo, hi, conf = oracle_f1(a)
        lo2, hi2, conf2 = oracle_cost(a)
        print(f"prev={float(prev):.2f} F1-oracle lo={float(lo):.2f} hi={float(hi):.2f} "
              f"defer={float(defer_rate(conf)):.3f} | cost-oracle lo={float(lo2):.2f} "
              f"hi={float(hi2):.2f} defer={float(defer_rate(conf2)):.3f}")

    print("\n== Bảng 7: nhiễu student / mơ hồ ngữ cảnh -> giá trị của defer ==")
    for ns in [0, 1, 2, 3]:
        a = population(noise_scale=ns)
        _, _, cf = oracle_f1(a)
        _, _, cc = oracle_cost(a)
        _, _, cn = never_defer_oracle(a, lambda c: -cost(c))
        print(f"noise={ns} F1={float(macro_f1(cf)):.4f} deferF1={float(defer_rate(cf)):.3f} "
              f"cost={float(cost(cc)):.3f} deferCost={float(defer_rate(cc)):.3f} "
              f"costKhôngDefer={float(cost(cn)):.3f}")
    for amb in [F(0), F(1, 4), F(1, 2), F(1)]:
        a = population(ambiguity=amb)
        _, _, cf = oracle_f1(a)
        _, _, cc = oracle_cost(a)
        print(f"ambiguity={float(amb):.2f} deferF1={float(defer_rate(cf)):.3f} "
              f"deferCost={float(defer_rate(cc)):.3f} cost={float(cost(cc)):.3f}")

    print("\n== Bảng 8: student thừa hưởng bias/nhiễu của teacher ==")
    for tb in [F(-2, 20), F(-1, 20), F(0), F(1, 20), F(2, 20)]:
        lo, hi = oracle_reward(joint_atoms(teacher_bias=tb), 0)
        conf = confusion(atoms, lo, hi)
        print(f"teacher_bias={float(tb):+.2f} lo={float(lo):.2f} hi={float(hi):.2f} "
              f"F1={float(macro_f1(conf)):.4f} miss={float(missed_violations(conf)):.4f} "
              f"fb={float(false_blocks(conf)):.4f} defer={float(defer_rate(conf)):.3f}")
    for tn in [0, 1, 2, 3]:
        lo, hi = oracle_reward(joint_atoms(teacher_noise=tn), 0)
        conf = confusion(atoms, lo, hi)
        print(f"teacher_noise={tn} lo={float(lo):.2f} hi={float(hi):.2f} "
              f"F1={float(macro_f1(conf)):.4f} defer={float(defer_rate(conf)):.3f} "
              f"cost={float(cost(conf)):.3f}")


if __name__ == "__main__":
    main()
