"""r5_facet_failure_sensitivity.py — 設計図129 §3 A-5（R5: facet の失敗感度）。
実行: ulimit -v 4000000; timeout 600 /usr/bin/python3 r5_facet_failure_sensitivity.py
入力:
  ${PROJECT_ROOT}/fcc-surface/runs/20261111_coarse-epa-trainseed-rep/results/regression_s42.json（V.lost_t :353-370、lost.lost_breakdown :384-418、per_target_counts :432-）
  ${PROJECT_ROOT}/fcc-surface/paper/jjap-pt-surface/scratch/n54_facet_15targets.json（counts_by_target、:200 付近 lost_total）
出力: results/r5_facet_failure_sensitivity.csv, .md
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as c

F_REG = c.FS + "/runs/20261111_coarse-epa-trainseed-rep/results/regression_s42.json"
F_N54 = c.FS + "/paper/jjap-pt-surface/scratch/n54_facet_15targets.json"
FACETS = ("111", "100", "110")


def main():
    reg = json.load(open(F_REG))
    n54 = json.load(open(F_N54))
    lost_t = reg["V"]["lost_t"]
    bd = reg["lost"]["lost_breakdown"]
    k_known = bd["facet_known_but_no_EPA_post(10a未収束・範囲外除外・欠損)"]
    k_unknown = bd["facet_unknown_or_not_ok"]
    ptc = reg["per_target_counts"]
    cbt = n54["counts_by_target"]
    targets = n54["targets"]
    out = []
    changed = 0
    for t in targets:
        cc = cbt[t]
        req = cc["requested"]
        lost = cc["lost"]
        # 突き合わせ（不一致は ValueError）
        if lost_t[t] != lost:
            raise ValueError("lost が両ファイルで違う: %s regression=%s n54=%s" % (t, lost_t[t], lost))
        if k_known[t] + k_unknown[t] != lost:
            raise ValueError("lost_breakdown の合計が lost と違う: " + t)
        for f in FACETS:
            if ptc[t][f] != cc[f]:
                raise ValueError("facet 件数が両ファイルで違う: %s %s regression=%s n54=%s" % (t, f, ptc[t][f], cc[f]))
        kept = sum(cc[f] for f in FACETS)
        if kept + lost != req:
            raise ValueError("kept + lost != requested: " + t)
        # (a) 失敗を除外: 分母 = kept
        a = {f: cc[f] / kept for f in FACETS}
        # (b) 失敗を unassigned として分母に入れる: 分母 = requested
        b = {f: cc[f] / req for f in FACETS}
        b["unassigned"] = lost / req
        maj_a = max(FACETS, key=lambda f: (cc[f], f))
        cand = list(FACETS) + ["unassigned"]
        cnt_b = {f: cc[f] for f in FACETS}
        cnt_b["unassigned"] = lost
        maj_b = max(cand, key=lambda f: (cnt_b[f], f))
        srt = sorted((cc[f] for f in FACETS), reverse=True)
        ch = maj_a != maj_b
        changed += int(ch)
        out.append([t, req, lost, k_known[t], k_unknown[t], cc["111"], cc["100"], cc["110"],
                    "%.4f" % a["111"], "%.4f" % a["100"], "%.4f" % a["110"],
                    "%.4f" % b["111"], "%.4f" % b["100"], "%.4f" % b["110"], "%.4f" % b["unassigned"],
                    maj_a, maj_b, ch, srt[0], srt[1]])
    hdr = ["target", "requested", "lost", "lost_facet_known", "lost_facet_unknown", "n_111", "n_100", "n_110",
           "a_share_111", "a_share_100", "a_share_110", "b_share_111", "b_share_100", "b_share_110", "b_share_unassigned",
           "majority_a", "majority_b", "majority_changed", "top_facet_count", "second_facet_count"]
    c.write_csv(c.RES + "/r5_facet_failure_sensitivity.csv", hdr, out)
    L = ["# R5 facet の失敗感度（設計図129 A-5）", "",
         "- 入力: 目標別の失敗数 `%s`（V.lost_t :353-370、lost.lost_breakdown）、目標別の facet 件数 `%s`（counts_by_target）。facet 件数は regression_s42.json の per_target_counts とも全 45 値が一致（不一致なら ValueError）" % (F_REG, F_N54),
         "- (a) 失敗を除外: 各 facet の件数 / (要求数 − 失敗数)。(b) 失敗を `unassigned` として分母（要求数 128）に入れる: 各 facet の件数 / 128、unassigned = 失敗数 / 128",
         "- 多数派 = 件数が最大のカテゴリ。(a) は 3 facet の中、(b) は 3 facet + unassigned の中",
         "- lost_facet_known / lost_facet_unknown: regression_s42.json の lost.lost_breakdown（facet は分かっているが EPA_post が無い失敗 / facet が不明・not ok の失敗）", "",
         "| 目標 | 要求 | 失敗 | (known/unknown) | 件数 111/100/110 | (a) 構成比 111/100/110 | (b) 構成比 111/100/110/unassigned | 多数派 (a) | 多数派 (b) | 変化 | 1位件数 | 2位件数 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in out:
        L.append("| %s | %d | %d | %d/%d | %d/%d/%d | %s/%s/%s | %s/%s/%s/%s | %s | %s | %s | %d | %d |" % (
            r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11], r[12], r[13], r[14], r[15], r[16], "あり" if r[17] else "なし", r[18], r[19]))
    tot_lost = sum(r[2] for r in out)
    L += ["", "- **多数派 facet が (a) と (b) で変わる目標の数: %d / %d**" % (changed, len(out)),
          "- 失敗の合計: %d / 要求の合計 %d（regression_s42.json の lost_total=%d、n54_facet_15targets.json の lost_total=%d、requested_total=%d）" % (
              tot_lost, sum(r[1] for r in out), reg["lost"]["lost_total"], n54["lost_total"], n54["requested_total"])]
    open(c.RES + "/r5_facet_failure_sensitivity.md", "w").write("\n".join(L) + "\n")
    print("r5 done: changed=%d lost_total=%d" % (changed, tot_lost))


if __name__ == "__main__":
    main()
