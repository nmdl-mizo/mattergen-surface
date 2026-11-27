"""r5_facet_failure_sensitivity.py -- R5: sensitivity of the facet composition to failures.
Run: ulimit -v 4000000; timeout 600 /usr/bin/python3 r5_facet_failure_sensitivity.py
Input:
  ${PROJECT_ROOT}/fcc-surface/runs/20261111_coarse-epa-trainseed-rep/results/regression_s42.json (V.lost_t :353-370, lost.lost_breakdown :384-418, per_target_counts :432-)
  ${PROJECT_ROOT}/fcc-surface/paper/jjap-pt-surface/scratch/n54_facet_15targets.json (counts_by_target; lost_total near :200)
Output: results/r5_facet_failure_sensitivity.csv, .md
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
    k_known = bd["facet_known_but_no_EPA_post(10a\u672a\u53ce\u675f\u30fb\u7bc4\u56f2\u5916\u9664\u5916\u30fb\u6b20\u640d)"]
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
        # cross-check (a mismatch raises ValueError)
        if lost_t[t] != lost:
            raise ValueError("lost differs between the two files: %s regression=%s n54=%s" % (t, lost_t[t], lost))
        if k_known[t] + k_unknown[t] != lost:
            raise ValueError("the sum of lost_breakdown differs from lost: " + t)
        for f in FACETS:
            if ptc[t][f] != cc[f]:
                raise ValueError("facet counts differ between the two files: %s %s regression=%s n54=%s" % (t, f, ptc[t][f], cc[f]))
        kept = sum(cc[f] for f in FACETS)
        if kept + lost != req:
            raise ValueError("kept + lost != requested: " + t)
        # (a) exclude failures: denominator = kept
        a = {f: cc[f] / kept for f in FACETS}
        # (b) put failures into the denominator as unassigned: denominator = requested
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
    L = ["# R5 Sensitivity of the facet composition to failures", "",
         "- Input: failures per target `%s` (V.lost_t :353-370, lost.lost_breakdown), facet counts per target `%s` (counts_by_target). The facet counts agree with per_target_counts of regression_s42.json for all 45 values (ValueError otherwise)" % (F_REG, F_N54),
         "- (a) Exclude failures: count of each facet / (requested − failures). (b) Put failures into the denominator (requested 128) as `unassigned`: count of each facet / 128, unassigned = failures / 128",
         "- Majority = the category with the largest count. For (a) among the 3 facets, for (b) among the 3 facets + unassigned",
         "- lost_facet_known / lost_facet_unknown: lost.lost_breakdown of regression_s42.json (failures whose facet is known but have no EPA_post / failures whose facet is unknown or not ok)", "",
         "| target | requested | failed | (known/unknown) | counts 111/100/110 | (a) composition 111/100/110 | (b) composition 111/100/110/unassigned | majority (a) | majority (b) | change | 1st count | 2nd count |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in out:
        L.append("| %s | %d | %d | %d/%d | %d/%d/%d | %s/%s/%s | %s/%s/%s/%s | %s | %s | %s | %d | %d |" % (
            r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11], r[12], r[13], r[14], r[15], r[16], "yes" if r[17] else "none", r[18], r[19]))
    tot_lost = sum(r[2] for r in out)
    L += ["", "- **Number of targets whose majority facet differs between (a) and (b): %d / %d**" % (changed, len(out)),
          "- Total failures: %d / total requested %d (lost_total=%d in regression_s42.json, lost_total=%d and requested_total=%d in n54_facet_15targets.json)" % (
              tot_lost, sum(r[1] for r in out), reg["lost"]["lost_total"], n54["lost_total"], n54["requested_total"])]
    open(c.RES + "/r5_facet_failure_sensitivity.md", "w").write("\n".join(L) + "\n")
    print("r5 done: changed=%d lost_total=%d" % (changed, tot_lost))


if __name__ == "__main__":
    main()
