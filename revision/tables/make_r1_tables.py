"""Tables of the revised supplement, written to generated/r1_*.tex from the stored readings.
usage: python3 make_r1_tables.py
"""
import json
import re
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "generated"
OUT.mkdir(exist_ok=True)
C = HERE.parent / "readings"
SETS = {"cholecdev": "CholecSeg8k", "ev17train": "EV17", "sardev": "SAR-RARP50", "grasptrain": "GraSP", "ct20train": "CholecTrack20"}
GRASP = {1: "bipolar forceps", 2: "prograsp forceps", 3: "large needle driver", 4: "monopolar scissors", 5: "suction", 6: "clip applier", 7: "laparoscopic grasper"}
CT20 = {1: "grasper", 2: "bipolar", 3: "hook", 4: "scissors", 5: "clipper", 6: "irrigator", 7: "specimen bag"}
EV17 = {1: "bipolar forceps", 2: "prograsp forceps", 3: "large needle driver", 4: "vessel sealer", 5: "grasping retractor", 6: "monopolar scissors", 7: "other"}
NAMES = {"cholecdev": {1: "grasper", 2: "L-hook"}, "ev17train": EV17, "sardev": {1: "robotic instrument", 2: "suction tool", 3: "needle holder"},
         "grasptrain": GRASP, "ct20train": CT20}
CONFIRMATION = {"cistest": ("CholecInstanceSeg", "CISte", {**CT20, 7: "snare"}),
                "cattest": ("Cataract-1K", "CATte", {1: "knife", 2: "gauge", 3: "spatula", 4: "capsulorhexis cystotome", 5: "phacoemulsification tip",
                                                     6: "irrigation--aspiration tip", 7: "lens injector", 8: "capsulorhexis forceps", 9: "Katena forceps"})}


def reading(name, dataset):
    return json.loads((C / "readings_20261224" / f"{name}_{dataset}.json").read_text())


def mean_arm(name, dataset, pattern, metric):
    table = reading(name, dataset)
    return st.mean(table[k][metric] for k in table if re.fullmatch(pattern, k))


def cells(value):
    per_set = [[value(s, m) for m in ("ba", "challenge_iou", "fwr")] for s in SETS]
    return " & ".join(f"{ba:.3f}/{iou:.1f}/{100 * fwr:.1f}" for ba, iou, fwr in [*per_set, [st.mean(c) for c in zip(*per_set)]])


def table(name, caption, columns, head, body, size="footnotesize", sep="3pt"):
    (OUT / f"r1_{name}.tex").write_text(
        f"\\begin{{table}}[h]\\centering\\{size}\\setlength{{\\tabcolsep}}{{{sep}}}\n\\caption{{{caption}}}\\label{{tab:s-r1-{name}}}\n"
        f"\\begin{{tabular}}{{{columns}}}\\toprule\n{head} \\\\ \\midrule\n" + "\n".join(body) + "\n\\bottomrule\\end{tabular}\\end{table}\n")


def instruments_test():
    body = []
    for title, names, file, prefix in (("GraSP", GRASP, "presence_ba_grasptest_GRASPte_VM50Q_Gate3c8h", "GRASPte"), ("CholecTrack20", CT20, "presence_ba_ct20test_CT20te_VM50Q_Gate3c8h", "CT20te")):
        runs = json.loads((C / "readings_20261223" / f"{file}.json").read_text())
        body.append(f"\\multicolumn{{6}}{{l}}{{\\emph{{{title}}}}} \\\\")
        for c, name in names.items():
            row = []
            for run in ("P1cm", "P1cm_Gate3c8h", "VM50Q_Gate3c8h"):
                tp, fn, tn, fp = runs[f"{prefix}_{run}"]["tally_tp_fn_tn_fp"][str(c)]
                row.append(f"{tp / (tp + fn):.2f}/{tn / (tn + fp):.2f}/{(tp / (tp + fn) + tn / (tn + fp)) / 2:.3f}")
            body.append(f"{name} & {tp + fn} & {tn + fp} & " + " & ".join(row) + " \\\\")
    table("instruments_test", "Test sets, each instrument, as registered (overlaps by class number): share of present frames shown / share of absent frames not shown / balanced accuracy.",
          "lrrccc", "Instrument & present & absent & SAM3 & SAM3 + gate & registered method", body)


def instruments_dev():
    body = []
    for dataset, names in NAMES.items():
        t = json.loads((C / "readings_20261225" / f"per_class_{dataset}.json").read_text())
        body.append(f"\\multicolumn{{6}}{{l}}{{\\emph{{{SETS[dataset]}}}}} \\\\")
        number = lambda x: "--" if x != x else f"{x:.2f}"
        for c, name in names.items():
            rows = [t[k][str(c)] for k in ("sam3", "one", "all")]
            body.append(f"{name} & {rows[0]['present']:.0f} & {rows[0]['absent']:.0f} & " + " & ".join(
                f"{r['iou']:.1f} ({number(r['sensitivity'])}/{number(r['specificity'])})" for r in rows) + " \\\\")
        body.append("\\quad class mean & & & " + " & ".join(f"{st.mean(v['iou'] for v in t[k].values()):.1f}" for k in ("sam3", "one", "all")) + " \\\\")
    table("instruments_dev", "Development data, each instrument: IoU in \\% over frames in which the class is present or drawn (share of present frames shown / share of absent frames not shown). Left-out surgeries; overlaps by presence score.",
          "lrrccc", "Instrument & present & absent & SAM3 & gate, one surgery & gate, all others", body, "scriptsize")


def trackers():
    body = []
    for name, source in (("SAM3", "P1"), ("SAM3, second code base", "PARTNER-sam3"), ("DAM4SAM", "PARTNER-dam4sam_faithful_v2"), ("SAM2Long", "PARTNER-sam2long_p3"),
                         ("ReMeDI-SAM3 memory", "REMEDI2-rm_om7"), ("Rule A", "PARTNER-pods_abs0"), ("Rule B", "PARTNER-safe_pods_noq"), ("Rule C", "PARTNER-safe_pods_pm")):
        for label, arm in ((name, "ungated"), ("\\quad + gate, one surgery", r"linear1_d\d"), ("\\quad + gate, all others", "linearall_d0")):
            body.append(f"{label} & " + cells(lambda s, m: mean_arm(f"gate_then_fuse_{source}", s, arm, m)) + " \\\\")
    table("trackers", "Development data per set: BA / Challenge IoU / FWR in \\%.", "l" + "c" * 6, "Method & " + " & ".join(SETS.values()) + " & mean", body, "scriptsize", "2.5pt")


def label_budget():
    log = (C / "final_table_20261224.md").read_text()
    body = []
    for title, header in (("One labelled surgery (mean of three draws)", "**one surgery labelled**"), ("All other surgeries labelled", "**all surgeries labelled**")):
        body.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{{title}}}}} \\\\")
        section = log[log.index(header):].split("\n**")[0] if header in log else ""
        for row, name in (("SAM3 + linear gate", "SAM3 + gate"), ("ReMeDI + linear gate", "ReMeDI-SAM3 memory + gate"), ("frame head", "Frame-wise head"), ("SAM3 + frame-head gate", "SAM3, frame-wise head as gate"),
                          ("SASVi paper", "SASVi-style, paper"), ("SASVi paper, class-number overlap", "\\quad overlaps by class number"), ("SASVi code", "SASVi-style, code"),
                          ("SASVi code, class-number overlap", "\\quad overlaps by class number")):
            found = [line for line in section.splitlines() if line.startswith(f"| {row} |")]
            if found:
                body.append(name + " & " + " & ".join(c.strip().replace(" / ", "/").replace("%", "") for c in found[0].split("|")[2:8]) + " \\\\")
    table("labels", "Development data per set, by number of labelled surgeries: BA / Challenge IoU / FWR in \\%.", "l" + "c" * 6, "Method & " + " & ".join(SETS.values()) + " & mean", body, "scriptsize", "2.5pt")


def transfer():
    readings = {s: json.loads((C / "readings_20261226" / f"cross_gate_{s}.json").read_text()) for s in SETS}
    body = []
    for name, arm in (("SAM3", "ungated"), ("+ gate, prompts of the video alone", "prompts"), ("+ gate, labels from other procedures", "cross"), ("+ gate, all others of the same set", "own")):
        if arm == "cross":
            row = [f"{r['ba']:.3f}/{r['challenge_iou']:.1f}/{100 * r['fwr']:.1f}" if r else "--" for r in (readings[s].get(arm) for s in SETS)] + ["--"]
            body.append(f"{name} & " + " & ".join(row) + " \\\\")
        else:
            body.append(f"{name} & " + cells(lambda s, m: readings[s][arm][m]) + " \\\\")
    table("transfer", "What the linear layer is fitted to, development data per set: BA / Challenge IoU / FWR in \\%.", "l" + "c" * 6, "Method & " + " & ".join(SETS.values()) + " & mean", body, "scriptsize", "2.5pt")


def whole():
    runs = json.loads((C / "readings_20261225/whole_surgery_fair.json").read_text())["runs"]
    body = []
    for name, run in (("SAM3", "CT20tr_WHOLE-P1_Fused"), ("SAM3 + gate", "CT20tr_WHOLE-P1_Gate3c8h_Fused"), ("SAM3, by class number", "CT20tr_WHOLE-P1"), ("SAM3 + gate, by class number", "CT20tr_WHOLE-P1_Gate3c8h")):
        r = runs[run]
        bins = [r["by_minutes_since_prompt"][b] for b in ("0", "10", "20", "30", "40")]
        body.append(f"{name} & {r['ba']:.3f} & {r['challenge_iou']:.1f} & {100 * r['fwr']:.1f} & {r['longest_false_presence_s']:.0f} & "
                    + " & ".join(f"{100 * b['false_presence'] / b['absent']:.0f}/{100 * b['visible_errors'] / b['present']:.0f}" for b in bins) + " \\\\")
    table("whole", "Eleven whole CholecTrack20 training surgeries, one prompt per instrument. FWR in \\%; longest: longest stretch in which an absent instrument was drawn (s). Right: by minutes since the prompt, share of absent frames drawn / share of present frames missed or wrong (\\%).",
          "lcccc ccccc", "Method & BA & Ch.\\ IoU & FWR & longest & 0--10 & 10--20 & 20--30 & 30--40 & 40--50", body)


def january(dataset, part=""):
    return json.loads((C / "readings_20261226" / f"january_{dataset}{part}.json").read_text())


def confirmation_arms():
    described = {d: january(d, "_describe") for d in CONFIRMATION}
    body = []
    for name, arm in (("SAM3", "P1cm_Fused"), ("\\textbf{SAM3 + gate} (registered)", "P1cm_Gate3c8h_Fused"), ("SAM3 + its own score", "P1cm_ObjGate_Fused"), ("random", None),
                      ("SAM3 + gate, $h=0.1$", "P1cm_Fixed_Fused"), *((f"\\quad one labelled operation, draw {i + 1}", f"P1cm_One{i}_Fused") for i in range(3)),
                      ("ReMeDI-SAM3 memory", "REMEDI_Ungated_Fused"), ("ReMeDI-SAM3 memory + gate, $h=0.1$", "REMEDI_Fixed_Fused")):
        row = []
        for d, (_, prefix, _) in CONFIRMATION.items():
            if arm is None:
                r = described[d]["random_withdrawal"]
                row.append(f"{r['random_ba_mean']:.3f} / --- / {100 * r['random_fwr_mean']:.1f} / ---")
            else:
                r, per_class = described[d]["runs"][f"{prefix}_{arm}"], described[d]["per_instrument"][f"{prefix}_{arm}"]
                row.append(f"{r['ba']:.3f} / {r['challenge_iou']:.1f} / {100 * r['fwr']:.1f} / {st.mean(v['iou'] for v in per_class.values()):.1f}")
        body.append((name if arm else "\\quad same number hidden at random") + " & " + " & ".join(row) + " \\\\")
    for name, run in (("SAM3, by class number", "P1cm"), ("SAM3 + gate, by class number", "P1cm_Gate3c8h")):
        row = [january(d)["overlap_by_class_number"]["runs"][f"{prefix}_{run}"] for d, (_, prefix, _) in CONFIRMATION.items()]
        body.append(f"{name} & " + " & ".join(f"{r['ba']:.3f} / {r['challenge_iou']:.1f} / {100 * r['fwr']:.1f} / ---" for r in row) + " \\\\")
    table("confirmation_arms", "Confirmation sets, all methods: BA / Challenge IoU / FWR in \\% / mean per-instrument IoU over all instruments shown. Only the first two rows were judged. Last two rows: overlaps by class number, with FWR relative to SAM3 under the same rule.",
          "lcc", "Method & CholecInstanceSeg & Cataract-1K", body)


def confirmation_operations():
    entries = []
    for d, (_, prefix, _) in CONFIRMATION.items():
        r = january(d)
        gains = r["against_reference"][f"{prefix}_P1cm_Gate3c8h_Fused"]["ba"]["per_case"]
        entries += [f"{v.replace('CASE', 'case ')} & +{g:.3f}" for v, g in zip(r["videos"], gains)]
    columns = 4
    body = [" & ".join(entries[i:i + columns]) + " \\\\" for i in range(0, len(entries), columns)]
    table("confirmation_operations", "Gain in BA of SAM3 with the gate over SAM3 in each operation (first row: CholecInstanceSeg; others: Cataract-1K).",
          "lc" * columns, " & ".join(["Operation & gain"] * columns), body)


def confirmation_instruments():
    body = []
    for d, (title, prefix, names) in CONFIRMATION.items():
        runs = january(d, "_describe")["per_instrument"]
        base, gated = runs[f"{prefix}_P1cm_Fused"], runs[f"{prefix}_P1cm_Gate3c8h_Fused"]
        body.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{title}}}}} \\\\")
        for c in base:
            body.append(f"{names[int(c)]} & {base[c]['present']} & {base[c]['absent']} & " + " & ".join(
                f"{r[c]['iou']:.1f} ({r[c]['sensitivity']:.2f}/{r[c]['specificity']:.2f})" for r in (base, gated)) + " \\\\")
        body.append("\\quad mean & & & " + " & ".join(f"{st.mean(v['iou'] for v in r.values()):.1f}" for r in (base, gated)) + " \\\\")
    table("confirmation_instruments", "Confirmation sets, each instrument: IoU in \\% over frames in which the class is present or drawn (share of present frames shown / share of absent frames not shown).",
          "lrrcc", "Instrument & present & absent & SAM3 & SAM3 + gate", body)


if __name__ == "__main__":
    for make in (instruments_test, instruments_dev, trackers, label_budget, transfer, whole, confirmation_arms, confirmation_operations, confirmation_instruments):
        make()
    print(*sorted(p.name for p in OUT.glob("r1_*.tex")))
