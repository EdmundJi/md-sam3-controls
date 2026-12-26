"""Final comparison (docs/council_20261218/sprint3_lines.md): five-set table under the shared overlap rule, one label budget per block.
usage: python final_table.py READINGS_DIR
"""
import json
import sys
from pathlib import Path
from statistics import mean

SETS = ("cholecdev", "ev17train", "sardev", "grasptrain", "ct20train")
FUSED = "gate_then_fuse_{}"
BLOCKS = {
    "no surgery labelled": [
        ("SAM3, class-number overlap", FUSED.format("P1"), "P1"),
        ("SAM3", FUSED.format("P1"), "ungated"),
        ("DAM4SAM", FUSED.format("PARTNER-dam4sam_faithful_v2"), "ungated"),
        ("SAM2Long", FUSED.format("PARTNER-sam2long_p3"), "ungated"),
        ("ReMeDI", FUSED.format("REMEDI2-rm_om7"), "ungated"),
    ],
    "one surgery labelled": [
        ("SASVi paper", "SASVIF", "sasvi_paper_k1_"),
        ("SASVi paper, class-number overlap", "SASVI", "sasvi_paper_k1_"),
        ("SASVi code", "SASVIF", "sasvi_code_k1_"),
        ("SASVi code, class-number overlap", "SASVI", "sasvi_code_k1_"),
        ("frame head", "label_budget_eqstep_k1", "dense_s_eqstep_k1_"),
        ("mutual teaching", "MUTUAL", "mt_gated"),
        ("SAM3 + linear gate", FUSED.format("P1"), "linear1_"),
        ("SAM3 + mutual head gate", FUSED.format("P1"), "mtgated"),
        ("DAM4SAM + linear gate", FUSED.format("PARTNER-dam4sam_faithful_v2"), "linear1_"),
        ("SAM2Long + linear gate", FUSED.format("PARTNER-sam2long_p3"), "linear1_"),
        ("ReMeDI + linear gate", FUSED.format("REMEDI2-rm_om7"), "linear1_"),
    ],
    "all surgeries labelled": [
        ("SASVi paper", "SASVIF", "sasvi_paper_all_"),
        ("SASVi paper, class-number overlap", "SASVI", "sasvi_paper_all_"),
        ("SASVi code", "SASVIF", "sasvi_code_all_"),
        ("SASVi code, class-number overlap", "SASVI", "sasvi_code_all_"),
        ("frame head", "label_budget", "dense_s_all_"),
        ("SAM3 + linear gate", FUSED.format("P1"), "linearall"),
        ("SAM3 + frame-head gate", FUSED.format("P1"), "headall"),
        ("DAM4SAM + linear gate", FUSED.format("PARTNER-dam4sam_faithful_v2"), "linearall"),
        ("SAM2Long + linear gate", FUSED.format("PARTNER-sam2long_p3"), "linearall"),
        ("ReMeDI + linear gate", FUSED.format("REMEDI2-rm_om7"), "linearall"),
        ("ReMeDI + frame-head gate", FUSED.format("REMEDI2-rm_om7"), "headall"),
    ],
}


def cell(folder, stem, dataset, start):
    separator = "" if stem.endswith("_k1") else "_"
    table = json.loads((folder / f"{stem}{separator}{dataset}.json").read_text())
    arms = [v for name, v in table.items() if name.startswith(start)]
    return [mean(a[k] for a in arms) for k in ("ba", "challenge_iou", "fwr")]


def show(c):
    return f"{c[0]:.3f} / {c[1]:.1f} / {100 * c[2]:.1f}%"


def main():
    folder = Path(sys.argv[1])
    for title, rows in BLOCKS.items():
        print(f"\n**{title}**\n\n| | {' | '.join(SETS)} | mean |\n|{'---|' * (len(SETS) + 2)}")
        for name, stem, start in rows:
            if not all((folder / f"{stem}{'' if stem.endswith('_k1') else '_'}{d}.json").exists() for d in SETS):
                print(f"| {name} | pending |")
                continue
            cells = [cell(folder, stem, d, start) for d in SETS]
            print(f"| {name} | {' | '.join(map(show, cells))} | {show([mean(c[i] for c in cells) for i in range(3)])} |")


if __name__ == "__main__":
    main()
