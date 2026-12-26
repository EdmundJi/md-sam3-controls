"""Preregistered P-F (20261218-2020_sam3seg prereg.md): post-operative review triage.

Risk of each prompted (frame, object) from tracker-side signals only (no ground truth), logistic regression
trained leave-one-source-video-out over both development sets. Reads: error AUROC per set; share of error
events (consecutive error frames of one object) caught when the top 20% of frames by maximum risk are reviewed.
usage: python f_triage.py dev_object_frames.csv dev_sequences.json OUT_JSON
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

REVIEW_SHARE = 0.2


def source_video(dataset, seq):
    return seq if dataset == "ev17train" else seq.split("_")[0]


def features(df, init_area):
    df = df.sort_values(["dataset", "seq", "cls", "t"]).copy()
    g = df.groupby(["dataset", "seq", "cls"])
    df["init_area"] = [init_area[(d, s, c)] for d, s, c in zip(df.dataset, df.seq, df.cls)]
    df["area_vs_init"] = np.log1p(df.pred_area) - np.log1p(df.init_area)
    df["raw_vs_fused"] = np.log1p(df.raw_area) - np.log1p(df.pred_area)
    df["logit_delta"] = g.logit.diff().fillna(0)
    df["area_delta"] = g.pred_area.transform(lambda a: np.log1p(a).diff().fillna(0))
    df["logit_runmin"] = g.logit.cummin()
    df["logit_rank"] = g.logit.rank(pct=True)
    df["drawn"] = (df.pred_area > 0).astype(float)
    df["t_share"] = df.t / df.groupby(["dataset", "seq"]).t.transform("max")
    cols = ["logit", "area_vs_init", "raw_vs_fused", "logit_delta", "area_delta", "logit_runmin", "logit_rank",
            "drawn", "t_share", "pred_touches_border", "pred_components", "pred_cx", "pred_cy"]
    df[cols] = df[cols].fillna(0)
    return df, cols


def events(df):
    caught = []
    for _, g in df[df.error == 1].sort_values("t").groupby(["dataset", "seq", "cls"]):
        run = [g.t.iloc[0]]
        for t in g.t.iloc[1:]:
            if t == run[-1] + 1:
                run.append(t)
            else:
                caught.append((g.dataset.iloc[0], g.seq.iloc[0], set(run)))
                run = [t]
        caught.append((g.dataset.iloc[0], g.seq.iloc[0], set(run)))
    return caught


def main():
    rows, seqs, out = sys.argv[1:4]
    df = pd.read_csv(rows)
    df = df[df.prompted == 1].copy()
    info = json.load(open(seqs))
    first_rows = df.sort_values("t").groupby(["dataset", "seq", "cls"]).first()
    init_area = {k: max(r.pred_area, 1) for k, r in first_rows.iterrows()}
    df, cols = features(df, init_area)
    df["video"] = [f"{d}:{source_video(d, s)}" for d, s in zip(df.dataset, df.seq)]
    df["risk"] = np.nan
    for v in df.video.unique():
        train, test = df.video != v, df.video == v
        scaler = StandardScaler().fit(df.loc[train, cols])
        model = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scaler.transform(df.loc[train, cols]),
                                                                              df.loc[train, "error"])
        df.loc[test, "risk"] = model.predict_proba(scaler.transform(df.loc[test, cols]))[:, 1]
    report = {"note": "P0 rows (dev_object_frames.csv); P1 runs keep no per-object logs"}
    for dataset, d in df.groupby("dataset"):
        frame_risk = d.groupby(["seq", "t"]).risk.max().sort_values(ascending=False)
        reviewed = set(frame_risk.index[:int(np.ceil(REVIEW_SHARE * len(frame_risk)))])
        evs = [e for e in events(d)]
        caught = sum(any((seq, t) in reviewed for t in ts) for _, seq, ts in evs)
        per_video = {v: round(roc_auc_score(g.error, g.risk), 3) for v, g in d.groupby("video") if g.error.nunique() == 2}
        report[dataset] = {"auroc": round(roc_auc_score(d.error, d.risk), 3), "error_rows": int(d.error.sum()),
                           "events": len(evs), "events_caught_top20": caught,
                           "event_recall_top20": round(caught / len(evs), 3),
                           "error_rows_in_top20_frames": int(sum((s, t) in reviewed for s, t in zip(d.seq[d.error == 1], d.t[d.error == 1]))),
                           "auroc_per_video": per_video}
        print(dataset, json.dumps(report[dataset]))
    json.dump(report, open(out, "w"), indent=1)
    df[["dataset", "seq", "frame_id", "t", "cls", "risk"]].to_csv(out.replace(".json", "_risk.csv"), index=False)


if __name__ == "__main__":
    main()
