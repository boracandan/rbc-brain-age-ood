"""
Refit the top-5 configurations of every baseline (Ridge, SVR, XGBoost x fMRI / fMRI+sMRI x 5 leave-one-study-out
folds) on the ORIGINAL scan-level split and save each subject's test predictions, for top-5 averages and bootstrap
confidence intervals. Output: BaselineExperiments_top5/LOO_<study>/ (top5_refits.csv + predictions/).

Top-5 = the five configurations with the highest validation r in BaselineExperiments/LOO_<study>/results_table.csv
(the submitted runs). Rank 1 is the configuration the paper reports (the one with a test result); ties in the rounded
validation r are broken towards it. Rows that are not in the current grid format are dropped: one malformed line in
HBN, and the PNC XGBoost fMRI per_10 block, which was run with an older grid. That block is refitted first on the
current grid (12 configurations) and its validation r is used for PNC's XGBoost fMRI top 5.

Ridge and SVR are deterministic and XGBoost is seeded (random_state=42), so a refit reproduces the stored model;
every refit is checked against the stored validation r (and the stored test r where one exists).

The model code is taken from baseline_OOD_training.ipynb (split, features, helpers, SVR kernel classes, XGBoost
grid); only the fold line, the grouping flag (off) and the output folder are substituted in memory.

    python helper_scripts/refit_top5_baselines.py --plan        # list the top-5 configurations, no fitting
    python helper_scripts/refit_top5_baselines.py               # all folds, one fresh process per fold
    python helper_scripts/refit_top5_baselines.py --folds PNC   # a subset
"""
import argparse, contextlib, ctypes, json, os, re, subprocess, sys, time

import numpy as np
import pandas as pd

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_ROOT = "BaselineExperiments"
OUT_ROOT = "BaselineExperiments_top5"
LOG_DIR = os.path.join(PROJECT, "queue_logs")
TOP_K = 5
VAL_TOL = 0.0015          # stored r values are rounded to 3 decimals

FOLDS = {   # train string, test string: identical to src/runner.py
    "CCNP": ("NKItrimmed_BHRC_HBN_PNC", "CCNP"),
    "PNC":  ("NKItrimmed_BHRC_HBN_CCNP", "PNC"),
    "HBN":  ("NKItrimmed_BHRC_CCNP_PNC", "HBN"),
    "BHRC": ("NKItrimmed_HBN_CCNP_PNC", "BHRC"),
    "NKI":  ("BHRC_HBN_CCNP_PNC", "NKItrimmed"),
}
PATTERNS = {
    "Ridge": re.compile(r"^Ridge\.(fMRI|fMRI&sMRI)\.(per_\d+)\.([0-9.]+)$"),
    "SVR":   re.compile(r"^SVR\.(fMRI|fMRI&sMRI)\.(per_\d+)\.C(\d+)\.(scale|[0-9.]+)$"),
    "XGB":   re.compile(r"^XGB\.(fMRI|fMRI&sMRI)\.(per_\d+)\.d(\d+)\.lr([0-9.]+)\.col([0-9.]+)$"),
}
OLD_BLOCK = ("PNC", "XGB", "fMRI", "per_10")       # run with an older XGBoost grid in the submitted results
FOLD_LINE = '_train_studies, _test_studies = "NKItrimmed_BHRC_HBN_PNC", "CCNP"'
ROOT_LINE = '_results_root = "BaselineExperiments_grouped" if GROUP_NKI_BY_PARTICIPANT else "BaselineExperiments"'
PATH_PART = "LOO_{_test_studies}"


def parse(name):
    """name -> (model, modality, per, params) or None if not in the current grid format."""
    for model, pat in PATTERNS.items():
        m = pat.match(str(name))
        if m:
            mod, per = m.group(1), m.group(2)
            if model == "Ridge":
                p = {"alpha": float(m.group(3))}
            elif model == "SVR":
                p = {"C": int(m.group(3)), "gamma": m.group(4) if m.group(4) == "scale" else float(m.group(4))}
            else:
                p = {"max_depth": int(m.group(3)), "learning_rate": float(m.group(4)), "colsample_bytree": float(m.group(5))}
            return model, mod, per, p
    return None


def stored_table(fold, out_dir=None):
    """Submitted results with parsed columns; the PNC old-grid block is replaced by its current-grid refit if present."""
    d = pd.read_csv(os.path.join(PROJECT, SRC_ROOT, f"LOO_{fold}", "results_table.csv"))
    d = d.drop_duplicates("name", keep="last")
    parsed = [parse(n) for n in d.name]
    d = d[[p is not None for p in parsed]].copy()
    d["model"], d["mod"], d["per"], d["params"] = zip(*[parse(n) for n in d.name])
    d["source"] = "submitted"
    if fold == OLD_BLOCK[0]:
        block = os.path.join(out_dir or "", "pnc_xgb_fmri_per10_current_grid.csv")
        if out_dir and os.path.exists(block):
            b = pd.read_csv(block)
            b["model"], b["mod"], b["per"], b["params"] = zip(*[parse(n) for n in b.name])
            b["source"] = "refit (current grid)"
            d = pd.concat([d, b[d.columns.intersection(b.columns).tolist()]], ignore_index=True)
    return d


def top5(d, model, mod):
    sub = d[(d.model == model) & (d["mod"] == mod) & d.r_val.notna()].copy()
    sub["is_reported"] = sub.r_test.notna() & (sub.source == "submitted")
    sub["order"] = np.arange(len(sub))
    return sub.sort_values(["r_val", "is_reported", "order"], ascending=[False, False, True], kind="stable").head(TOP_K)


def plan():
    rows = []
    for fold in FOLDS:
        d = stored_table(fold, os.path.join(PROJECT, OUT_ROOT, f"LOO_{fold}"))
        for model in ("Ridge", "SVR", "XGB"):
            for mod in ("fMRI", "fMRI&sMRI"):
                t = top5(d, model, mod)
                pending = fold == OLD_BLOCK[0] and model == "XGB" and mod == "fMRI" and not (t.source != "submitted").any()
                for rank, (_, r) in enumerate(t.iterrows(), 1):
                    rows.append(dict(fold=fold, model=model, mod=mod, rank=rank, name=r["name"], r_val=r.r_val,
                                     r_test=r.r_test, note="PNC per_10 block not yet refitted" if pending else ""))
    p = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(p.to_string(index=False))
    print(f"\n{len(p)} refits planned (+12 for the PNC XGBoost fMRI per_10 block); XGBoost depth-8 configs among them: "
          f"{int(p.name.str.contains(r'\.d8\.').sum())}")


class _Tee:
    def __init__(self, path):
        self.f = open(path, "a", buffering=1, encoding="utf-8"); self.t = sys.__stdout__

    def write(self, x):
        self.f.write(x)
        try:
            self.t.write(x)
        except UnicodeEncodeError:
            self.t.write(x.encode("ascii", "replace").decode())
        return len(x)

    def flush(self):
        self.f.flush(); self.t.flush()


def disable_power_throttling():
    from ctypes import wintypes

    class STATE(ctypes.Structure):
        _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong), ("StateMask", ctypes.c_ulong)]
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.SetProcessInformation.restype = wintypes.BOOL
    s = STATE(1, 1, 0)
    return bool(k32.SetProcessInformation(k32.GetCurrentProcess(), 4, ctypes.byref(s), ctypes.sizeof(s)))


def run_fold(fold):
    os.chdir(PROJECT)
    import matplotlib
    matplotlib.use("Agg")
    out_dir = os.path.join(PROJECT, OUT_ROOT, f"LOO_{fold}")
    pred_dir = os.path.join(out_dir, "predictions")
    os.makedirs(pred_dir, exist_ok=True)
    log = _Tee(os.path.join(LOG_DIR, f"top5_refit_{fold}.log"))
    print(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] fold {fold}: power-throttling opt-out {disable_power_throttling()}", file=log)

    nb = json.load(open("baseline_OOD_training.ipynb", encoding="utf-8"))
    cells = {c.get("id"): "".join(c["source"]) for c in nb["cells"]}
    split = cells["44af0721"]
    flag = "GROUP_NKI_BY_PARTICIPANT = True" if "GROUP_NKI_BY_PARTICIPANT = True" in split else "GROUP_NKI_BY_PARTICIPANT = False"
    for needle in (FOLD_LINE, flag, ROOT_LINE, PATH_PART):
        assert split.count(needle) == 1, f"notebook split cell changed; cannot find: {needle}"
    xgb_cell = cells["d1d6c9c2"]
    for needle in ("n_estimators=2000", 'tree_method="hist"', "early_stopping_rounds=30", "n_jobs=-1", "random_state=42",
                   "eval_set=[(Xvl, y_val_bl)]"):
        assert needle in xgb_cell, f"notebook XGBoost cell changed; cannot find: {needle}"
    train, test = FOLDS[fold]
    split = (split.replace(FOLD_LINE, f'_train_studies, _test_studies = "{train}", "{test}"')
                  .replace(flag, "GROUP_NKI_BY_PARTICIPANT = False")
                  .replace(ROOT_LINE, f'_results_root = "{OUT_ROOT}"')
                  .replace(PATH_PART, "LOO_{_test_studies.replace('trimmed', '')}"))

    ns = {"__name__": "__main__"}
    with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        exec(compile(split, "split", "exec"), ns)
        exec(compile(cells["c114fe35"], "features", "exec"), ns)
        exec(compile(cells["6088ab6b"], "helpers", "exec"), ns)
        # model definitions only (the part of each cell before its search loop)
        for cid in ("a7deebeb", "aae6b1f1", "d1d6c9c2"):
            src = cells[cid]
            exec(compile(src[:src.index("\nfor modality")], cid, "exec"), ns)
        for name in ("_fc_cache", "_smri_cache"):
            ns.pop(name, None)
    import gc; gc.collect()

    from scipy.stats import pearsonr
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_absolute_error
    from sklearn.preprocessing import StandardScaler
    import xgboost as xgb
    ytr, yvl, yte = ns["y_train_bl"], ns["y_val_bl"], ns["y_test_bl"]
    np.save(os.path.join(pred_dir, "test_true.npy"), yte)
    json.dump(list(ns["test_ids_bl"]), open(os.path.join(pred_dir, "test_subjects.json"), "w"))
    svr_ctx = {}

    def fit_predict(model, mod, per, p):
        Xtr, Xvl, Xte = ns["splits"][mod][per]
        if model == "Ridge":
            m = Ridge(alpha=p["alpha"]).fit(Xtr, ytr)
            return m.predict(Xvl), m.predict(Xte)
        if model == "SVR":
            key = (mod, per)
            if key not in svr_ctx:                      # same scaling as the notebook: fit on train + validation
                svr_ctx.clear()
                sc = StandardScaler().fit(np.vstack([Xtr, Xvl]))
                Xs = (sc.transform(Xtr), sc.transform(Xvl), sc.transform(Xte))
                svr_ctx[key] = (ns["_GPUKernel"](Xs[0]), Xs)
            ctx, (Xtr_s, Xvl_s, Xte_s) = svr_ctx[key]
            m = ns["_KernelSVR"](ctx, Xtr_s, ytr, p["C"], p["gamma"])
            return m.predict(Xvl_s), m.predict(Xte_s)
        m = xgb.XGBRegressor(n_estimators=2000, tree_method="hist", early_stopping_rounds=30, n_jobs=-1,
                             random_state=42, **p)
        m.fit(Xtr, ytr, eval_set=[(Xvl, yvl)], verbose=False)
        return m.predict(Xvl), m.predict(Xte)

    def run_one(name, model, mod, per, p):
        t0 = time.time()
        pv, pt = fit_predict(model, mod, per, p)
        np.save(os.path.join(pred_dir, f"{name}_test_preds.npy"), pt)
        return dict(name=name, r_val_refit=round(float(pearsonr(yvl, pv)[0]), 3), mae_val_refit=round(float(mean_absolute_error(yvl, pv)), 2),
                    r_test_refit=round(float(pearsonr(yte, pt)[0]), 3), mae_test_refit=round(float(mean_absolute_error(yte, pt)), 2),
                    seconds=round(time.time() - t0, 1))

    # 1) PNC only: the XGBoost fMRI per_10 block on the current grid
    if fold == OLD_BLOCK[0]:
        block_csv = os.path.join(out_dir, "pnc_xgb_fmri_per10_current_grid.csv")
        done = pd.read_csv(block_csv) if os.path.exists(block_csv) else pd.DataFrame(columns=["name"])
        for p in ns["_xgb_grid"]:
            name = f"XGB.fMRI.per_10.d{p['max_depth']}.lr{p['learning_rate']}.col{p['colsample_bytree']}"
            if name in set(done.name):
                continue
            r = run_one(name, "XGB", "fMRI", "per_10", p)
            row = dict(name=name, r_val=r["r_val_refit"], mae_val=r["mae_val_refit"], r_test=r["r_test_refit"], mae_test=r["mae_test_refit"])
            pd.DataFrame([row]).to_csv(block_csv, mode="a", header=not os.path.exists(block_csv), index=False)
            print(f"  [PNC per_10 block] {name:<40} val r {row['r_val']:.3f}  test r {row['r_test']:.3f}  ({r['seconds']}s)", file=log)

    # 2) the top-5 refits
    d = stored_table(fold, out_dir)
    res_csv = os.path.join(out_dir, "top5_refits.csv")
    done = set(pd.read_csv(res_csv).name) if os.path.exists(res_csv) else set()
    for model in ("Ridge", "SVR", "XGB"):
        for mod in ("fMRI", "fMRI&sMRI"):
            for rank, (_, r) in enumerate(top5(d, model, mod).iterrows(), 1):
                if r["name"] in done:
                    continue
                if r.source != "submitted":          # current-grid PNC block: already fitted, predictions saved
                    out = dict(name=r["name"], r_val_refit=r.r_val, mae_val_refit=r.mae_val, r_test_refit=r.r_test,
                               mae_test_refit=r.mae_test, seconds=0.0)
                else:
                    out = run_one(r["name"], model, mod, r.per, r.params)
                row = dict(fold=fold, model=model, modality=mod, rank=rank, source=r.source, r_val_stored=r.r_val,
                           r_test_stored=r.r_test, **out)
                row["val_matches"] = abs(row["r_val_refit"] - r.r_val) <= VAL_TOL
                row["test_matches"] = (abs(row["r_test_refit"] - r.r_test) <= VAL_TOL) if pd.notna(r.r_test) else None
                pd.DataFrame([row]).to_csv(res_csv, mode="a", header=not os.path.exists(res_csv), index=False)
                flag_txt = "" if row["val_matches"] and row["test_matches"] in (True, None) else "   <-- DOES NOT MATCH the stored result"
                print(f"  {model:<5} {mod:<9} rank {rank} {r['name']:<42} val r {r.r_val:.3f} -> {row['r_val_refit']:.3f}  "
                      f"test r {row['r_test_refit']:.3f}{'' if pd.isna(r.r_test) else f' (stored {r.r_test:.3f})'}  "
                      f"({out['seconds']}s){flag_txt}", file=log)
    print(f"===== fold {fold} done =====", file=log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true", help="list the top-5 configurations, no fitting")
    ap.add_argument("--folds", nargs="+", choices=list(FOLDS), default=list(FOLDS))
    ap.add_argument("--child", choices=list(FOLDS), help=argparse.SUPPRESS)
    args = ap.parse_args()
    os.makedirs(LOG_DIR, exist_ok=True)
    if args.plan:
        plan(); return
    if args.child:
        run_fold(args.child); return
    for fold in args.folds:          # one fresh process per fold (XGBoost memory)
        t0 = time.time()
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] starting fold {fold}", flush=True)
        rc = subprocess.call([sys.executable, "-u", os.path.abspath(__file__), "--child", fold], cwd=PROJECT)
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] fold {fold} exited with code {rc} after {(time.time() - t0) / 60:.0f} min", flush=True)
    print("all requested folds done")


if __name__ == "__main__":
    main()
