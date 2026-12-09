"""
XGBoost on the ORIGINAL scan-level split, all five leave-one-study-out folds, saving test r / MAE for EVERY
configuration (all_configs_test.csv) next to the results table. Output: BaselineExperiments_allcfg/LOO_<study>/
(the folder that already holds the Ridge and SVR all-configuration runs). Used for the top-1 vs top-5 baseline table.

It executes the cells of baseline_OOD_training.ipynb as they are (split, features, helpers, XGBoost); only the fold
line, the participant-grouping flag (forced off) and the output folder are substituted in memory. The notebook file
is not modified. Selection stays on validation r; the test numbers of non-selected configurations are only stored.

Each fold runs in its own fresh process: a depth-8 fit on ~46,000 features needs one allocation of ~40 GB, and a
process that has already run several folds may not get it. Finished blocks are skipped, so the script can simply be
started again after a stop or a crash.

    python helper_scripts/run_xgb_allcfg.py                 # all folds, one after the other
    python helper_scripts/run_xgb_allcfg.py --folds NKI PNC # a subset
    python helper_scripts/run_xgb_allcfg.py --check BHRC    # build one fold's split and features only, no training
"""
import argparse, contextlib, ctypes, json, os, subprocess, sys, time

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_ROOT = "BaselineExperiments_allcfg"
LOG_DIR = os.path.join(PROJECT, "queue_logs")

# train string, test string: identical to src/runner.py (the order of the train studies matters for the split)
FOLDS = {
    "CCNP": ("NKItrimmed_BHRC_HBN_PNC", "CCNP"),
    "PNC":  ("NKItrimmed_BHRC_HBN_CCNP", "PNC"),
    "HBN":  ("NKItrimmed_BHRC_CCNP_PNC", "HBN"),
    "BHRC": ("NKItrimmed_HBN_CCNP_PNC", "BHRC"),
    "NKI":  ("BHRC_HBN_CCNP_PNC", "NKItrimmed"),
}
FOLD_LINE = '_train_studies, _test_studies = "NKItrimmed_BHRC_HBN_PNC", "CCNP"'
ROOT_LINE = '_results_root = "BaselineExperiments_grouped" if GROUP_NKI_BY_PARTICIPANT else "BaselineExperiments"'
PATH_PART = "LOO_{_test_studies}"


class _Tee:
    """Write to the terminal and to a log file."""
    def __init__(self, path):
        self.f = open(path, "a", buffering=1, encoding="utf-8")
        self.t = sys.__stdout__

    def write(self, x):
        self.f.write(x)
        try:
            self.t.write(x)
        except UnicodeEncodeError:
            self.t.write(x.encode("ascii", "replace").decode())
        return len(x)

    def flush(self):
        self.f.flush(); self.t.flush()


def free_gb():
    class MEM(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong), ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MEM(); m.dwLength = ctypes.sizeof(MEM)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 1024 ** 3


def disable_power_throttling():
    """Opt this process out of Windows power throttling, so a minimized window does not slow it down."""
    from ctypes import wintypes

    class STATE(ctypes.Structure):
        _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong), ("StateMask", ctypes.c_ulong)]
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.SetProcessInformation.restype = wintypes.BOOL
    s = STATE(1, 1, 0)   # ProcessPowerThrottling, execution-speed control, state 0 = throttling off
    return bool(k32.SetProcessInformation(k32.GetCurrentProcess(), 4, ctypes.byref(s), ctypes.sizeof(s)))


def run_one_fold(fold, check_only):
    """Child process: run (or only prepare) one fold."""
    os.chdir(PROJECT)
    os.environ.setdefault("MPLBACKEND", "Agg")
    import matplotlib
    matplotlib.use("Agg")
    log = _Tee(os.path.join(LOG_DIR, f"xgb_allcfg_{fold}.log"))
    print(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] fold {fold} ({'check only' if check_only else 'XGBoost'}): "
          f"free RAM {free_gb():.1f} GB, power-throttling opt-out: {disable_power_throttling()}", file=log)

    nb = json.load(open("baseline_OOD_training.ipynb", encoding="utf-8"))
    cells = {c.get("id"): "".join(c["source"]) for c in nb["cells"]}
    split = cells["44af0721"]
    flag = "GROUP_NKI_BY_PARTICIPANT = True" if "GROUP_NKI_BY_PARTICIPANT = True" in split else "GROUP_NKI_BY_PARTICIPANT = False"
    for needle in (FOLD_LINE, flag, ROOT_LINE, PATH_PART):
        assert split.count(needle) == 1, f"notebook split cell changed; cannot find: {needle}"
    train, test = FOLDS[fold]
    split = (split.replace(FOLD_LINE, f'_train_studies, _test_studies = "{train}", "{test}"')
                  .replace(flag, "GROUP_NKI_BY_PARTICIPANT = False")
                  .replace(ROOT_LINE, f'_results_root = "{OUT_ROOT}"')
                  .replace(PATH_PART, "LOO_{_test_studies.replace('trimmed', '')}"))

    ns = {"__name__": "__main__"}
    t0 = time.time()
    with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        exec(compile(split, "split", "exec"), ns)
        exec(compile(cells["c114fe35"], "features", "exec"), ns)
        exec(compile(cells["6088ab6b"], "helpers", "exec"), ns)
        rc = ns["results_csv"]
        assert OUT_ROOT in rc and "grouped" not in rc, rc
        print(f"results file: {rc}")
        # the raw caches loaded by the features cell are not used by the XGBoost cell (no effect on the models)
        for name in ("_fc_cache", "_smri_cache"):
            ns.pop(name, None)
        import gc; gc.collect()
        print(f"[{time.strftime('%H:%M:%S')}] features ready, free RAM {free_gb():.1f} GB", flush=True)
        if check_only:
            print("check only: stopping before training")
            return
        exec(compile(cells["d1d6c9c2"], "xgb", "exec"), ns)
    print(f"===== fold {fold} finished in {time.time() - t0:.0f}s =====", file=log)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", choices=list(FOLDS), default=list(FOLDS))
    ap.add_argument("--check", choices=list(FOLDS), help="prepare one fold (split + features) without training")
    ap.add_argument("--child", choices=list(FOLDS), help=argparse.SUPPRESS)
    args = ap.parse_args()
    os.makedirs(LOG_DIR, exist_ok=True)

    if args.child or args.check:
        run_one_fold(args.child or args.check, check_only=bool(args.check))
        return

    # parent: one fresh process per fold, one after the other; a failed fold does not stop the others
    for fold in args.folds:
        t0 = time.time()
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] starting fold {fold}", flush=True)
        rc = subprocess.call([sys.executable, "-u", os.path.abspath(__file__), "--child", fold], cwd=PROJECT)
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] fold {fold} exited with code {rc} after {(time.time() - t0) / 3600:.1f} h",
              flush=True)
    print("all requested folds done")


if __name__ == "__main__":
    main()
