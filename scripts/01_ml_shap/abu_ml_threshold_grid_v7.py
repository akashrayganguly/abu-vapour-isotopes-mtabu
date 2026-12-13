"""
abu_ml_threshold_grid_v7.py
=============================================================================
Full threshold grid (every Pareto x coupling x VIF combination), scored with
the whole pipeline for each combination:

    Pareto + coupling filter -> family VIF -> SHAP ranking (dart, all months,
    TreeSHAP on Mar-May, d18O) -> top 19 (skt dropped) -> new dart model
    (published hyperparameters) trained on everything outside each held-out
    2-day block -> pooled RMSE on the held-out blocks.

Selection runs on all data (as stage E). The question is robustness, not
tuning: every combination is compared with the chosen setting (Pareto 0.7,
coupling 0.4, VIF 50 -> new19) by a paired block-bootstrap dRMSE on the same
blocks. A combination is
    better : 95 % CI of dRMSE entirely below 0
    worse  : 95 % CI entirely above 0
    same   : CI includes 0       ('within margin' if the CI also sits inside
                                  +/- MARGIN)

Cost control
  * Many combinations select the same final variables. Every distinct final
    set is trained once; combinations map onto it.
  * Each distinct set is cached in its own file, so a stopped run resumes and
    a rerun with extra levels only trains the new sets.
  * The baseline set (new19) is taken from stage D's held-out predictions
    when they cover the grid blocks.
  * single LightGBM only (MultiOutput gave identical predictions in v4).

Optional confirmation: sets that come out significantly BETTER on the grid
blocks (first 150 random + 40 Mar-May, as stage E) are rerun on the blocks
the grid never saw (the other 350 random + 60 Mar-May). A real gain holds
there.

Outputs (BASE_DIR/ml_comprehensive_v4/grid_v7/):
  grid_results.csv               one row per combination: variables, RMSE,
                                 dRMSE + CI, class, for d18O/dD x all/Mar-May
  grid_sets.csv                  one row per distinct final set
  grid_summary.csv               counts better / same / worse
  grid_confirm.csv               (if any 'better' sets) untouched-block check
  grid_heatmap_<iso>_<subset>.png   (a) main figure
  grid_levels_<subset>.png          (b) spread of dRMSE per threshold level
  grid_similarity_<subset>.png      (c) dRMSE vs overlap with new19
  report.txt

Use
  Notebook (same environment as v6):
      import abu_ml_threshold_grid_v7 as g7; g7.grid_main()
      or %run abu_ml_threshold_grid_v7.py
  Shell:   python abu_ml_threshold_grid_v7.py            (real data)
           python abu_ml_threshold_grid_v7.py --selftest (synthetic, minutes)
=============================================================================
"""
import os
import sys
import json
import time
import hashlib
import pickle
import argparse
import warnings
import importlib.util

os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

# =============================================================================
#                                  CONFIG
# =============================================================================
# --- paths -----------------------------------------------------------------
# Inputs are read from, and outputs written to, the repository's data/ folder.
# To use another folder, set the environment variable ABU_DATA_DIR.
import os as _os
def _abu_data_dir():
    if _os.environ.get("ABU_DATA_DIR"):
        return _os.environ["ABU_DATA_DIR"]
    d = _os.path.dirname(_os.path.abspath(__file__)) if "__file__" in globals() else _os.getcwd()
    for _ in range(6):
        if _os.path.isfile(_os.path.join(d, ".abu_repo_root")):
            return _os.path.join(d, "data")
        d = _os.path.dirname(d)
    raise FileNotFoundError("Repository root not found: set ABU_DATA_DIR to the data folder.")
BASE_DIR = _abu_data_dir()
V6_FILE  = None        # path to abu_ml_comprehensive_v6.py; None = look next to
                       # this file, then in the current working directory

LEVELS = dict(pareto=[0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.90],      # 7
              coupling=[0.20, 0.30, 0.40, 0.60, 0.80],                # 5
              vif=[10, 20, 35, 50, 70])                               # 5  -> 175
G_BASELINE = dict(pareto=0.70, coupling=0.40, vif=50.0)

N_GRID_RANDOM = 150     # first N random 2-day blocks (= stage E)
N_GRID_MAM    = 40      # first N Mar-May 2-day blocks (= stage E)
MARGIN        = 0.05    # per-mil, 'practically equal' band for d18O ...
MARGIN_DD     = 0.40    # ... and for dD (about 8x, as dD ~ 8 d18O)
CONFIRM_BETTER = True   # rerun 'better' sets on the untouched blocks
BATCH_SETS    = 8       # distinct sets trained per parallel pass
G_N_JOBS        = -1

G_ISO = {'18O': 'δ¹⁸O', 'dD': 'δD'}
SUBSETS = {'all': 'random 2-day blocks, all months', 'MAM': 'Mar-May 2-day blocks'}


# =============================================================================
#                         LOAD v6 (functions, data, caches)
# =============================================================================
def load_v6():
    here = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
    cands = [V6_FILE] if V6_FILE else [os.path.join(here, "abu_ml_comprehensive_v6.py"),
                                       os.path.join(os.getcwd(), "abu_ml_comprehensive_v6.py")]
    path = next((p for p in cands if p and os.path.exists(p)), None)
    if path is None:
        live = sys.modules.get("__main__")
        need = ("Selection", "run_blocks", "summarise", "shap_rank", "top_n", "make_blocks",
                "_rank_many", "Run", "add_time_features", "load_tables", "synthetic_tables")
        if live is not None and all(hasattr(live, n) for n in need):
            print("[v6] using the v6 functions already defined in this notebook kernel")
            return live
        raise FileNotFoundError("abu_ml_comprehensive_v6.py not found; set V6_FILE. Tried %s" % cands)
    name = "abu_ml_comprehensive_v6"
    if name in sys.modules and getattr(sys.modules[name], "__file__", None) == path:
        v6 = sys.modules[name]
    else:
        spec = importlib.util.spec_from_file_location(name, path)
        v6 = importlib.util.module_from_spec(spec)
        sys.modules[name] = v6
        spec.loader.exec_module(v6)
    # workers get v6's functions by value, with the settings made here
    try:
        from joblib.externals import cloudpickle          # joblib < 1.5
    except ImportError:
        import cloudpickle                                # joblib >= 1.5
    try:
        cloudpickle.register_pickle_by_value(v6)
    except ValueError:
        pass
    return v6


def _h(obj):
    return hashlib.md5(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:10]


def _pload(p):
    with open(p, "rb") as fh:
        return pickle.load(fh)


def _pdump(obj, p):
    tmp = p + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(obj, fh)
    os.replace(tmp, p)


# =============================================================================
#                         1. SELECTION FOR EVERY COMBINATION
# =============================================================================
def run_selection(v6, sel, cor, sets, R):
    combos = [dict(pareto=float(p), coupling=float(c), vif=float(v))
              for p in LEVELS['pareto'] for c in LEVELS['coupling'] for v in LEVELS['vif']]
    if not any(all(abs(cb[k] - G_BASELINE[k]) < 1e-9 for k in cb) for cb in combos):
        combos.append(dict(G_BASELINE))
    t = time.time()
    picked = [sel.run(**cb) for cb in combos]
    R.log("   %d combinations: Pareto/coupling/VIF filters in %.1f s"
          % (len(combos), time.time() - t))

    # SHAP ranking once per distinct candidate list, cached per list
    rk_path = os.path.join(R.cache_dir, "grid_rankings_%s.pkl"
                           % _h(dict(p=v6.LGB_PARAMS, t=v6.RANK_TARGET, m=v6.SHAP_MONTHS,
                                     s=v6.RANK_SEED, n=len(cor))))
    ranks = _pload(rk_path) if os.path.exists(rk_path) else {}
    need = sorted({tuple(s['candidates']) for s in picked if s['candidates']} - set(ranks))
    R.log("   distinct candidate lists: %d (%d need a SHAP ranking)"
          % (len({tuple(s['candidates']) for s in picked}), len(need)))
    if need:
        t = time.time()
        ranks.update(v6._rank_many(cor, need))
        _pdump(ranks, rk_path)
        R.log("   rankings done in %.1f min" % ((time.time() - t) / 60))

    P, N = set(sets['published19']), set(sets['new19'])
    rows = []
    for cb, s in zip(combos, picked):
        c = tuple(s['candidates'])
        final = v6.top_n(ranks[c]) if c in ranks else []
        F = set(final)
        rows.append(dict(**cb, n_coupled=len(s['aa3']), n_candidates=len(c), n_final=len(final),
                         recall_pub=len(F & P) / len(P), recall_new=len(F & N) / len(N),
                         jaccard_new=len(F & N) / max(len(F | N), 1),
                         final=json.dumps(sorted(final))))
    g = pd.DataFrame(rows)
    ids = {f: "S%03d" % i for i, f in enumerate(sorted(g['final'].unique()))}
    g['set_id'] = g['final'].map(ids)
    g.loc[g['n_final'] == 0, 'set_id'] = None
    base_key = json.dumps(sorted(sets['new19']))
    g['is_baseline'] = [all(abs(r[k] - G_BASELINE[k]) < 1e-9 for k in G_BASELINE) for _, r in g.iterrows()]
    bfinal = g.loc[g['is_baseline'], 'final'].iloc[0]
    if bfinal != base_key:
        R.log("   WARNING: the baseline combination does not reproduce new19 "
              "(check v6 settings); it is still used as the reference")
    return g, ids[bfinal]


# =============================================================================
#                         2. TRAIN + PREDICT EACH DISTINCT SET
# =============================================================================
def score_sets(v6, cor, set_feats, blocks, R, tag, reuse=None):
    """set_feats: {set_id: feats}. Returns predictions for all sets on
    `blocks`, training only the sets that have no cache file yet."""
    bkey = _h([b['bid'] for b in blocks])
    pkey = _h(dict(p=v6.LGB_PARAMS, x=v6.EXCLUDE_TEST_MONTHS, n=len(cor)))
    path = lambda feats: os.path.join(R.cache_dir, "grid_set_%s_%s_%s_%s.pkl"
                                      % (tag, _h(sorted(feats)), bkey, pkey))
    out, todo = [], {}
    for sid, feats in set_feats.items():
        p = path(feats)
        if os.path.exists(p):
            out.append(pd.read_pickle(p).assign(set=sid))
        elif reuse is not None and sorted(feats) == reuse[0]:
            r = reuse[1]
            r = r[r['bid'].astype(str).isin([b['bid'] for b in blocks])]
            if r['bid'].astype(str).nunique() == len(blocks):
                r = r.drop(columns=['set']).reset_index(drop=True)
                r.to_pickle(p)
                out.append(r.assign(set=sid))
                R.log("   %s: reused stage D predictions" % sid)
            else:
                todo[sid] = feats
        else:
            todo[sid] = feats
    R.log("   %d sets cached, %d to train on %d blocks" % (len(set_feats) - len(todo), len(todo), len(blocks)))
    ids = list(todo)
    t0 = time.time()
    for i in range(0, len(ids), BATCH_SETS):
        batch = ids[i:i + BATCH_SETS]
        specs = {sid: dict(feats=todo[sid], kind='dart', model_types=['single']) for sid in batch}
        pred = v6.run_blocks(cor, blocks, specs, R, "grid_%s_%s" % (tag, _h(batch)))
        for sid in batch:
            r = pred[pred['set'].astype(str) == sid].copy()
            r['set'] = r['set'].astype(str)
            r.drop(columns=['set']).reset_index(drop=True).to_pickle(path(todo[sid]))
            out.append(r.reset_index(drop=True))
        done = min(i + BATCH_SETS, len(ids))
        el = (time.time() - t0) / 60
        R.log("   [grid %s] %d/%d sets trained, %.1f min, ETA %.1f min"
              % (tag, done, len(ids), el, el / done * (len(ids) - done)))
    pred = pd.concat(out, ignore_index=True)
    for c in ('mode', 'set', 'model', 'target', 'bid'):
        pred[c] = pred[c].astype(str).astype('category')
    return pred


# =============================================================================
#                         3. COMPARE WITH THE G_BASELINE
# =============================================================================
def classify(row, margin):
    if row['dRMSE_hi'] < 0:
        return 'better'
    if row['dRMSE_lo'] > 0:
        return 'worse'
    return 'same'


def compare(v6, pred, base_id):
    summ, diff = v6.summarise(pred, ref_set=base_id)
    summ = summ[summ['model'] == 'single'].drop(columns='model')
    diff = diff[diff['model'] == 'single'].drop(columns=['model', 'ref'])
    b = summ[summ['set'] == base_id][['subset', 'target']].assign(set=base_id, dRMSE=0.0,
                                                                  dRMSE_lo=0.0, dRMSE_hi=0.0,
                                                                  dskill=0.0, p_better=np.nan)
    diff = pd.concat([diff, b], ignore_index=True)
    m = summ.merge(diff, on=['subset', 'target', 'set'], how='left')
    m['margin'] = np.where(m['target'] == 'dD', MARGIN_DD, MARGIN)
    m['cls'] = [classify(r, r['margin']) for _, r in m.iterrows()]
    m['within_margin'] = (m['dRMSE_lo'] > -m['margin']) & (m['dRMSE_hi'] < m['margin'])
    return m


def wide(grid, m):
    out = grid.copy()
    for subset in ('all', 'MAM'):
        for tag in ('18O', 'dD'):
            s = m[(m['subset'] == subset) & (m['target'] == tag)].set_index('set')
            k = "%s_%s" % (tag, subset)
            for c in ('RMSE', 'dRMSE', 'dRMSE_lo', 'dRMSE_hi', 'skill', 'cls', 'within_margin'):
                out["%s_%s" % (c, k)] = out['set_id'].map(s[c]) if len(s) else np.nan
    return out


def summary_counts(g):
    rows = []
    for subset in ('all', 'MAM'):
        for tag in ('18O', 'dD'):
            k = "%s_%s" % (tag, subset)
            c = g['cls_' + k].dropna()
            if c.empty:
                continue
            n = len(g)
            rows.append(dict(subset=subset, target=tag, n_combinations=n,
                             better=int((c == 'better').sum()), same=int((c == 'same').sum()),
                             worse=int((c == 'worse').sum()),
                             no_variables=int(g['set_id'].isna().sum()),
                             within_margin=int(g['within_margin_' + k].fillna(False).astype(bool).sum()),
                             pct_same_or_better=100 * float(((c == 'same') | (c == 'better')).sum()) / n,
                             pct_within_margin=100 * float(g['within_margin_' + k].fillna(False)
                                                           .astype(bool).sum()) / n,
                             best_dRMSE=float(g['dRMSE_' + k].min()),
                             worst_dRMSE=float(g['dRMSE_' + k].max()),
                             min_vars_same=int(g.loc[g['cls_' + k] != 'worse', 'n_final'].min())
                             if (g['cls_' + k] != 'worse').any() else np.nan))
    return pd.DataFrame(rows)


# =============================================================================
#                                  PLOTS
# =============================================================================
def _gplt():
    import matplotlib.pyplot as plt
    plt.rcdefaults()
    plt.rcParams.update({"font.weight": "bold", "axes.labelweight": "bold",
                         "axes.titleweight": "bold", "axes.linewidth": 1.5})
    return plt


def _lim(g, col):
    v = g[col].dropna().abs()
    return max(float(np.nanpercentile(v, 95)) if len(v) else 0.1, 1e-3)


def plot_heatmap(g, tag, subset, R):
    """(a) one panel per VIF level; Pareto (y) x coupling (x); colour dRMSE."""
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import Rectangle
    plt = _gplt()
    k = "%s_%s" % (tag, subset)
    if g['dRMSE_' + k].isna().all():
        return
    vifs, P, C = LEVELS['vif'], LEVELS['pareto'], LEVELS['coupling']
    lim = _lim(g, 'dRMSE_' + k)
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
    fig, axes = plt.subplots(1, len(vifs), figsize=(3.1 * len(vifs) + 1.2, 3.9), sharey=True)
    for a, v in zip(np.atleast_1d(axes), vifs):
        s = g[np.isclose(g['vif'], v)]
        Z = s.pivot(index='pareto', columns='coupling', values='dRMSE_' + k).reindex(index=P, columns=C)
        Nf = s.pivot(index='pareto', columns='coupling', values='n_final').reindex(index=P, columns=C)
        Cl = s.pivot(index='pareto', columns='coupling', values='cls_' + k).reindex(index=P, columns=C)
        im = a.imshow(Z.to_numpy(float), origin='lower', aspect='auto', cmap='RdBu_r', norm=norm)
        for (r, c), val in np.ndenumerate(Z.to_numpy(float)):
            n = Nf.iloc[r, c]
            cl = Cl.iloc[r, c]
            mark = {'better': '▼', 'worse': '▲'}.get(cl, '')
            txt = ('%d%s' % (n, mark)) if np.isfinite(n) else '–'
            dark = np.isfinite(val) and abs(val) > 0.6 * lim
            a.text(c, r, txt, ha='center', va='center', fontsize=8,
                   color='w' if dark else 'k', fontweight='bold')
        if np.isclose(v, G_BASELINE['vif']):
            r0, c0 = P.index(G_BASELINE['pareto']), C.index(G_BASELINE['coupling'])
            a.add_patch(Rectangle((c0 - .5, r0 - .5), 1, 1, fill=False, lw=3, ec='k'))
        a.set_xticks(range(len(C))); a.set_xticklabels(['%g' % c for c in C])
        a.set_yticks(range(len(P))); a.set_yticklabels(['%g' % p for p in P])
        a.set_title('VIF < %g' % v)
        a.set_xlabel('coupling')
    np.atleast_1d(axes)[0].set_ylabel('Pareto')
    cb = fig.colorbar(im, ax=axes, shrink=.85, extend='both')
    cb.set_label('ΔRMSE vs chosen setting (‰)\n<0 better, >0 worse')
    fig.suptitle('%s, %s: ΔRMSE of every threshold combination (number = variables kept; '
                 '▲/▼ significantly worse/better; box = chosen)' % (G_ISO[tag], SUBSETS[subset]),
                 fontsize=10)
    fig.savefig(R.path("grid_heatmap_%s_%s.png" % (tag, subset)), dpi=200, bbox_inches='tight')
    plt.close(fig)


def plot_levels(g, subset, R):
    """(b) at each level of one threshold: dRMSE of every combination."""
    plt = _gplt()
    col = {'better': '#2166ac', 'same': '0.45', 'worse': '#b2182b'}
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), sharey='row')
    rng = np.random.default_rng(0)
    for i, tag in enumerate(('18O', 'dD')):
        k = "%s_%s" % (tag, subset)
        mg = MARGIN_DD if tag == 'dD' else MARGIN
        for j, p in enumerate(('pareto', 'coupling', 'vif')):
            a = axes[i, j]
            lv = LEVELS[p]
            for x, v in enumerate(lv):
                s = g[np.isclose(g[p], v)].dropna(subset=['dRMSE_' + k])
                if np.isclose(v, G_BASELINE[p]):
                    a.axvspan(x - .45, x + .45, color='#fff2b3', zorder=0)
                xs = x + rng.uniform(-.25, .25, len(s))
                a.scatter(xs, s['dRMSE_' + k], s=18, c=[col[c] for c in s['cls_' + k]],
                          zorder=3, linewidths=0)
                if len(s):
                    a.plot([x - .3, x + .3], [s['dRMSE_' + k].median()] * 2, color='k', lw=2, zorder=4)
            a.axhspan(-mg, mg, color='0.85', zorder=1)
            a.axhline(0, color='k', lw=.8, zorder=2)
            a.set_xticks(range(len(lv))); a.set_xticklabels(['%g' % v for v in lv])
            if i == 1:
                a.set_xlabel(p)
            if j == 0:
                a.set_ylabel('%s ΔRMSE vs chosen (‰)' % G_ISO[tag])
            a.set_title('vary %s, all other thresholds over the grid' % p if i == 0 else '', fontsize=10)
    h = [plt.Line2D([], [], ls='', marker='o', color=c, label=l) for l, c in col.items()]
    h += [plt.Line2D([], [], color='k', lw=2, label='median'),
          plt.matplotlib.patches.Patch(color='0.85', label='±margin'),
          plt.matplotlib.patches.Patch(color='#fff2b3', label='chosen level')]
    fig.suptitle(SUBSETS[subset], y=0.995, fontsize=11)
    fig.legend(handles=h, loc='upper center', bbox_to_anchor=(0.5, 0.965), ncol=6, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(R.path("grid_levels_%s.png" % subset), dpi=200)
    plt.close(fig)


def plot_similarity(g, subset, R):
    """(c) dRMSE vs overlap of the selected set with new19."""
    plt = _gplt()
    s = g.dropna(subset=['set_id']).drop_duplicates('set_id')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for a, tag in zip(axes, ('18O', 'dD')):
        k = "%s_%s" % (tag, subset)
        mg = MARGIN_DD if tag == 'dD' else MARGIN
        t = s.dropna(subset=['dRMSE_' + k])
        a.axhspan(-mg, mg, color='0.88', zorder=0)
        a.axhline(0, color='k', lw=.8)
        a.errorbar(t['jaccard_new'], t['dRMSE_' + k],
                   yerr=[t['dRMSE_' + k] - t['dRMSE_lo_' + k], t['dRMSE_hi_' + k] - t['dRMSE_' + k]],
                   fmt='none', ecolor='0.6', lw=1, zorder=1)
        sc = a.scatter(t['jaccard_new'], t['dRMSE_' + k], c=t['n_final'], cmap='viridis',
                       s=40, edgecolors='k', zorder=2)
        a.set_xlabel('overlap with new19 (Jaccard)')
        a.set_ylabel('%s ΔRMSE vs chosen (‰)' % G_ISO[tag])
        a.set_xlim(-0.03, 1.03)
    fig.colorbar(sc, ax=axes, label='variables kept')
    fig.suptitle('Each distinct variable set once (%s)' % SUBSETS[subset], fontsize=10)
    fig.savefig(R.path("grid_similarity_%s.png" % subset), dpi=200, bbox_inches='tight')
    plt.close(fig)


# =============================================================================
#                                  MAIN
# =============================================================================
def grid_main(selftest=False):
    global LEVELS, N_GRID_RANDOM, N_GRID_MAM, BATCH_SETS
    t_all = time.time()
    v6 = load_v6()
    v6.N_JOBS = G_N_JOBS
    # other scripts run in the same notebook (e.g. the Fig 5/6 script) can
    # overwrite v6 globals with the same names; put back what v6 needs
    v6.TARGETS = ["Corr_18O", "Corr_dD"]
    v6.TAG = {"Corr_18O": "18O", "Corr_dD": "dD"}
    v6.LGB_PARAMS = dict(objective="regression", boosting_type="dart", metric="mse",
                         n_estimators=300, max_depth=7, feature_fraction=0.5,
                         bagging_fraction=0.8, bagging_freq=0,
                         reg_alpha=0.05, reg_lambda=0.04, verbose=-1)
    if selftest:
        here = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
        v4dir = os.path.join(here, "selftest_v4")
        v6.LGB_PARAMS['n_estimators'] = 30
        v6.N_BOOT_CI = 200
        LEVELS = dict(pareto=[0.5, 0.7, 0.9], coupling=[0.3, 0.4, 0.6], vif=[10, 50])
        N_GRID_RANDOM, N_GRID_MAM, BATCH_SETS = 8, 4, 4
        n_rand, n_mam = 12, 6
        tables = v6.synthetic_tables()
    else:
        v6.BASE_DIR = BASE_DIR
        v6.TABLES_CACHE = os.path.join(BASE_DIR, "ml_blocked_v3", "tables_cache.pkl")
        v6.MET_CSV = os.path.join(BASE_DIR, "Press_2023_", "Met_abu_.csv")
        v6.XLSX_CRDS = os.path.join(BASE_DIR, "Vapor_ABU_2023.xlsx")
        v4dir = os.path.join(BASE_DIR, "ml_comprehensive_v4")
        n_rand, n_mam = v6.N_MAIN_RANDOM, v6.N_MAIN_MAM
        tables = v6.load_tables()
    v6.OUTDIR = v4dir
    R = v6.Run(os.path.join(v4dir, "grid_v7"))
    cor = v6.add_time_features(tables['corrected'])
    sel_df = tables['uncorrected'] if v6.SELECTION_TABLE == 'uncorrected' else tables['corrected']
    n_comb = len(LEVELS['pareto']) * len(LEVELS['coupling']) * len(LEVELS['vif'])
    R.log("[grid] %d combinations: Pareto %s | coupling %s | VIF %s"
          % (n_comb, LEVELS['pareto'], LEVELS['coupling'], LEVELS['vif']))
    R.log("       chosen setting %s; selection on all data (as stage E)" % G_BASELINE)

    # ---- selection --------------------------------------------------------
    sel = v6.Selection(sel_df)
    base = sel.run(**G_BASELINE)
    new19 = v6.top_n(v6.shap_rank(cor, base['candidates']))
    sets = dict(published19=list(v6.PUBLISHED_19), new19=new19)
    js = os.path.join(v4dir, "B_predictor_sets.json")
    if os.path.exists(js):
        with open(js) as fh:
            old = json.load(fh)['sets']['new19']
        R.log("   new19 equals stage B: %s" % (sorted(old) == sorted(new19)))
    grid, base_id = run_selection(v6, sel, cor, sets, R)
    uniq = grid.dropna(subset=['set_id']).drop_duplicates('set_id')
    set_feats = {r['set_id']: json.loads(r['final']) for _, r in uniq.iterrows()}
    R.log("   -> %d distinct final sets (baseline = %s), %d combinations keep no variable"
          % (len(set_feats), base_id, int(grid['set_id'].isna().sum())))

    # ---- blocks (same draws as v4 stage D/E) --------------------------------
    blocks = v6.make_blocks(cor['time'], v6.MAIN_BLOCK_DAYS, n_rand, n_mam)
    rnd = [b for b in blocks if b['mode'] == 'random']
    mam = [b for b in blocks if b['mode'] == 'mam']
    gb = rnd[:N_GRID_RANDOM] + mam[:N_GRID_MAM]
    rest = rnd[N_GRID_RANDOM:] + mam[N_GRID_MAM:]
    R.log("   grid blocks: %d random + %d Mar-May; untouched for confirmation: %d"
          % (len(rnd[:N_GRID_RANDOM]), len(mam[:N_GRID_MAM]), len(rest)))

    reuse = None
    dp = os.path.join(v4dir, "D_heldout_predictions.pkl")
    if os.path.exists(dp):
        d = pd.read_pickle(dp)
        d = d[(d['set'].astype(str) == 'new19') & (d['model'].astype(str) == 'single')]
        reuse = (sorted(new19), d)

    # ---- train + score ------------------------------------------------------
    R.log("\n[grid] training each distinct set on the grid blocks")
    pred = score_sets(v6, cor, set_feats, gb, R, "grid", reuse)
    m = compare(v6, pred, base_id)
    g = wide(grid, m)
    g.to_csv(R.path("grid_results.csv"), index=False)
    m.to_csv(R.path("grid_sets.csv"), index=False)
    S = summary_counts(g)
    S.to_csv(R.path("grid_summary.csv"), index=False)
    R.log("\n[grid] counts over %d combinations (classes from the 95 %% paired CI; margin "
          "%.2f‰ d18O / %.2f‰ dD):" % (len(g), MARGIN, MARGIN_DD))
    R.log(S.round(3).to_string(index=False))

    # ---- confirm 'better' sets on untouched blocks ---------------------------
    better = sorted(set(m.loc[(m['cls'] == 'better') & (m['set'] != base_id), 'set']))
    if better and CONFIRM_BETTER and rest:
        R.log("\n[confirm] %d set(s) better on the grid blocks: %s -> rerun on %d untouched blocks"
              % (len(better), better, len(rest)))
        cf = {sid: set_feats[sid] for sid in better + [base_id]}
        pc = score_sets(v6, cor, cf, rest, R, "confirm", reuse)
        mc = compare(v6, pc, base_id)
        mc = mc[mc['set'] != base_id]
        mc.to_csv(R.path("grid_confirm.csv"), index=False)
        R.log(mc[['subset', 'target', 'set', 'RMSE', 'dRMSE', 'dRMSE_lo', 'dRMSE_hi', 'cls']]
              .round(3).to_string(index=False))
        for sid in better:
            R.log("   %s = %s" % (sid, set_feats[sid]))
            R.log("      vs new19: + %s  - %s" % (sorted(set(set_feats[sid]) - set(new19)),
                                                  sorted(set(new19) - set(set_feats[sid]))))
    elif not better:
        R.log("\n[confirm] no combination is significantly better than the chosen setting")

    # ---- plots ----------------------------------------------------------------
    for subset in ('all', 'MAM'):
        for tag in ('18O', 'dD'):
            plot_heatmap(g, tag, subset, R)
        plot_levels(g, subset, R)
        plot_similarity(g, subset, R)

    R.log("\n[done] %.1f min. Outputs in %s" % ((time.time() - t_all) / 60, R.out))
    R.save_report()
    return g, S


if __name__ == "__main__":
    if "ipykernel" not in sys.modules:
        import matplotlib
        matplotlib.use("Agg")
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args, _ = ap.parse_known_args()
    grid_main(selftest=args.selftest)
