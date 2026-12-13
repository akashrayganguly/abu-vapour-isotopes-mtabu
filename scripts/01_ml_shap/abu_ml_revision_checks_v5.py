#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
=============================================================================
 Mt. Abu vapour isotopes -- EXTRA REVISION CHECKS v5   (revision, part 1)
 Needs abu_ml_comprehensive_v6.py in the same folder (its stage A-G
 functions are those of v4 and are reused, so the data, selection, models
 and blocks are identical).
=============================================================================

 1. NESTED SELECTION (reviewer 2, point 5)
    For N held-out 2-day blocks (the first blocks of the v4 main run):
    Pareto -> coupling -> VIF -> SHAP ranking -> top 19 are redone on the
    TRAINING rows only (MinMax scaling too), then the model is refitted and
    the block predicted. Compared, on the same blocks, with the fixed new19
    chosen on all data. Selection table rows within 5 h of the block are
    also removed (UTC vs local time).

 2. PERSISTENCE BASELINE (reviewer 2, point 5)
    From the v4 held-out predictions (no refits): last observation before
    the block, and climatology + last anomaly. Scored next to the model and
    the hour x month climatology with the same block-bootstrap CIs.

 3. OZONE CONFOUNDERS (reviewer 1, point 3; reviewer 2, point 7)
    new19 + controls (t_850, r_850, VPD at 850 hPa, skt, sshf, slhf, blh),
    and + controls + day of year. Same 2-day block bootstrap as v4 stage G,
    same seeds (paired): o3_900 importance, dependence band and breakpoint
    with and without controls. Plus the partial correlation of each isotope
    with o3_900 in Mar-May given the controls (block-bootstrap CI).

 4. FIG 6-STYLE SHAP FOR new19
    Four Fig 6 panels (o3_900, t_300, pv_700, q_700), Mar-May, for three
    recipes, so the change in SHAP range can be traced to its cause:
      fig6    : default dart, 75 % random split (rs 22/42), interventional
                SHAP, Mar-May background  (= the manuscript recipe)
      pub_int : published hyperparameters, all data, interventional SHAP
      pub_path: published hyperparameters, all data, path-dependent SHAP
                (= v4 stage G)
    For new19 and, as reference, published19 (same recipe as Fig 6).

 Run:   python abu_ml_revision_checks_v5.py             (real data)
        python abu_ml_revision_checks_v5.py --selftest  (synthetic)
        --parts 1234 to run only some parts
=============================================================================
"""

import os
import sys
import json
import time
import argparse
import warnings

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
sys.path.insert(0, HERE)
try:                                          # v6 (superset of v4) next to this file
    import abu_ml_comprehensive_v6 as v4      # noqa: E402  (v6 = v4 stages A-G + stage H)
except ModuleNotFoundError:                   # v4 was run in a cell of this notebook:
    if all(k in globals() for k in ("shap_bootstrap", "Selection", "summarise", "run_blocks")):
        import types                          # use the functions already in the kernel;
        _ok = (types.FunctionType, type, types.ModuleType, int, float, str, bool, list,
               dict, tuple, set, type(None), pd.Timedelta)   # only what can be sent
        v4 = types.SimpleNamespace(**{k: v for k, v in dict(globals()).items()  # to workers
                                      if not k.startswith('_') and isinstance(v, _ok)
                                      and k not in ('In', 'Out', 'get_ipython', 'exit', 'quit')})
        print("[v5] using the v4 functions already defined in this notebook")
    else:
        raise ModuleNotFoundError("Keep abu_ml_comprehensive_v6.py next to this script.")

warnings.filterwarnings("ignore")

# =============================================================================
#                                  CONFIG
# =============================================================================
BASE_DIR = v4.BASE_DIR                          # data/ folder, set in abu_ml_comprehensive_v6.py
V4_OUT   = os.path.join(BASE_DIR, "ml_comprehensive_v4")
OUTDIR   = os.path.join(BASE_DIR, "ml_checks_v5")

N_NESTED_RANDOM = 50            # first N random 2-day blocks of the v4 run
N_NESTED_MAM    = 20            # first N Mar-May blocks
NESTED_PAD_H    = 5             # selection rows within 5 h of the block removed

CONTROLS = ["t_850", "r_850", "vpd_850", "skt", "sshf", "slhf", "blh"]
B_CONF   = 50                   # bootstrap refits per confounder variant
N_PCORR_BOOT = 1000

FIG6_FEATURES = ["o3_900", "t_300", "pv_700", "q_700"]
SHAP_BG_MAX = 1000              # interventional background (Mar-May rows)


# =============================================================================
def load(selftest):
    if selftest:
        t = v4.synthetic_tables()
    else:
        t = v4.load_tables()
    cor = v4.add_time_features(t['corrected'])
    # VPD at 850 hPa (kPa) from t_850 (K) and r_850 (%)
    tc = cor['t_850'] - 273.15
    es = 0.6108 * np.exp(17.27 * tc / (tc + 237.3))
    cor['vpd_850'] = es * (1 - cor['r_850'].clip(0, 100) / 100)
    return t['uncorrected'], t['corrected'], cor


def sets_from_v4(R):
    p = os.path.join(V4_OUT, "B_predictor_sets.json")
    if os.path.exists(p):
        with open(p) as fh:
            s = json.load(fh)['sets']
        R.log("[sets] read from %s" % p)
        return s
    return None


def make_sets(unc, cor_raw, cor, R):
    s = sets_from_v4(R)
    if s is not None:
        return s
    sel_df = unc if v4.SELECTION_TABLE == 'uncorrected' else cor_raw
    base = v4.Selection(sel_df).run(**v4.BASELINE)
    new19 = v4.top_n(v4.shap_rank(cor, base['candidates']))
    R.log("[sets] recomputed (v4 output not found)")
    return dict(published19=list(v4.PUBLISHED_19), new19=new19,
                core15=[f for f in v4.PUBLISHED_19 if f in new19],
                candidates=base['candidates'])


# =============================================================================
#                          1. NESTED SELECTION
# =============================================================================
def nested_one(unc, cor_raw, cor, block, fixed):
    s, e = block['start'], block['end']
    pad = pd.Timedelta(hours=NESTED_PAD_H)
    sel_src = unc if v4.SELECTION_TABLE == 'uncorrected' else cor_raw
    sel_tr = sel_src[(sel_src['time'] < s - pad) | (sel_src['time'] >= e + pad)].reset_index(drop=True)
    mask = ((cor['time'] >= s) & (cor['time'] < e)).to_numpy()
    tr, te = cor.loc[~mask], cor.loc[mask]
    base = v4.Selection(sel_tr).run(**v4.BASELINE)
    feats = v4.top_n(v4.shap_rank(tr, base['candidates'])) if base['candidates'] else fixed
    clim = {tg: v4.climatology(tr, te, tg) for tg in v4.TARGETS}
    rows = []
    for name, f in (('nested', feats), ('fixed_new19', fixed)):
        pr = v4.fit_predict(tr, te, f, block['seed'])
        for tg in v4.TARGETS:
            rows.append(pd.DataFrame(dict(bid=block['bid'], mode=block['mode'], time=te['time'].to_numpy(),
                                          set=name, model='single', target=v4.TAG[tg],
                                          obs=te[tg].to_numpy(), pred=pr[tg], clim=clim[tg])))
    return pd.concat(rows, ignore_index=True), dict(bid=block['bid'], feats=feats,
                                                    n_cand=len(base['candidates']))


def part_nested(unc, cor_raw, cor, sets, R):
    from joblib import Parallel, delayed, parallel_config
    blocks = v4.make_blocks(cor['time'], v4.MAIN_BLOCK_DAYS, N_NESTED_RANDOM, N_NESTED_MAM)
    R.log("\n[1] nested selection: %d random + %d Mar-May %d-day blocks"
          % (N_NESTED_RANDOM, N_NESTED_MAM, v4.MAIN_BLOCK_DAYS))

    def run():
        with parallel_config(backend="loky", inner_max_num_threads=1):
            res = Parallel(n_jobs=v4.N_JOBS, verbose=5)(
                delayed(nested_one)(unc, cor_raw, cor, b, sets['new19']) for b in blocks)
        return pd.concat([r[0] for r in res], ignore_index=True), [r[1] for r in res]
    pred, info = R.cached("nested", dict(b=[b['bid'] for b in blocks], f=sets['new19'],
                                         p=v4.LGB_PARAMS, x=v4.EXCLUDE_TEST_MONTHS,
                                         t=v4.SELECTION_TABLE, pad=NESTED_PAD_H), run)
    for c in ('mode', 'set', 'model', 'target', 'bid'):
        pred[c] = pred[c].astype('category')
    summ, diff = v4.summarise(pred, ref_set='fixed_new19')
    summ.to_csv(R.path("1_nested_summary.csv"), index=False)
    diff.to_csv(R.path("1_nested_vs_fixed.csv"), index=False)
    R.log(summ[['subset', 'target', 'set', 'RMSE', 'RMSE_lo', 'RMSE_hi', 'clim_RMSE', 'R2', 'skill']]
          .round(3).to_string(index=False))
    R.log("   nested minus fixed (positive = the fixed set gained from seeing the test block):")
    R.log(diff[['subset', 'target', 'dRMSE', 'dRMSE_lo', 'dRMSE_hi']].round(3).to_string(index=False))
    fr = pd.Series([f for i in info for f in i['feats']]).value_counts() / len(info)
    jac = [len(set(i['feats']) & set(sets['new19'])) / len(set(i['feats']) | set(sets['new19'])) for i in info]
    ov = [len(set(i['feats']) & set(sets['new19'])) for i in info]
    R.log("   overlap of the nested 19 with new19: median %d/19 (range %d-%d); Jaccard median %.2f"
          % (np.median(ov), min(ov), max(ov), np.median(jac)))
    fr.rename('freq_selected').to_frame().assign(in_new19=lambda d: d.index.isin(sets['new19'])).to_csv(
        R.path("1_nested_selection_frequency.csv"))
    R.log("   selected in >= 80 %% of folds: %s" % fr[fr >= .8].index.tolist())


# =============================================================================
#                          2. PERSISTENCE BASELINE
# =============================================================================
def part_persistence(cor, sets, R):
    R.log("\n[2] persistence baselines")
    p = os.path.join(V4_OUT, "D_heldout_predictions.pkl")
    if os.path.exists(p):
        pred = pd.read_pickle(p)
        R.log("   using %s" % p)
    else:
        R.log("   v4 predictions not found: running new19 blocks")
        blocks = v4.make_blocks(cor['time'], v4.MAIN_BLOCK_DAYS, v4.N_MAIN_RANDOM, v4.N_MAIN_MAM)
        pred = v4.run_blocks(cor, blocks, {'new19': dict(feats=sets['new19'], kind='dart',
                                                          model_types=['single'])}, R, "persistence")
    ref = pred[(pred['set'] == 'new19') & (pred['model'] == 'single')].copy()
    ref['set'] = ref['set'].astype(str)
    ser = cor.set_index('time')
    rows = []
    for bid, d in ref.groupby('bid', observed=True):
        t0 = d['time'].min()
        t1 = d['time'].max()
        before = ser[ser.index < t0]
        if before.empty:
            continue
        last_t = before.index[-1]
        train = cor[(cor['time'] < t0) | (cor['time'] > t1)]
        last_row = cor[cor['time'] == last_t].iloc[[0]]
        for tg in v4.TARGETS:
            tag = v4.TAG[tg]
            dd = d[d['target'] == tag]
            last = before[tg].iloc[-1]
            anom = last - v4.climatology(train, last_row, tg)[0]
            rows.append(dd.assign(set='persistence', pred=last))
            rows.append(dd.assign(set='clim+last_anomaly', pred=dd['clim'] + anom))
    allp = pd.concat([ref] + rows, ignore_index=True)
    for c in ('mode', 'set', 'model', 'target', 'bid'):
        allp[c] = allp[c].astype(str).astype('category')
    summ, diff = v4.summarise(allp, ref_set='new19')
    summ.to_csv(R.path("2_persistence_summary.csv"), index=False)
    diff.to_csv(R.path("2_persistence_vs_new19.csv"), index=False)
    R.log(summ[['subset', 'target', 'set', 'RMSE', 'RMSE_lo', 'RMSE_hi', 'clim_RMSE', 'R2', 'skill']]
          .round(3).to_string(index=False))


# =============================================================================
#                          3. OZONE CONFOUNDERS
# =============================================================================
def partial_corr(cor, controls, R):
    """r(isotope, o3_900 | controls) on Mar-May rows; CI from 2-day chunks."""
    mam = cor[cor['Month'].isin(v4.SHAP_MONTHS)].reset_index(drop=True)
    chunks = v4.chunk_rows(mam['time'], v4.MAIN_BLOCK_DAYS)
    rows = []

    def pr(d, y, ctrl):
        Z = np.column_stack([np.ones(len(d))] + [d[c].to_numpy(float) for c in ctrl])
        ry = d[y] - Z @ np.linalg.lstsq(Z, d[y].to_numpy(float), rcond=None)[0]
        rx = d['o3_900'] - Z @ np.linalg.lstsq(Z, d['o3_900'].to_numpy(float), rcond=None)[0]
        return np.corrcoef(rx, ry)[0, 1]
    rng = np.random.default_rng(0)
    variants = {'none': [], 'controls': controls, 'controls+doy': controls + v4.DOY_FEATURES,
                'doy only': v4.DOY_FEATURES}
    for tg in v4.TARGETS:
        for name, ctrl in variants.items():
            r0 = pr(mam, tg, ctrl)
            bs = []
            for _ in range(N_PCORR_BOOT):
                idx = np.concatenate([chunks[i] for i in rng.integers(0, len(chunks), len(chunks))])
                bs.append(pr(mam.iloc[idx], tg, ctrl))
            rows.append(dict(target=v4.TAG[tg], controls=name, r=r0, lo=np.percentile(bs, 2.5),
                             hi=np.percentile(bs, 97.5)))
    t = pd.DataFrame(rows)
    t.to_csv(R.path("3_partial_correlation_o3_900.csv"), index=False)
    R.log("   partial correlation, isotope vs o3_900, Mar-May (95 % block-bootstrap CI):")
    R.log(t.round(3).to_string(index=False))


def part_confounders(cor, sets, R):
    ctrl = [c for c in CONTROLS if c in cor]
    R.log("\n[3] ozone confounders; controls: %s" % ctrl)
    mam = cor[cor['Month'].isin(v4.SHAP_MONTHS)]
    R.log("   Mar-May correlation of o3_900 with: %s"
          % {c: round(float(np.corrcoef(mam['o3_900'], mam[c])[0, 1]), 2) for c in ctrl + ['doy_cos']})
    partial_corr(cor, ctrl, R)
    base = sets['new19']
    variants = {'new19': base,
                'new19+controls': base + [c for c in ctrl if c not in base],
                'new19+controls+doy': base + [c for c in ctrl if c not in base] + v4.DOY_FEATURES}
    bts, I, Bk = {}, [], []
    for name, f in variants.items():
        bts[name] = R.cached("conf_" + name.replace('+', '_'),
                             dict(f=f, B=B_CONF, L=v4.MAIN_BLOCK_DAYS, p=v4.LGB_PARAMS,
                                  d=v4.DEP_FEATURES, n=v4.N_DEP_BINS),
                             lambda f=f, name=name: v4.shap_bootstrap(cor, f, B_CONF, R, name))
        a, _, c = v4.summarise_boot(bts[name], name)
        I.append(a); Bk.append(c)
    I, Bk = pd.concat(I), pd.concat(Bk)
    I.to_csv(R.path("3_confounders_importance.csv"), index=False)
    Bk.to_csv(R.path("3_confounders_breakpoints.csv"), index=False)
    o3 = I[I['feature'] == 'o3_900'][['set', 'target', 'imp_mean', 'imp_lo', 'imp_hi', 'rank_full',
                                       'rank_lo', 'rank_hi']]
    R.log("   o3_900 mean|SHAP| and rank, Mar-May:")
    R.log(o3.round(3).to_string(index=False))
    R.log("   o3_900 breakpoint (ppbv):")
    R.log(Bk[['set', 'target', 'break_full', 'break_lo', 'break_hi', 'slope_below_full',
              'slope_above_full']].round(3).to_string(index=False))
    plot_confounders(bts, I, Bk, R)


def plot_confounders(bts, I, Bk, R):
    import matplotlib.pyplot as plt
    cols = {'new19': '#c0392b', 'new19+controls': '#2e86c1', 'new19+controls+doy': '#7f8c8d'}
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    for j, tag in enumerate(('18O', 'dD')):
        a = ax[j]
        for name, bt in bts.items():
            if 'o3_900' not in bt['dep_f']:
                continue
            e = bt['edges']['o3_900']
            mid = 0.5 * (e[:-1] + e[1:])
            M = np.array([r[tag]['dep']['o3_900'] for r in bt['res'][1:]])
            a.fill_between(mid, np.nanpercentile(M, 2.5, 0), np.nanpercentile(M, 97.5, 0),
                           color=cols[name], alpha=.2)
            a.plot(mid, np.nanmedian(M, 0), '-o', ms=3, color=cols[name], label=name)
        a.axhline(0, color='k', lw=.6)
        a.set_xlabel('o3_900 (ppbv)'); a.set_ylabel('SHAP %s (‰)' % v4.ISO[tag]); a.legend(fontsize=7)
        a.set_title('o3_900 dependence, Mar-May, %s' % v4.ISO[tag], fontsize=10)
    a = ax[2]
    o3 = I[I['feature'] == 'o3_900']
    for k, (name, c) in enumerate(cols.items()):
        for j, tag in enumerate(('18O', 'dD')):
            s = o3[(o3['set'] == name) & (o3['target'] == tag)]
            if s.empty:
                continue
            ref = o3[(o3['set'] == 'new19') & (o3['target'] == tag)]['imp_mean'].iloc[0]
            y = s['imp_mean'].iloc[0] / ref
            a.errorbar(j + 0.25 * (k - 1), y, yerr=[[y - s['imp_lo'].iloc[0] / ref],
                                                    [s['imp_hi'].iloc[0] / ref - y]],
                       fmt='o', color=c, capsize=3, label=name if j == 0 else None)
    a.set_xticks([0, 1]); a.set_xticklabels([v4.ISO['18O'], v4.ISO['dD']])
    a.axhline(0, color='k', lw=.6); a.axhline(1, color='0.6', ls=':')
    a.set_ylabel('o3_900 mean|SHAP| relative to new19'); a.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(R.path("3_ozone_confounders.png"), dpi=200); plt.close(fig)


# =============================================================================
#                          4. FIG 6-STYLE SHAP
# =============================================================================
def shap_recipe(cor, feats, recipe, tg):
    import lightgbm as lgb
    from sklearn.model_selection import train_test_split
    mam = cor[cor['Month'].isin(v4.SHAP_MONTHS)]
    if recipe == 'fig6':
        Xtr, _, ytr, _ = train_test_split(cor[feats], cor[tg], test_size=0.25, random_state=22)
        m = lgb.LGBMRegressor(objective='regression', boosting_type='dart', metric='mse',
                              random_state=42, verbose=-1, n_jobs=1).fit(Xtr, ytr)
    else:
        m = v4.make_model(v4.RANK_SEED).fit(cor[feats], cor[tg])
    X = mam[feats]
    if recipe == 'pub_path':
        return pd.DataFrame(m.predict(X, pred_contrib=True)[:, :-1], columns=feats, index=X.index)
    import shap
    bg = shap.maskers.Independent(X, max_samples=SHAP_BG_MAX)
    return pd.DataFrame(shap.Explainer(m, bg)(X, check_additivity=False).values,
                        columns=feats, index=X.index)


def part_fig6(cor, sets, R):
    from joblib import Parallel, delayed
    R.log("\n[4] Fig 6-style SHAP, recipes fig6 / pub_int / pub_path")
    jobs = [(s, r, tg) for s in ('published19', 'new19') for r in ('fig6', 'pub_int', 'pub_path')
            for tg in v4.TARGETS]
    res = R.cached("fig6_style", dict(s={k: sets[k] for k in ('published19', 'new19')},
                                      p=v4.LGB_PARAMS, bg=SHAP_BG_MAX),
                   lambda: dict(zip(jobs, Parallel(n_jobs=v4.N_JOBS)(
                       delayed(shap_recipe)(cor, sets[s], r, tg) for s, r, tg in jobs))))
    mam = cor[cor['Month'].isin(v4.SHAP_MONTHS)]
    rows = []
    for (s, r, tg), sv in res.items():
        for f in FIG6_FEATURES:
            if f in sv:
                v = sv[f].to_numpy()
                rows.append(dict(set=s, recipe=r, target=v4.TAG[tg], feature=f,
                                 p1=np.percentile(v, 1), p99=np.percentile(v, 99),
                                 range_1_99=np.percentile(v, 99) - np.percentile(v, 1),
                                 mean_abs=np.abs(v).mean()))
    t = pd.DataFrame(rows)
    t.to_csv(R.path("4_fig6_style_ranges.csv"), index=False)
    R.log(t[t['target'] == '18O'].pivot_table(index=['feature', 'set'], columns='recipe',
                                               values='range_1_99').round(2).to_string())
    import matplotlib.pyplot as plt
    cols = {'o3_900': 'red', 't_300': 'tab:blue', 'pv_700': 'green', 'q_700': 'green'}
    for tag, tg in (('18O', 'Corr_18O'), ('dD', 'Corr_dD')):
        rowsp = [('published19', 'fig6'), ('new19', 'fig6'), ('new19', 'pub_int'), ('new19', 'pub_path')]
        fig, ax = plt.subplots(len(rowsp), 4, figsize=(17, 3.8 * len(rowsp)), sharex='col')
        for i, (s, r) in enumerate(rowsp):
            sv = res[(s, r, tg)]
            for j, f in enumerate(FIG6_FEATURES):
                a = ax[i, j]
                if f not in sv:
                    a.set_visible(False); continue
                x, lab = v4.to_units(f, mam.loc[sv.index, f].to_numpy())
                a.scatter(x, sv[f], s=3, color=cols[f], alpha=.6, rasterized=True)
                a.axhline(0, color='k', lw=.5)
                a.set_title('%s | %s' % (s, r), fontsize=9)
                a.set_xlabel(lab, fontsize=8)
                if j == 0:
                    a.set_ylabel('SHAP %s (‰)' % v4.ISO[tag])
            # same y-limits along each column, so ranges compare directly
        for j in range(4):
            lims = [ax[i, j].get_ylim() for i in range(len(rowsp)) if ax[i, j].get_visible()]
            if lims:
                lo, hi = min(l[0] for l in lims), max(l[1] for l in lims)
                for i in range(len(rowsp)):
                    ax[i, j].set_ylim(lo, hi)
        fig.suptitle('Mar-May SHAP, %s. Row 1 = manuscript Fig 6 recipe; rows 2-4 = new19 '
                     'with each recipe' % v4.ISO[tag])
        fig.tight_layout(); fig.savefig(R.path("4_fig6_style_%s.png" % tag), dpi=170); plt.close(fig)


# =============================================================================
def main(selftest=False, parts="1234"):
    global OUTDIR, N_NESTED_RANDOM, N_NESTED_MAM, B_CONF, N_PCORR_BOOT, SHAP_BG_MAX, V4_OUT
    t0 = time.time()
    if selftest:
        OUTDIR = os.path.join(HERE, "selftest_v5")
        V4_OUT = os.path.join(HERE, "selftest_v4")
        v4.LGB_PARAMS['n_estimators'] = 30
        v4.N_MAIN_RANDOM, v4.N_MAIN_MAM, v4.N_BOOT_CI = 12, 6, 200
        N_NESTED_RANDOM, N_NESTED_MAM, B_CONF, N_PCORR_BOOT, SHAP_BG_MAX = 6, 3, 4, 100, 100
    R = v4.Run(OUTDIR)
    unc, cor_raw, cor = load(selftest)
    sets = make_sets(unc, cor_raw, cor, R)
    R.log("   new19: %s" % sets['new19'])
    if '1' in parts:
        part_nested(unc, cor_raw, cor, sets, R)
    if '2' in parts:
        part_persistence(cor, sets, R)
    if '3' in parts:
        part_confounders(cor, sets, R)
    if '4' in parts:
        part_fig6(cor, sets, R)
    R.log("\n[done] %.1f min. Outputs in %s" % ((time.time() - t0) / 60, OUTDIR))
    R.save_report()


if __name__ == "__main__":
    if "ipykernel" not in sys.modules:
        import matplotlib
        matplotlib.use("Agg")
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--parts", default="1234")
    a, _ = ap.parse_known_args()
    main(selftest=a.selftest, parts=a.parts)
