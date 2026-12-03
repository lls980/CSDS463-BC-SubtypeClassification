"""Robustness of the main comparisons: three training seeds (42 = the v1 runs, 43, 44) and a 448 px ROI input.

For whole image, centre crop and heatmap box ROI it reports, per seed and as mean +/- SD over seeds:
pooled out-of-fold AUC (raw probabilities, as in compare_runs) and the mean of the five fold AUCs.
It also builds a 3-seed ensemble per model (average of within-fold percentile ranks) and repeats the
paired bootstrap comparisons on those ensembles, plus the whole + ROI average fusion (with whole + centre as control).
Finally it compares the 448 px heatmap box ROI run with the 224 px one.

Usage (from the 1projectfinal folder):
    .venv\\Scripts\\python.exe scripts\\seed_analysis.py
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from compare_runs import ROOT, paired_diff
from final_analysis import clinical_plus_image

MODELS = {'whole': 'whole', 'center': 'center', 'roi_box': 'roi_box_max'}
SEEDS = {42: '_v1', 43: '_s43', 44: '_s44'}
OUT = ROOT / 'results' / 'robustness'


def read(run):
    p = pd.read_csv(ROOT / 'results' / run / 'test_predictions_patient.csv')
    p['rank'] = p.groupby('fold')['prob'].rank(pct=True)
    return p.set_index('patient_id').sort_index()


def auc_ci(y, s, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    a = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) > 1:
            a.append(roc_auc_score(y[i], s[i]))
    return roc_auc_score(y, s), *np.percentile(a, [2.5, 97.5])


def fold_mean(p):
    return np.mean([roc_auc_score(g.luminal, g.prob) for _, g in p.groupby('fold')])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    preds = {(m, s): read(base + suf) for m, base in MODELS.items() for s, suf in SEEDS.items()}
    ref = preds[('whole', 42)]
    y = ref.luminal.values
    for p in preds.values():
        assert (p.index == ref.index).all() and (p.fold == ref.fold).all()

    # 1. per seed and mean +/- SD
    rows = [{'model': m, 'seed': s, 'pooled_auc': roc_auc_score(p.luminal, p.prob), 'mean_fold_auc': fold_mean(p)}
            for (m, s), p in preds.items()]
    per_seed = pd.DataFrame(rows)
    summ = per_seed.groupby('model')[['pooled_auc', 'mean_fold_auc']].agg(['mean', 'std'])
    print('Per seed:\n', per_seed.round(3).to_string(index=False))
    print('\nMean +/- SD over 3 seeds:\n', summ.round(3).to_string())

    # 2. paired differences within each seed (raw probabilities, same as the v1 tables)
    pairs = [('roi_box', 'center'), ('whole', 'center'), ('roi_box', 'whole')]
    diffs = []
    for s in SEEDS:
        for a, b in pairs:
            diffs.append((f'seed {s}', a, b, *paired_diff(y, preds[(a, s)].prob.values, preds[(b, s)].prob.values)))
        fw = (preds[('whole', s)]['rank'] + preds[('roi_box', s)]['rank']).values / 2
        fc = (preds[('whole', s)]['rank'] + preds[('center', s)]['rank']).values / 2
        fold = ref.fold.values
        for name, v in [('avg(whole+roi_box)', fw), ('avg(whole+center)', fc)]:
            fm = np.mean([roc_auc_score(y[fold == f], v[fold == f]) for f in np.unique(fold)])
            per_seed.loc[len(per_seed)] = [name, s, roc_auc_score(y, v), fm]
        diffs.append((f'seed {s}', 'avg(whole+roi_box)', 'whole', *paired_diff(y, fw, preds[('whole', s)]['rank'].values)))
        diffs.append((f'seed {s}', 'avg(whole+roi_box)', 'avg(whole+center)', *paired_diff(y, fw, fc)))

    summ = per_seed.groupby('model')[['pooled_auc', 'mean_fold_auc']].agg(['mean', 'std'])
    print('\nWith rank-average fusion, mean +/- SD:\n', summ.round(3).to_string())

    # 3. 3-seed ensembles
    ens = {m: np.mean([preds[(m, s)]['rank'].values for s in SEEDS], axis=0) for m in MODELS}
    ens['avg(whole+roi_box)'] = (ens['whole'] + ens['roi_box']) / 2
    ens['avg(whole+center)'] = (ens['whole'] + ens['center']) / 2
    ens_rows = []
    for k, v in ens.items():
        auc, lo, hi = auc_ci(y, v)
        fm = np.mean([roc_auc_score(y[ref.fold.values == f], v[ref.fold.values == f]) for f in sorted(ref.fold.unique())])
        ens_rows.append({'model': f'ensemble3 {k}', 'auc': auc, 'lo': lo, 'hi': hi, 'mean_fold_auc': fm})
    ens_t = pd.DataFrame(ens_rows)
    print('\n3-seed ensembles (average within-fold rank):\n', ens_t.round(3).to_string(index=False))
    for a, b in pairs + [('avg(whole+roi_box)', 'whole'), ('avg(whole+roi_box)', 'avg(whole+center)')]:
        diffs.append(('ensemble3', a, b, *paired_diff(y, ens[a], ens[b])))

    # 4. 448 px vs 224 px heatmap box ROI (seed 42)
    p448 = ROOT / 'results' / 'roi_box_max_448_v1' / 'test_predictions_patient.csv'
    res448 = None
    if p448.exists():
        r448, r224 = read('roi_box_max_448_v1'), preds[('roi_box', 42)]
        assert (r448.index == ref.index).all()
        auc, lo, hi = auc_ci(y, r448.prob.values)
        res448 = {'model': 'roi_box_max_448_v1', 'auc': auc, 'lo': lo, 'hi': hi, 'mean_fold_auc': fold_mean(r448)}
        print('\n448 px ROI:', {k: round(v, 3) if isinstance(v, float) else v for k, v in res448.items()})
        abn = pd.read_csv(ROOT / 'results' / 'clinical_baseline' / 'oof_predictions.csv').set_index('patient_id').loc[ref.index, 'abnormality'].values
        for a in np.unique(abn):
            m = abn == a
            res448[f'auc_{a}'] = roc_auc_score(y[m], r448.prob.values[m])
            res448[f'auc224_{a}'] = roc_auc_score(y[m], r224.prob.values[m])
        print('   by lesion type (448 vs 224):', {k: round(v, 3) for k, v in res448.items() if k.startswith('auc_') or k.startswith('auc224')})
        diffs.append(('seed 42', 'roi_box 448px', 'roi_box 224px', *paired_diff(y, r448.prob.values, r224.prob.values)))
        diffs.append(('seed 42', 'roi_box 448px', 'center', *paired_diff(y, r448.prob.values, preds[('center', 42)].prob.values)))
        diffs.append(('seed 42', 'roi_box 448px', 'whole', *paired_diff(y, r448.prob.values, preds[('whole', 42)].prob.values)))
        f448 = (preds[('whole', 42)]['rank'].values + r448['rank'].values) / 2
        diffs.append(('seed 42', 'avg(whole+roi_448)', 'whole', *paired_diff(y, f448, preds[('whole', 42)]['rank'].values)))
    else:
        print('\n448 px run not finished yet')

    # 4b. frozen-branch fusion for every seed (if all three runs exist)
    fz = {42: 'fusion_frozen_v1', 43: 'fusion_frozen_s43', 44: 'fusion_frozen_s44'}
    if all((ROOT / 'results' / r / 'test_predictions_patient.csv').exists() for r in fz.values()):
        fzp = {s: read(r) for s, r in fz.items()}
        for s, p in fzp.items():
            assert (p.index == ref.index).all()
            per_seed.loc[len(per_seed)] = ['frozen_fusion', s, roc_auc_score(y, p.prob), fold_mean(p)]
            diffs.append((f'seed {s}', 'frozen_fusion', 'whole', *paired_diff(y, p.prob.values, preds[('whole', s)].prob.values)))
        ens['frozen_fusion'] = np.mean([p['rank'].values for p in fzp.values()], axis=0)
        auc, lo, hi = auc_ci(y, ens['frozen_fusion'])
        ens_t.loc[len(ens_t)] = ['ensemble3 frozen_fusion', auc, lo, hi, np.nan]
        diffs.append(('ensemble3', 'frozen_fusion', 'whole', *paired_diff(y, ens['frozen_fusion'], ens['whole'])))
        summ = per_seed.groupby('model')[['pooled_auc', 'mean_fold_auc']].agg(['mean', 'std'])
        print('\nWith frozen fusion, mean +/- SD:\n', summ.round(3).to_string())
        print(ens_t.round(3).to_string(index=False))
    else:
        print('\nfrozen fusion for seeds 43/44 not finished yet')

    # 4d. exploratory: whole image + heatmap as a 2nd input channel (soft guidance), three seeds
    hmr = {42: 'whole_hm_v1', 43: 'whole_hm_s43', 44: 'whole_hm_s44'}
    if all((ROOT / 'results' / r / 'test_predictions_patient.csv').exists() for r in hmr.values()):
        hmp = {s: read(r) for s, r in hmr.items()}
        for s, p in hmp.items():
            assert (p.index == ref.index).all()
            per_seed.loc[len(per_seed)] = ['whole_hm', s, roc_auc_score(y, p.prob), fold_mean(p)]
            diffs.append((f'seed {s}', 'whole_hm', 'whole', *paired_diff(y, p.prob.values, preds[('whole', s)].prob.values)))
        ens['whole_hm'] = np.mean([p['rank'].values for p in hmp.values()], axis=0)
        auc, lo, hi = auc_ci(y, ens['whole_hm'])
        fold = ref.fold.values
        fm = np.mean([roc_auc_score(y[fold == f], ens['whole_hm'][fold == f]) for f in np.unique(fold)])
        ens_t.loc[len(ens_t)] = ['ensemble3 whole_hm', auc, lo, hi, fm]
        diffs.append(('ensemble3', 'whole_hm', 'whole', *paired_diff(y, ens['whole_hm'], ens['whole'])))
        summ = per_seed.groupby('model')[['pooled_auc', 'mean_fold_auc']].agg(['mean', 'std'])
        print('\nWith whole + heatmap channel, mean +/- SD:\n', summ.round(3).to_string())
        print(ens_t.round(3).to_string(index=False))
    else:
        print('\nwhole + heatmap channel runs not finished yet')

    # 4c. lesion-type subgroups for the 3-seed ensembles
    ab = pd.read_csv(ROOT / 'results' / 'clinical_baseline' / 'oof_predictions.csv').set_index('patient_id').loc[ref.index, 'abnormality'].values
    sub = []
    for a in np.unique(ab):
        m = ab == a
        sub.append({'lesion': a, 'n': m.sum(), **{k: roc_auc_score(y[m], ens[k][m]) for k in ens}})
    sub = pd.DataFrame(sub)
    print('\nAUC within lesion type (3-seed ensembles):\n', sub.round(3).to_string(index=False))
    sub.to_csv(OUT / 'lesion_type_ensembles.csv', index=False)

    # 5. clinical + 3-seed ensembles (same logistic regression as final_analysis.py)
    clin = pd.read_csv(ROOT / 'results' / 'clinical_baseline' / 'oof_predictions.csv')
    clin = clin.rename(columns={'prob_age_and_lesion_type': 'clinical'}).set_index('patient_id').loc[ref.index]
    clin = clin.reset_index()
    assert (clin.fold.values == ref.fold.values).all()
    ff = pd.read_csv(ROOT / 'results' / 'fusion_frozen_v1' / 'test_predictions_patient.csv').set_index('patient_id').loc[ref.index]
    clin['fusion_frozen_v1_rank'] = ff.groupby('fold')['prob'].rank(pct=True).values
    cl_rows, cl = [], {}
    ens_keys = ['whole', 'avg(whole+roi_box)', 'avg(whole+center)'] + (['whole_hm'] if 'whole_hm' in ens else [])
    for k in ens_keys:
        clin[f'{k}_rank'] = ens[k]
    for k in ['fusion_frozen_v1'] + ens_keys:
        cl[k], _ = clinical_plus_image(clin, k)
        auc, lo, hi = auc_ci(y, cl[k])
        name = k if k == 'fusion_frozen_v1' else f'ensemble3 {k}'
        cl_rows.append({'model': f'clinical + {name}', 'auc': auc, 'lo': lo, 'hi': hi})
    cl_t = pd.DataFrame(cl_rows)
    print('\nClinical + image:\n', cl_t.round(3).to_string(index=False))
    diffs.append(('clinical+', 'ens3 whole', 'clinical only', *paired_diff(y, cl['whole'], clin.clinical.values)))
    diffs.append(('ensemble3', 'whole (image only)', 'clinical only', *paired_diff(y, ens['whole'], clin.clinical.values)))
    diffs.append(('clinical+', 'ens3 avg(whole+roi_box)', 'ens3 whole', *paired_diff(y, cl['avg(whole+roi_box)'], cl['whole'])))
    diffs.append(('clinical+', 'ens3 whole', 'fusion_frozen_v1', *paired_diff(y, cl['whole'], cl['fusion_frozen_v1'])))
    if 'whole_hm' in ens:
        diffs.append(('ensemble3', 'whole_hm (image only)', 'clinical only', *paired_diff(y, ens['whole_hm'], clin.clinical.values)))
        diffs.append(('ensemble3', 'whole_hm', 'roi_box', *paired_diff(y, ens['whole_hm'], ens['roi_box'])))
        diffs.append(('ensemble3', 'whole_hm', 'center', *paired_diff(y, ens['whole_hm'], ens['center'])))
        diffs.append(('clinical+', 'ens3 whole_hm', 'ens3 whole_hm', *paired_diff(y, cl['whole_hm'], ens['whole_hm'])))

    diffs = pd.DataFrame(diffs, columns=['setting', 'a', 'b', 'auc_diff', 'lo', 'hi', 'p_boot'])
    print('\nPaired bootstrap AUC differences (a - b):\n', diffs.round(3).to_string(index=False))

    per_seed.to_csv(OUT / 'per_seed.csv', index=False)
    summ.to_csv(OUT / 'seed_summary.csv')
    pd.concat([ens_t, cl_t]).to_csv(OUT / 'ensembles.csv', index=False)
    diffs.to_csv(OUT / 'paired_diffs.csv', index=False)
    if res448:
        pd.DataFrame([res448]).to_csv(OUT / 'roi_448.csv', index=False)
    print(f'\nsaved {OUT}')


if __name__ == '__main__':
    main()
