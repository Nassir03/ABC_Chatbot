"""Reproducible compact model comparison. Positive class is DECLINED."""
import argparse
import hashlib
import json
import time
import importlib.metadata
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix)
from credit_core import ROOT, BASE, FULL, CATS, prepare

def metrics(y, p, t):
    pred = p >= t
    return dict(accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
                declined_precision=precision_score(y, pred, zero_division=0),
                declined_recall=recall_score(y, pred, zero_division=0),
                declined_f1=f1_score(y, pred, zero_division=0),
                auroc=roc_auc_score(y, p), average_precision=average_precision_score(y, p),
                confusion_matrix=confusion_matrix(y, pred, labels=[0, 1]).tolist())

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default=str(ROOT / 'training_data.csv'))
    args = parser.parse_args()
    out = ROOT / 'artifacts'
    out.mkdir(exist_ok=True)
    raw = pd.read_csv(args.data, low_memory=False)
    print('Loaded data', raw.shape, flush=True)
    label = raw.Decision.astype('string').str.strip().str.upper()
    d = raw.loc[label.isin(['APPROVED', 'DECLINED'])].copy()
    d['Decision'] = label.loc[d.index]
    # Group on the smallest feature set: identical compact applicants cannot cross splits.
    group_frame = prepare(d, BASE)
    groups = pd.util.hash_pandas_object(group_frame, index=False).to_numpy()
    print('Cleaned and grouped predictors', flush=True)
    y = d.Decision.eq('DECLINED').astype(int).to_numpy()
    # Stratify unique predictor groups by whether they contain a declined record.
    # Conflicting labels remain intact within one partition.
    group_labels = pd.DataFrame({'group': groups, 'y': y}).groupby('group').y.max()
    dev_groups, test_groups = train_test_split(group_labels.index.to_numpy(), test_size=.2,
        stratify=group_labels.to_numpy(), random_state=42)
    train_groups, val_groups = train_test_split(dev_groups, test_size=.25,
        stratify=group_labels.loc[dev_groups].to_numpy(), random_state=43)
    train = np.flatnonzero(np.isin(groups, train_groups))
    val = np.flatnonzero(np.isin(groups, val_groups))
    test = np.flatnonzero(np.isin(groups, test_groups))
    dev = np.concatenate([train, val])
    print('Split sizes:', len(train), len(val), len(test), flush=True)
    assert not set(groups[train]) & set(groups[val])
    assert not set(groups[dev]) & set(groups[test])
    candidates = []
    for fields in (BASE, FULL):
        x = prepare(d, fields)
        for depth in (4, 6):
            print('Fitting fields/depth:', len(fields), depth, flush=True)
            model = CatBoostClassifier(iterations=80, depth=depth, learning_rate=0.1,
                l2_leaf_reg=15, loss_function='Logloss', random_seed=42,
                cat_features=[f for f in fields if f in CATS],
                thread_count=1, verbose=20, allow_writing_files=False)
            model.fit(x.iloc[train], y[train])
            print('Fit complete; selecting threshold', flush=True)
            p = model.predict_proba(x.iloc[val])[:, 1]
            # Maximize balanced accuracy on validation: equal weight to each class's recall.
            cuts = np.unique(np.quantile(p, np.linspace(0, 1, 401)))
            t = max(cuts, key=lambda t: balanced_accuracy_score(y[val], p >= t))
            row = dict(fields=fields, depth=depth, threshold=float(t), **metrics(y[val], p, t))
            candidates.append((row, model))
            print(json.dumps(row), flush=True)
    best_score = max(r['balanced_accuracy'] for r, _ in candidates)
    eligible = [(r, m) for r, m in candidates if r['balanced_accuracy'] >= best_score - .01]
    row, model = min(eligible, key=lambda rm: (len(rm[0]['fields']), -rm[0]['balanced_accuracy']))
    x = prepare(d, row['fields'])
    p = model.predict_proba(x.iloc[test])[:, 1]
    test_scores = metrics(y[test], p, row['threshold'])
    digest = hashlib.sha256(open(args.data, 'rb').read()).hexdigest()
    identity = json.dumps({'data': digest, 'selection': row, 'params': model.get_params()}, sort_keys=True)
    version = hashlib.sha256(identity.encode()).hexdigest()[:16]
    bundle = dict(model=model, fields=row['fields'], threshold=row['threshold'], version=version)
    joblib.dump(bundle, out / 'compact_model.joblib')
    sample = x.iloc[test[:1]]
    model.predict_proba(sample)
    times = []
    for _ in range(100):
        start = time.perf_counter()
        model.predict_proba(prepare(d.iloc[test[:1]], row['fields']))
        times.append(1000 * (time.perf_counter() - start))
    pd.DataFrame({'ID': d.iloc[test].ID, 'Actual': d.iloc[test].Decision,
                  'Decision': np.where(p >= row['threshold'], 'DECLINED', 'APPROVED'),
                  'decline_probability': p}).to_csv(out / 'internal_test_predictions.csv', index=False)
    pd.DataFrame({'source_row': np.concatenate([train, val, test]),
                  'split': ['train'] * len(train) + ['validation'] * len(val) + ['test'] * len(test)}).to_csv(out / 'split_manifest.csv', index=False)
    quality = dict(raw_rows=len(raw), labelled_rows=len(d), missing=raw.isna().sum().to_dict(),
                   class_counts=d.Decision.value_counts().to_dict(),
                   repeated_base_predictors=int(pd.Series(groups).duplicated().sum()),
                   invalid_numeric_counts={c: int((pd.to_numeric(d[c], errors='coerce').isna()).sum())
                                           for c in ['Age', 'Net_salary', 'Loan_Amount', 'LTV']},
                   zero_ltv=int((pd.to_numeric(d.LTV, errors='coerce') == 0).sum()))
    age = pd.to_numeric(d.Age, errors='coerce')
    quality['invalid_age'] = int((age.notna() & ~age.between(18, 60)).sum())
    quality['conflicting_compact_groups'] = int((pd.DataFrame({'group': groups, 'label': y}).groupby('group').label.nunique() > 1).sum())
    report = dict(data_sha256=digest, quality=quality, selected=row,
                  candidates=[r for r, _ in candidates], internal_test=test_scores,
                  split_sizes=dict(train=len(train), validation=len(val), test=len(test)),
                  majority_accuracy=float((y[test] == 0).mean()),
                  latency_ms=dict(median=float(np.median(times)), p95=float(np.percentile(times, 95))),
                  versions={p: importlib.metadata.version(p) for p in ['numpy', 'pandas', 'catboost', 'scikit-learn', 'joblib']})
    (out / 'evaluation.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    d.describe(include='all').to_csv(out / 'data_summary.csv')
    for c in d.columns.drop(['ID', 'Decision']):
        pd.crosstab(d[c], d.Decision, normalize='index').to_csv(out / f'target_by_{c}.csv')
    print('Selected fields:', row['fields'])
    print('Internal test:', json.dumps(test_scores))
    print('Saved artifacts/compact_model.joblib and evaluation.json')
    from write_report import main as write_report
    write_report()

if __name__ == '__main__':
    main()
