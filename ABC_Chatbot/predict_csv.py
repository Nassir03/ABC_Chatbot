"""Predict an external holdout without retraining or changing the threshold."""
import argparse
import joblib
import numpy as np
import pandas as pd
from credit_core import ROOT, prepare

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('input')
    p.add_argument('--output', default='predictions.csv')
    args = p.parse_args()
    bundle = joblib.load(ROOT / 'artifacts' / 'compact_model.joblib')
    d = pd.read_csv(args.input, low_memory=False)
    missing = set(bundle['fields']) - set(d.columns)
    if missing:
        raise SystemExit('Missing columns: ' + ', '.join(sorted(missing)))
    probability = bundle['model'].predict_proba(prepare(d, bundle['fields']))[:, 1]
    pd.DataFrame({'ID': d.ID if 'ID' in d else d.index,
                  'Decision': np.where(probability >= bundle['threshold'], 'DECLINED', 'APPROVED'),
                  'decline_probability': probability}).to_csv(args.output, index=False)
    print('Saved', args.output)
