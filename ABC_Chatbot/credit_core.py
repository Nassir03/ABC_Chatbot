"""Shared validation, generated conversation and local credit prediction."""
from pathlib import Path
import math
import time
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
BASE = ['Age', 'Net_salary', 'Loan_Amount', 'LTV', 'Product_Code']
FULL = BASE + ['Employment_Type', 'PAST_LOANS_ACTIVE']
CATS = ['Product_Code', 'Employment_Type', 'PAST_LOANS_ACTIVE']
OPTIONS = {
    'Product_Code': {'MC': 'Motorcycle', 'SC': 'Scooter', 'MO': 'Moped', 'EB': 'Electric'},
    'Employment_Type': {'SAL': 'Salaried', 'SEP': 'Self-employed', 'AGR': 'Agriculture',
                        'NREGI': 'Irregular income', 'STU': 'Student', 'NPP': 'Probationary employment',
                        'PEN': 'Pensioner', 'NONEARNMEM': 'Non-earning member'},
    'PAST_LOANS_ACTIVE': {'PAST_LOANS_ACTIVE': 'Yes', 'NO_PAST_LOANS': 'No'},
}

def prepare(frame, fields):
    x = frame.reindex(columns=fields).copy()
    for c in fields:
        if c in CATS:
            x[c] = x[c].astype('string').str.strip().str.upper().fillna('__MISSING__').astype(str)
        else:
            x[c] = pd.to_numeric(x[c], errors='coerce').replace([np.inf, -np.inf], np.nan)
    x.loc[~x.Age.between(18, 60), 'Age'] = np.nan
    x.loc[x.Net_salary < 0, 'Net_salary'] = np.nan
    x.loc[x.Loan_Amount <= 0, 'Loan_Amount'] = np.nan
    x.loc[~x.LTV.between(0.01, 100), 'LTV'] = np.nan
    # Derived values add no customer questions. Missing values stay missing.
    x['Loan_to_income'] = x.Loan_Amount / x.Net_salary.where(x.Net_salary > 0)
    x['Vehicle_value'] = x.Loan_Amount / (x.LTV / 100)
    return x.replace([np.inf, -np.inf], np.nan)

def validate(field, raw):
    raw = str(raw).strip()
    if field in OPTIONS:
        for code, label in OPTIONS[field].items():
            if raw.casefold() in (code.casefold(), label.casefold()):
                return code
        raise ValueError('Please select one of the listed options.')
    try:
        value = float(raw.replace(',', '').replace('₹', '').replace('%', '').strip())
    except ValueError:
        raise ValueError('Please enter a number, for example 25000.') from None
    if not math.isfinite(value):
        raise ValueError('Please enter a finite number.')
    bounds = {'Age': (18, 60), 'Net_salary': (0, 10000000),
              'Loan_Amount': (1, 10000000), 'LTV': (0.01, 100)}
    lo, hi = bounds[field]
    if not lo <= value <= hi or (field == 'Age' and not value.is_integer()):
        raise ValueError(f'Enter {"a whole number" if field == "Age" else "a number"} from {lo:g} to {hi:g}.')
    return int(value) if field == 'Age' else value

def next_question(answers, fields, generator=None, previous=None, validation_error=None):
    """Generate the next question from current answers; no question bank or fixed flow."""
    if all(field in answers for field in fields):
        return None
    if generator is None:
        from question_generator import QuestionGenerator
        generator = QuestionGenerator()
    return generator.generate(answers, fields, OPTIONS, previous, validation_error)

def predict(bundle, answers):
    if any(f not in answers for f in bundle['fields']):
        raise ValueError('Complete all required answers before prediction.')
    start = time.perf_counter()
    validated = {field: validate(field, answers[field]) for field in bundle['fields']}
    x = prepare(pd.DataFrame([validated]), bundle['fields'])
    if list(bundle['model'].feature_names_) != list(x.columns):
        raise ValueError('Predictor feature schema does not match its preprocessing code.')
    classes = list(bundle['model'].classes_)
    if set(classes) != {0, 1}:
        raise ValueError('Expected target coding APPROVED=0, DECLINED=1.')
    p = float(bundle['model'].predict_proba(x)[0, classes.index(1)])
    if not math.isfinite(p) or not 0 <= p <= 1 or not 0 <= bundle['threshold'] <= 1:
        raise ValueError('Invalid model score or threshold.')
    values = x.astype(object).where(pd.notna(x), None).iloc[0].to_dict()
    return {'decision': 'DECLINED' if p >= bundle['threshold'] else 'APPROVED',
            'decline_probability': p, 'threshold': bundle['threshold'],
            'model_version': bundle['version'], 'model_class': type(bundle['model']).__name__,
            'target_coding': {'APPROVED': 0, 'DECLINED': 1},
            'inputs': validated, 'prepared_features': values,
            'inference_ms': round((time.perf_counter() - start) * 1000, 3)}
