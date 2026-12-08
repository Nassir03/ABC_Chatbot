"""Five-turn live Groq + local HTTP/model check using fictional applicants only."""
import http.cookiejar
import json
import sqlite3
import tempfile
import threading
import urllib.error
import urllib.request
from pathlib import Path
import joblib
import pandas as pd
import app
from config import load_local_env
from credit_core import ROOT
from question_generator import QuestionGenerator

def main():
    load_local_env()
    app.BUNDLE = joblib.load(ROOT / 'artifacts' / 'compact_model.joblib')
    app.GENERATOR = QuestionGenerator()
    fictional = dict(Age=45, Net_salary=25000, Loan_Amount=100000, LTV=80, Product_Code='MC')
    with tempfile.TemporaryDirectory() as folder:
        app.DB = Path(folder) / 'audit.sqlite3'
        with app.ExclusiveHTTPServer(('127.0.0.1', 0), app.Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
            def post(path, value):
                request = urllib.request.Request(f'http://127.0.0.1:{server.server_port}' + path,
                    data=json.dumps(value).encode(), headers={'Content-Type': 'application/json'})
                try:
                    with opener.open(request, timeout=20) as response:
                        return json.load(response)
                except urllib.error.HTTPError as exc:
                    error = json.load(exc).get('error', 'Request failed')
                    exc.close()
                    raise SystemExit(error) from None
            try:
                d = post('/api/start', {})
                auth = {k: d[k] for k in ('csrf', 'session')}
                for _ in range(len(app.BUNDLE['fields'])):
                    q = d['question']
                    print(json.dumps({'question': q['text'], 'field': q['field'], 'generation_ms': q['generation_ms']}, ensure_ascii=True), flush=True)
                    d = post('/api/answer', dict(auth, field=q['field'], answer=fictional[q['field']]))
                r = d['result']
                direct = float(app.BUNDLE['model'].predict_proba(pd.DataFrame([r['prepared_features']]))[0, 1])
                assert abs(direct - r['decline_probability']) < 1e-12
                assert r['decision'] == ('DECLINED' if direct >= r['threshold'] else 'APPROVED')
                print(json.dumps({'live_check': 'passed', 'decision': r['decision'],
                    'decline_probability': r['decline_probability'], 'threshold': r['threshold'],
                    'inference_ms': r['inference_ms'], 'model_version': r['model_version']}), flush=True)
            finally:
                server.shutdown()
                thread.join(timeout=5)

if __name__ == '__main__':
    main()
