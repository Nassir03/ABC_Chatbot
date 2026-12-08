"""HTTP integration tests with a mocked Groq transport; no paid requests."""
import http.cookiejar
import json
import io
import os
import sqlite3
import tempfile
import threading
import unittest
import urllib.request
import urllib.error
from pathlib import Path
from contextlib import closing
from unittest.mock import patch
from http.server import ThreadingHTTPServer
import joblib
import pandas as pd
import app
from credit_core import ROOT
from question_generator import QuestionGenerator
from test_support import fake_groq

class HTTPTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        for patcher in [patch.dict(os.environ, {'GROQ_API_KEY': 'test-key-not-real'}),
                        patch.object(app, 'DB', Path(self.temp.name) / 'audit.sqlite3'),
                        patch.object(app, 'SESSIONS', {}),
                        patch.object(app, 'BUNDLE', joblib.load(ROOT / 'artifacts' / 'compact_model.joblib'), create=True),
                        patch('question_generator.urllib.request.urlopen', side_effect=fake_groq)]:
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(app, 'GENERATOR', QuestionGenerator(), create=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), app.Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.stop)
        self.url = f'http://127.0.0.1:{self.server.server_port}'
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))

    def stop(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def post(self, path, data):
        req = urllib.request.Request(self.url + path, data=json.dumps(data).encode(),
                                     headers={'Content-Type': 'application/json'})
        with self.opener.open(req, timeout=5) as response:
            return json.load(response)

    def test_session_validation_and_decision(self):
        with self.opener.open(self.url + '/') as r:
            self.assertIn(b'ABC CREDIT', r.read())
        started = self.post('/api/start', {})
        token, q = started['csrf'], started['question']
        with self.assertRaises(urllib.error.HTTPError) as bad:
            self.post('/api/answer', dict(csrf=token, field=q['field'], answer='PII_SECRET_TEXT'))
        self.assertEqual(bad.exception.code, 422)
        clarification = json.load(bad.exception)
        bad.exception.close()
        self.assertEqual(clarification['question']['field'], q['field'])
        q = clarification['question']
        values = dict(Age=30, Loan_Amount=100000, LTV=90, Net_salary=25000,
                      Product_Code='MC', Employment_Type='SAL', PAST_LOANS_ACTIVE='NO_PAST_LOANS')
        for _ in range(8):
            d = self.post('/api/answer', dict(csrf=token, field=q['field'], answer=values[q['field']]))
            if d['result']:
                self.assertIn(d['result']['decision'], ['APPROVED', 'DECLINED'])
                self.assertLess(d['result']['inference_ms'], 2000)
                break
            q = d['question']
        else:
            self.fail('Conversation did not finish')
        repeat = self.post('/api/answer', dict(csrf=token, field=q['field'], answer=values[q['field']]))
        self.assertEqual(repeat['result'], d['result'])
        result = d['result']
        direct = app.BUNDLE['model'].predict_proba(pd.DataFrame([result['prepared_features']]))[0, 1]
        self.assertAlmostEqual(result['decline_probability'], float(direct), places=12)
        self.assertEqual(result['artifact'], 'artifacts/compact_model.joblib')
        self.assertTrue(result['artifact_sha256'])
        with closing(sqlite3.connect(app.DB)) as con:
            audit = str(con.execute('SELECT payload FROM events').fetchall())
        self.assertNotIn('PII_SECRET_TEXT', audit)
        self.assertNotIn('test-key-not-real', audit)
        self.assertNotIn(q['text'], audit)
        self.assertIn('decline_probability', audit)

    def test_server_reports_actual_build_and_predictor(self):
        with self.opener.open(self.url + '/api/status') as response:
            info = json.load(response)
            self.assertEqual(response.headers['X-ABC-Protocol'], '3')
            self.assertEqual(response.headers['X-ABC-Build'], info['build'])
        self.assertFalse(info['source_changed'])
        self.assertEqual(info['predictor']['version'], app.BUNDLE['version'])
        self.assertEqual(info['question_mode'], 'groq')
        with self.opener.open(self.url + '/') as response:
            html = response.read().decode()
        self.assertNotIn('__ABC_BUILD__', html)
        self.assertIn(info['build'], html)

    def test_changed_files_require_server_restart(self):
        with patch('app.source_digest', return_value='changed-on-disk'):
            with self.assertRaises(urllib.error.HTTPError) as stopped:
                self.post('/api/start', {})
            self.assertEqual(stopped.exception.code, 503)
            self.assertIn('restart', json.load(stopped.exception)['error'])
            stopped.exception.close()

    def test_duplicate_server_cannot_bind_same_port(self):
        with self.assertRaises(OSError):
            app.ExclusiveHTTPServer(self.server.server_address, app.Handler)

    def test_launcher_reuses_current_healthy_instance(self):
        with patch('app.urllib.request.urlopen', return_value=io.BytesIO(json.dumps(app.server_info()).encode())), \
             patch('sys.stdout', new_callable=io.StringIO) as out:
            self.assertIsNone(app.open_server(self.server.server_port))
            self.assertIn('already running', out.getvalue())

    def test_launcher_selects_free_port_when_another_service_is_running(self):
        with patch('app.urllib.request.urlopen', side_effect=urllib.error.URLError('Other service')), \
             patch('sys.stdout', new_callable=io.StringIO):
            with app.open_server(self.server.server_port) as server:
                self.assertNotEqual(server.server_port, self.server.server_port)

    def test_two_tabs_resume_and_stale_submission(self):
        a = self.post('/api/start', {})
        b = self.post('/api/start', {})  # replaces shared browser cookie
        auth = {k: a[k] for k in ('csrf', 'session')}
        q = a['question']
        self.assertNotEqual(a['session'], b['session'])
        self.assertEqual(self.post('/api/resume', auth)['question'], q)
        values = dict(Age=30, Loan_Amount=80000, LTV=80, Net_salary=25000, Product_Code='SC')
        payload = dict(auth, field=q['field'], answer=values[q['field']])
        d = self.post('/api/answer', payload)
        self.assertEqual(d['answered'], 1)
        self.assertEqual(self.post('/api/resume', auth), d)
        with self.assertRaises(urllib.error.HTTPError) as stale:
            self.post('/api/answer', payload)
        self.assertEqual(stale.exception.code, 409)
        self.assertEqual(json.load(stale.exception)['question'], d['question'])
        stale.exception.close()
        self.assertEqual(self.post('/api/resume', {k:b[k] for k in ('csrf','session')})['answered'], 0)

    def test_generation_failure_preserves_previous_answer_state(self):
        start = self.post('/api/start', {})
        q = start['question']
        with patch('question_generator.urllib.request.urlopen', side_effect=TimeoutError):
            with self.assertRaises(urllib.error.HTTPError) as failed:
                self.post('/api/answer', dict(csrf=start['csrf'], field=q['field'], answer=30))
            self.assertEqual(failed.exception.code, 503)
            failed.exception.close()
        session = next(iter(app.SESSIONS.values()))
        self.assertEqual(session['answers'], {})
        self.assertEqual(session['question'], q)

if __name__ == '__main__':
    unittest.main()
