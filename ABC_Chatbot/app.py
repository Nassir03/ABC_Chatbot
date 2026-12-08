"""Local browser chatbot. Run: python app.py. Uses only stdlib for HTTP/UI."""
import argparse
import json
import secrets
import sqlite3
import threading
import time
import uuid
import os
import socket
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse
import urllib.request
import joblib
from credit_core import ROOT, next_question, validate, predict, prepare
from question_generator import QuestionGenerator, GenerationError
from runtime_info import BUILD, PROTOCOL, MODEL_PATH, MODEL_SHA256, source_digest
from config import load_local_env, ENV_PATH
import pandas as pd

LOCK = threading.Lock()
SESSIONS = {}
TTL = 7200
DB = ROOT / 'artifacts' / 'audit.sqlite3'
CONFIG_STAMP = ENV_PATH.stat().st_mtime_ns if ENV_PATH.exists() else None

def config_changed():
    return (ENV_PATH.stat().st_mtime_ns if ENV_PATH.exists() else None) != CONFIG_STAMP

def question_metadata(question):
    """Audit field/timing only: generated question text is not persisted."""
    if question is None:
        return None
    return {k: question[k] for k in ('field', 'generator_model', 'generation_ms', 'source', 'response_id', 'based_on', 'context_sha256')}

def server_info():
    return {'protocol': PROTOCOL, 'build': BUILD, 'pid': os.getpid(),
            'source_changed': source_digest() != BUILD,
            'config_changed': config_changed(),
            'question_mode': 'groq', 'api_key_configured': bool(GENERATOR.key),
            'generator_model': GENERATOR.model,
            'predictor': {'artifact': 'artifacts/compact_model.joblib', 'sha256': MODEL_SHA256,
                          'version': BUNDLE['version'], 'fields': BUNDLE['fields'],
                          'threshold': BUNDLE['threshold'], 'class': type(BUNDLE['model']).__name__}}

class ExclusiveHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = False
    def server_bind(self):
        if hasattr(socket, 'SO_EXCLUSIVEADDRUSE'):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

def open_server(preferred_port):
    """Reuse the same healthy app, otherwise select the next available local port."""
    for port in range(preferred_port, min(preferred_port + 20, 65536)):
        try:
            return ExclusiveHTTPServer(('127.0.0.1', port), Handler)
        except OSError:
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{port}/api/status', timeout=1) as response:
                    existing = json.load(response)
                if (existing.get('protocol') == PROTOCOL and existing.get('build') == BUILD
                        and existing.get('question_mode') == 'groq' and not existing.get('source_changed')
                        and not existing.get('config_changed')
                        and existing.get('predictor', {}).get('sha256') == MODEL_SHA256):
                    print(f'ABC Credit is already running: http://127.0.0.1:{port}', flush=True)
                    print('Open that address in your browser. No second server is needed.', flush=True)
                    return None
            except (OSError, ValueError, TypeError, AttributeError):
                pass
            print(f'Port {port} is occupied; checking the next port.', flush=True)
    raise SystemExit('No available port found. Stop an unused server or choose another --port.')

def audit(session, kind, data):
    # Raw free text is never persisted. Every input attempt is represented by a
    # masked answer; validated model values are stored separately for audit.
    with closing(sqlite3.connect(DB)) as con:
        with con:
            con.execute('CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, ts REAL, session TEXT, kind TEXT, payload TEXT)')
            con.execute('INSERT INTO events(ts,session,kind,payload) VALUES(?,?,?,?)',
                        (time.time(), session, kind, json.dumps(data)))

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # Do not write client addresses, cookies or answers to access logs.

    def send(self, status, data, cookie=None):
        body = json.dumps(data).encode() if isinstance(data, dict) else data
        self.send_response(status)
        self.send_header('Content-Type', 'application/json' if isinstance(data, dict) else 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-ABC-Build', BUILD)
        self.send_header('X-ABC-Protocol', str(PROTOCOL))
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'")
        if cookie:
            self.send_header('Set-Cookie', cookie)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == '/':
            self.send(200, (ROOT / 'index.html').read_bytes().replace(b'__ABC_BUILD__', BUILD.encode()))
        elif self.path == '/api/status':
            self.send(200, server_info())
        else:
            self.send(404, {'error': 'Not found'})

    def do_POST(self):
        # Local-only server with same-origin JSON requests and server-owned state.
        origin = self.headers.get('Origin')
        if origin and urlparse(origin).netloc != self.headers.get('Host'):
            self.send(403, {'error': 'Invalid origin'}); return
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if size <= 0 or size > 2048:
                self.send(413, {'error': 'Invalid request size'}); return
            if 'application/json' not in self.headers.get('Content-Type', ''):
                self.send(415, {'error': 'JSON required'}); return
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError('Invalid request.')
            if source_digest() != BUILD:
                self.send(503, {'error': 'The files changed after this server started. Stop this server and restart run_chatbot.py.'}); return
            if config_changed():
                self.send(503, {'error': 'The .env configuration changed. Restart run_chatbot.py to load the updated key.'}); return
            self.handle_input(data)
        except GenerationError as exc:
            self.send(503, {'error': str(exc), 'retryable': exc.retryable,
                            'attempts': exc.attempts, 'retry_after_seconds': exc.retry_after})
        except (ValueError, TypeError, KeyError):
            self.send(400, {'error': 'Invalid request. Refresh and try again.'})
        except Exception:
            self.send(500, {'error': 'The application could not be saved or scored. Please try again.'})

    def handle_input(self, data):
        now = time.time()
        with LOCK:
            for sid in list(SESSIONS):
                if now - SESSIONS[sid]['updated'] > TTL and not SESSIONS[sid]['lock'].locked():
                    del SESSIONS[sid]
        if self.path == '/api/start':
            if len(SESSIONS) >= 500:
                self.send(503, {'error': 'Please try again later.'}); return
            sid = secrets.token_urlsafe(32)
            s = dict(answers={}, updated=now, csrf=secrets.token_urlsafe(24), reference=uuid.uuid4().hex[:12], lock=threading.Lock())
            s['question'] = next_question({}, BUNDLE['fields'], GENERATOR)
            audit(s['reference'], 'start', {'model': BUNDLE['version'], 'question': question_metadata(s['question'])})
            with LOCK:
                SESSIONS[sid] = s
            self.send(200, {'question': s['question'], 'csrf': s['csrf'], 'total': len(BUNDLE['fields']), 'answered': 0, 'session': sid},
                      f'abc_session={sid}; HttpOnly; SameSite=Strict; Path=/; Max-Age={TTL}')
            return
        if self.path not in ('/api/answer', '/api/resume'):
            self.send(404, {'error': 'Not found'}); return
        cookies = dict(part.strip().split('=', 1) for part in self.headers.get('Cookie', '').split(';') if '=' in part)
        # Explicit per-tab token avoids cookies being overwritten by another tab.
        sid = data.get('session') or cookies.get('abc_session')
        with LOCK:
            s = SESSIONS.get(sid)
        if not s:
            self.send(401, {'error': 'Session expired. Start a new application.'}); return
        if not secrets.compare_digest(str(data.get('csrf', '')), s['csrf']):
            self.send(403, {'error': 'Invalid session token'}); return
        with s['lock']:
            s['updated'] = time.time()
            if self.path == '/api/resume':
                self.send(200, self.snapshot(s)); return
            self.answer(data, s)

    def snapshot(self, s):
        return {'question': s.get('question'), 'result': s.get('result'),
                'answered': len(s['answers']), 'total': len(BUNDLE['fields'])}

    def answer(self, data, s):
        s['updated'] = time.time()
        if 'result' in s:
            self.send(200, self.snapshot(s)); return
        q = s['question']
        if data.get('field') != q['field']:
            self.send(409, dict(self.snapshot(s), error='Your previous answer was already processed. Continue with the current question.')); return
        try:
            value = validate(q['field'], data.get('answer', ''))
        except ValueError as exc:
            audit(s['reference'], 'invalid_answer', {'question': question_metadata(q), 'answer': '[MASKED]', 'valid': False})
            clarification = next_question(s['answers'], BUNDLE['fields'], GENERATOR,
                                          previous=q, validation_error=str(exc))
            audit(s['reference'], 'clarification', {'question': question_metadata(clarification)})
            s['question'] = clarification
            self.send(422, {'error': str(exc), 'question': clarification,
                            'answered': len(s['answers']), 'total': len(BUNDLE['fields'])}); return
        answers = dict(s['answers'], **{q['field']: value})
        following = next_question(answers, BUNDLE['fields'], GENERATOR, previous=q)
        payload = {'question': question_metadata(q), 'answer': '[MASKED]', 'feature': q['field'], 'value': value,
                   'next_question': question_metadata(following)}
        result = None
        if following is None:
            result = predict(BUNDLE, answers)
            result['artifact'] = 'artifacts/compact_model.joblib'
            result['artifact_sha256'] = MODEL_SHA256
            result['reference'] = s['reference']
            result['next_steps'] = ('Continue with ABC Credit for identity, document and affordability checks. This prototype approval is provisional.'
                                    if result['decision'] == 'APPROVED' else
                                    'You may request a review from ABC Credit and check your application details. This model score is not a causal explanation.')
            payload['features'] = prepare(pd.DataFrame([answers]), BUNDLE['fields']).replace({float('nan'): None}).to_dict('records')[0]
            payload['result'] = result
        audit(s['reference'], 'answer', payload)  # Fail closed if audit cannot be written.
        s['answers'] = answers
        s['question'] = following
        if result:
            s['result'] = result
        self.send(200, self.snapshot(s))

def main():
    global BUNDLE, GENERATOR
    load_local_env()
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8002)
    parser.add_argument('--check-generator', action='store_true', help='Test two live Groq turns with fictional answers')
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error('--port must be between 0 and 65535')
    path = MODEL_PATH
    if not path.exists():
        raise SystemExit('Train the compact model first: python train.py')
    # Only load a trusted, locally trained artifact; pickle/joblib can execute code.
    BUNDLE = joblib.load(path)
    GENERATOR = QuestionGenerator()
    if args.check_generator:
        try:
            first = next_question({}, BUNDLE['fields'], GENERATOR)
            fictional = dict(Age=45, Loan_Amount=100000, Net_salary=25000, LTV=80,
                              Product_Code='MC', Employment_Type='SAL', PAST_LOANS_ACTIVE='NO_PAST_LOANS')
            answers = {first['field']: fictional[first['field']]}
            second = next_question(answers, BUNDLE['fields'], GENERATOR, previous=first)
            print(json.dumps({'first_question': first, 'fictional_answer': answers,
                              'generated_followup': second}, indent=2))
        except GenerationError as exc:
            raise SystemExit(str(exc)) from None
        return
    server = open_server(args.port)
    if server is None:
        return
    with server:
        print(f'ABC Credit: http://127.0.0.1:{server.server_port} (Ctrl+C to stop)', flush=True)
        print(f'Build {BUILD} / protocol {PROTOCOL}. Questions: live Groq; predictor: {MODEL_PATH.name} / {BUNDLE["version"]}.', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print('\nServer stopped.')

if __name__ == '__main__':
    main()
