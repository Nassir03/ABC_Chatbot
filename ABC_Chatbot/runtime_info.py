"""Version the live server and its model, so an old process cannot masquerade as new."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROTOCOL = 3
MODEL_PATH = ROOT / 'artifacts' / 'compact_model.joblib'
SOURCES = ['runtime_info.py', 'config.py', 'app.py', 'credit_core.py', 'question_generator.py', 'index.html', 'run_chatbot.py']

def source_digest():
    digest = hashlib.sha256()
    for name in SOURCES:
        digest.update(name.encode())
        digest.update((ROOT / name).read_bytes())
    return digest.hexdigest()[:16]

BUILD = source_digest()
MODEL_SHA256 = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest() if MODEL_PATH.exists() else None
