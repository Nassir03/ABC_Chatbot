"""Load local configuration without logging or exposing credentials."""
from pathlib import Path
from dotenv import load_dotenv

ENV_PATH = Path(__file__).resolve().parent / '.env'

def load_local_env():
    # The explicitly configured project file wins over an old terminal's key.
    return load_dotenv(dotenv_path=ENV_PATH, override=True)
