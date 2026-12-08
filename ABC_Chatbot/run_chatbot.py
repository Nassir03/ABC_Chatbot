"""Start with a hidden API-key prompt; the key is kept only in this process."""
import getpass
import os
from config import load_local_env

if __name__ == '__main__':
    load_local_env()
    if not os.environ.get('GROQ_API_KEY', '').strip():
        try:
            key = getpass.getpass('Groq API key (hidden; not saved): ').strip()
        except (EOFError, KeyboardInterrupt):
            raise SystemExit('\nNo key entered. App was not started.') from None
        if not key:
            raise SystemExit('A Groq API key is required for generated questions.')
        os.environ['GROQ_API_KEY'] = key
    from app import main
    main()
