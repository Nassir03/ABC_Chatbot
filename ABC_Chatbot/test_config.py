"""Configuration tests use fictional keys and never contact Groq."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from config import load_local_env

class ConfigTests(unittest.TestCase):
    def test_project_env_loads_and_replaces_stale_terminal_value(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / '.env'
            path.write_text('GROQ_API_KEY=fictional-test-key\nGROQ_MODEL=test-model\n')
            with patch('config.ENV_PATH', path), patch.dict(os.environ, {'GROQ_API_KEY': 'stale-value'}):
                self.assertTrue(load_local_env())
                self.assertEqual(os.environ['GROQ_API_KEY'], 'fictional-test-key')
                self.assertEqual(os.environ['GROQ_MODEL'], 'test-model')

    def test_missing_file_keeps_environment_value(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch('config.ENV_PATH', Path(folder) / 'missing.env'), patch.dict(os.environ, {'GROQ_API_KEY': 'fictional-key'}):
                self.assertFalse(load_local_env())
                self.assertEqual(os.environ['GROQ_API_KEY'], 'fictional-key')
