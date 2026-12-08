"""Meaningful inference and conversation regression checks: python -m unittest -v."""
import unittest
import io
import os
import json
import runpy
import urllib.error
from unittest.mock import patch
import joblib
import numpy as np
import pandas as pd
from credit_core import ROOT, FULL, BASE, next_question, validate, predict, prepare
from question_generator import GenerationError
from test_support import fake_groq

class ChatbotTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {'GROQ_API_KEY': 'test-key-not-real'})
        env.start()
        self.addCleanup(env.stop)

    @patch('question_generator.urllib.request.urlopen', side_effect=fake_groq)
    def test_context_and_model_selected_field(self, transport):
        low = {'Age': 30, 'LTV': 70}
        high = dict(low, LTV=90)
        # The transport fixture chooses from missing fields; production uses Groq.
        self.assertEqual(next_question(low, FULL)['field'], 'Product_Code')
        self.assertEqual(next_question(high, FULL)['field'], 'Net_salary')
        payload = json.loads(transport.call_args.args[0].data)
        state = json.loads(payload['messages'][1]['content'])
        self.assertEqual(state['known_answers'], high)
        self.assertNotIn('Age', state['available_fields'])
        self.assertEqual(payload['response_format']['type'], 'json_schema')
        self.assertTrue(payload['response_format']['json_schema']['strict'])
        self.assertEqual(transport.call_args.args[0].full_url, 'https://api.groq.com/openai/v1/chat/completions')
        self.assertEqual(transport.call_args.args[0].get_header('User-agent'), 'ABC-Credit-Chatbot/1.0')
        self.assertFalse(payload['include_reasoning'])
        self.assertNotIn('test-key-not-real', json.dumps(payload))

    def test_completed_session_makes_no_api_call(self):
        with patch('question_generator.urllib.request.urlopen') as transport:
            self.assertIsNone(next_question(dict.fromkeys(BASE, 1), BASE))
            transport.assert_not_called()

    def test_groq_rate_limit_has_no_automatic_paid_fallback(self):
        error = urllib.error.HTTPError('https://api.groq.com/openai/v1/chat/completions', 429, 'Rate limited', {}, io.BytesIO(b'{}'))
        with patch('question_generator.urllib.request.urlopen', side_effect=error) as transport:
            with self.assertRaisesRegex(GenerationError, 'Groq usage limit'):
                next_question({}, BASE)
            transport.assert_called_once()
            self.assertTrue(transport.call_args.args[0].full_url.startswith('https://api.groq.com/'))

    def test_transient_timeout_recovers_without_static_fallback(self):
        calls = []
        def transport(request, **kwargs):
            calls.append(request)
            if len(calls) == 1:
                raise TimeoutError()
            return fake_groq(request, **kwargs)
        with patch('question_generator.urllib.request.urlopen', side_effect=transport), patch('question_generator.time.sleep'):
            q = next_question({}, BASE)
            self.assertEqual(q['source'], 'groq')
            self.assertEqual(q['generation_attempts'], 2)
            self.assertEqual(len(calls), 2)

    def test_persistent_timeout_has_bounded_retries_and_recovery_metadata(self):
        with patch('question_generator.urllib.request.urlopen', side_effect=TimeoutError) as transport, patch('question_generator.time.sleep'):
            with self.assertRaises(GenerationError) as failed:
                next_question({}, BASE)
            self.assertTrue(failed.exception.retryable)
            self.assertEqual(failed.exception.attempts, 2)
            self.assertEqual(transport.call_count, 2)

    def test_temporary_groq_server_error_recovers(self):
        calls = []
        def transport(request, **kwargs):
            calls.append(request)
            if len(calls) == 1:
                raise urllib.error.HTTPError(request.full_url, 503, 'Busy', {}, io.BytesIO(b'{}'))
            return fake_groq(request, **kwargs)
        with patch('question_generator.urllib.request.urlopen', side_effect=transport), patch('question_generator.time.sleep'):
            self.assertEqual(next_question({}, BASE)['generation_attempts'], 2)

    def test_untrusted_generation_rejected(self):
        for value in [dict(field='Age', text='What is your age?'),
                      dict(field='Pincode', text='What is your postcode?'),
                      dict(field='LTV', text='Your loan is approved, what LTV?'),
                      dict(field='LTV', text='What is the vehicle price to calculate LTV?'),
                      dict(field='LTV', text='What LTV? What loan amount?'),
                      dict(field='LTV', text='What LTV?', decision='APPROVED')]:
            response = {'id': 'chatcmpl-test_invalid', 'choices': [
                {'finish_reason': 'stop', 'message': {'content': json.dumps(value)}}]}
            with patch('question_generator.urllib.request.urlopen', return_value=io.BytesIO(json.dumps(response).encode())):
                with self.assertRaises(GenerationError):
                    next_question({'Age': 30}, BASE)

    def test_timeout_and_missing_key_have_no_static_fallback(self):
        with patch('question_generator.urllib.request.urlopen', side_effect=TimeoutError):
            with self.assertRaises(GenerationError):
                next_question({}, BASE)
        with patch.dict(os.environ, {'GROQ_API_KEY': ''}):
            with self.assertRaises(GenerationError):
                next_question({}, BASE)

    def test_private_launcher_prompts_without_saving_key(self):
        with patch('config.load_local_env'), \
             patch.dict(os.environ, {'GROQ_API_KEY': ''}), \
             patch('getpass.getpass', return_value='temporary-test-key') as prompt, \
             patch('app.main') as launch:
            runpy.run_path(str(ROOT / 'run_chatbot.py'), run_name='__main__')
            prompt.assert_called_once()
            launch.assert_called_once()
            self.assertEqual(os.environ['GROQ_API_KEY'], 'temporary-test-key')
    @patch('question_generator.urllib.request.urlopen', side_effect=fake_groq)
    def test_clarification_keeps_invalid_field(self, transport):
        prior = {'field': 'LTV', 'text': 'What share of the vehicle price is being financed?'}
        q = next_question({'Age': 30}, BASE, previous=prior, validation_error='Enter a percentage from 0.01 to 100.')
        self.assertEqual(q['field'], 'LTV')
        state = json.loads(json.loads(transport.call_args.args[0].data)['messages'][1]['content'])
        self.assertEqual(list(state['available_fields']), ['LTV'])
        self.assertIn('percentage', state['validation_error'])

    def test_invalid_and_pii_answers(self):
        for field, value in [('Age', '17'), ('Age', '25.5'), ('LTV', '101'),
                             ('Net_salary', 'nan'), ('Loan_Amount', 'my phone 12345')]:
            with self.assertRaises(ValueError):
                validate(field, value)
        self.assertEqual(validate('Loan_Amount', '100,000'), 100000)
        self.assertEqual(validate('Product_Code', 'Scooter'), 'SC')

    @patch('question_generator.urllib.request.urlopen', side_effect=fake_groq)
    def test_followup_acknowledges_latest_answer(self, transport):
        for age in (25, 45):
            prior = {'field': 'Age', 'text': 'What is your age in years?'}
            q = next_question({'Age': age}, BASE, previous=prior)
            self.assertIn(str(age), q['text'])
            self.assertEqual(q['based_on'], 'Age')
            self.assertEqual(q['source'], 'groq')
            self.assertTrue(q['response_id'].startswith('chatcmpl-'))
            self.assertGreater(q['generation_ms'], 0)

    def test_context_free_followup_is_rejected(self):
        response = {'id': 'chatcmpl-test_no_context', 'choices': [
            {'finish_reason': 'stop', 'message': {'content': json.dumps({'field': 'Loan_Amount', 'text': 'How much would you like to borrow in INR?'})}}]}
        with patch('question_generator.urllib.request.urlopen', return_value=io.BytesIO(json.dumps(response).encode())):
            with self.assertRaises(GenerationError):
                next_question({'Age': 45}, BASE, previous={'field': 'Age', 'text': 'What is your age?'})

    def test_scores_match_artifact_directly_for_real_data(self):
        bundle = joblib.load(ROOT / 'artifacts' / 'compact_model.joblib')
        raw = pd.read_csv(ROOT / 'training_data.csv', nrows=200)
        raw = raw.loc[pd.to_numeric(raw.Age, errors='coerce').between(18, 60) & raw.LTV.gt(0)].dropna(subset=bundle['fields']).head(100)
        direct = bundle['model'].predict_proba(prepare(raw, bundle['fields']))[:, 1]
        decisions = set()
        for (_, row), p in zip(raw.iterrows(), direct):
            got = predict(bundle, row.to_dict())
            self.assertAlmostEqual(got['decline_probability'], float(p), places=12)
            self.assertEqual(got['decision'], 'DECLINED' if p >= bundle['threshold'] else 'APPROVED')
            decisions.add(got['decision'])
        self.assertEqual(decisions, {'APPROVED', 'DECLINED'})

    @patch('question_generator.urllib.request.urlopen', side_effect=fake_groq)
    def test_model_and_complete_paths(self, transport):
        bundle = joblib.load(ROOT / 'artifacts' / 'compact_model.joblib')
        for salary, ltv in [(0, 95), (25000, 70), (90000, 90)]:
            source = dict(Age=30, Net_salary=salary, Loan_Amount=100000,
                          LTV=ltv, Product_Code='MC', Employment_Type='SAL',
                          PAST_LOANS_ACTIVE='NO_PAST_LOANS')
            answers = {}
            seen = set()
            while (q := next_question(answers, bundle['fields'])):
                self.assertNotIn(q['field'], seen)
                seen.add(q['field'])
                answers[q['field']] = validate(q['field'], source[q['field']])
            self.assertEqual(seen, set(bundle['fields']))
            result = predict(bundle, answers)
            self.assertEqual(result['decision'], 'DECLINED' if result['decline_probability'] >= bundle['threshold'] else 'APPROVED')
            self.assertTrue(0 <= result['decline_probability'] <= 1)
        with self.assertRaises(ValueError):
            predict(bundle, {'Age': 30})
        unseen = prepare(pd.DataFrame([dict(source, Product_Code='UNKNOWN')]), bundle['fields'])
        self.assertTrue(np.isfinite(bundle['model'].predict_proba(unseen)).all())

if __name__ == '__main__':
    unittest.main()
