"""Optional Chromium tests; Groq transport is simulated, never billed."""
import unittest
from pathlib import Path
import test_http

try:
    from playwright.sync_api import sync_playwright, expect
except ImportError:
    sync_playwright = None

@unittest.skipIf(sync_playwright is None, 'Optional Playwright not installed')
class BrowserTests(unittest.TestCase):
    def setUp(self):
        self.playwright = sync_playwright().start()
        self.addCleanup(self.playwright.stop)
        if not Path(self.playwright.chromium.executable_path).exists():
            self.skipTest('Optional Chromium browser not installed')
        self.fixture = test_http.HTTPTests('test_session_validation_and_decision')
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.browser = self.playwright.chromium.launch(headless=True)
        self.addCleanup(self.browser.close)
        self.page = self.browser.new_page()

    def test_age_followup_and_final_model_trace_in_browser(self):
        page = self.page
        page.goto(self.fixture.url)
        expect(page.locator('#start')).to_be_enabled()
        with page.expect_response(lambda r: r.url.endswith('/api/start')) as response:
            page.locator('#start').click()
        d = response.value.json()
        self.assertEqual(d['question']['field'], 'Age')
        values = dict(Age='45', Loan_Amount='100000', LTV='90', Net_salary='25000', Product_Code='MC')
        for i in range(5):
            q = d['question']
            with page.expect_response(lambda r: r.url.endswith('/api/answer')) as response:
                if q['options']:
                    page.get_by_role('button', name=q['options'][values[q['field']]], exact=True).click()
                else:
                    page.locator('#answer').fill(values[q['field']])
                    page.locator('#send').click()
            d = response.value.json()
            if i == 0:
                self.assertIn('45', d['question']['text'])
                expect(page.locator('#chat .bubble').last).to_contain_text('45')
                expect(page.locator('#status')).to_contain_text('Live Groq')
                self.assertNotIn('generated in 0 ms', page.locator('#status').inner_text())
        result = d['result']
        expect(page.locator('#chat .bubble').last).to_contain_text(result['decision'])
        expect(page.locator('#hint')).to_contain_text('Decline threshold')
        expect(page.locator('#diagnostics')).to_contain_text(result['artifact_sha256'])
        self.assertEqual(page.locator('#error').inner_text(), '')
        page.reload()
        expect(page.locator('#chat .bubble').last).to_contain_text(result['reference'])

    def test_old_backend_is_blocked_before_start(self):
        self.page.route('**/api/status', lambda route: route.fulfill(
            status=404, content_type='application/json', body='{"error":"Not found"}'))
        self.page.goto(self.fixture.url)
        expect(self.page.locator('#error')).to_contain_text('OLD or different backend')
        expect(self.page.locator('#start')).to_be_disabled()
        self.assertEqual(self.page.locator('#chat .bubble').count(), 0)

    def test_failed_generation_can_retry_same_answer_without_retyping(self):
        import app
        page = self.page
        page.goto(self.fixture.url)
        expect(page.locator('#start')).to_be_enabled()
        page.locator('#start').click()
        expect(page.locator('#answer')).to_be_visible()
        attempts = []
        def temporary_failure(route):
            attempts.append(1)
            if len(attempts) == 1:
                route.fulfill(status=503, headers={'Content-Type': 'application/json',
                    'X-ABC-Protocol': '3', 'X-ABC-Build': app.BUILD},
                    body='{"error":"Temporary connection interruption","retryable":true,"attempts":2,"retry_after_seconds":0}')
            else:
                route.continue_()
        page.route('**/api/answer', temporary_failure)
        page.locator('#answer').fill('45')
        page.locator('#send').click()
        expect(page.locator('#retry')).to_be_visible()
        expect(page.locator('#answer')).to_have_value('45')
        with page.expect_response(lambda response: response.url.endswith('/api/answer')) as response:
            page.locator('#retry').click()
        d = response.value.json()
        self.assertEqual(d['answered'], 1)
        self.assertIn('45', d['question']['text'])
        expect(page.locator('#retry')).to_be_hidden()
        expect(page.locator('#error')).to_be_empty()

if __name__ == '__main__':
    unittest.main()
