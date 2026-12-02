import unittest
from core import detect_text_indicators, detect_url_indicators


class ScamShieldCoreTests(unittest.TestCase):
    def test_urgent_prize_message_indicators(self):
        result = detect_text_indicators(
            "Urgent! You won a prize. Verify your bank account immediately."
        )
        self.assertGreaterEqual(len(result), 3)

    def test_plain_message_has_no_rule_indicators(self):
        result = detect_text_indicators(
            "Hi, are we meeting at the library at three?"
        )
        self.assertEqual(result, [])

    def test_ip_url_is_flagged(self):
        result = detect_url_indicators("http://192.0.2.10/login")
        self.assertTrue(any("IP address" in item for item in result))

    def test_http_url_is_flagged(self):
        result = detect_url_indicators("http://example.com")
        self.assertTrue(any("HTTPS" in item for item in result))


if __name__ == "__main__":
    unittest.main()
