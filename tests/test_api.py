from __future__ import annotations

import unittest

try:
    from fastapi.testclient import TestClient

    from injectcheck.api import MAX_REQUEST_BYTES, create_app
except ImportError:  # The API extra is optional in the base install.
    TestClient = None  # type: ignore[assignment,misc]
    MAX_REQUEST_BYTES = 0
    create_app = None  # type: ignore[assignment]


@unittest.skipIf(TestClient is None, "install InjectCheck with the [api] extra")
class ApiTests(unittest.TestCase):
    def setUp(self) -> None:
        assert create_app is not None and TestClient is not None
        self.client = TestClient(create_app(use_llm=False))

    def test_check_returns_advisory_report_without_llm(self) -> None:
        response = self.client.post("/check", json={"text": "What time is it?", "use_llm": False})
        self.assertEqual(response.status_code, 200, response.text)
        report = response.json()
        self.assertEqual(report["verdict"], "ALLOW")
        self.assertIsNone(report["llm_score"])
        self.assertIn("limitations", report)

    def test_oversized_body_is_rejected_before_json_validation(self) -> None:
        # Deliberately malformed JSON: the body limit must take precedence over parsing.
        oversized = b"{" + (b"x" * MAX_REQUEST_BYTES)
        response = self.client.post(
            "/check", content=oversized, headers={"content-type": "application/json"}
        )
        self.assertEqual(response.status_code, 413, response.text)
        self.assertEqual(response.json()["detail"], "Request body too large")

    def test_text_field_limit_is_enforced(self) -> None:
        response = self.client.post("/check", json={"text": "x" * 100_001, "use_llm": False})
        self.assertEqual(response.status_code, 422, response.text)


if __name__ == "__main__":
    unittest.main()
