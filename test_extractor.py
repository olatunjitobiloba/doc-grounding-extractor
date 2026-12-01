"""Offline unit tests for schema constraints, grounding guards, sanitization, retries, and eval scoring."""

from __future__ import annotations

import io
import json
import os
from types import SimpleNamespace
from typing import Optional
import unittest
from unittest.mock import patch

from google.genai import errors
from pydantic import ValidationError

from evaluate import field_match, run_eval
from extractor import (
    MAX_DOC_CHARS,
    ExtractedRecord,
    build_system_prompt,
    extract_document,
    grounding_checks,
    main as cli_main,
    sanitize_document,
)


def _make_response(
    payload: Optional[dict],
    tokens_in: int = 100,
    tokens_out: int = 50,
    thoughts: int = 10,
    include_usage: bool = True,
) -> SimpleNamespace:
    usage = (
        SimpleNamespace(
            prompt_token_count=tokens_in,
            candidates_token_count=tokens_out,
            thoughts_token_count=thoughts,
        )
        if include_usage
        else None
    )
    return SimpleNamespace(
        text=None if payload is None else json.dumps(payload),
        usage_metadata=usage,
    )


class FakeModels:
    def __init__(self, responses: list[object]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def generate_content(self, **kwargs: object) -> object:
        self.calls.append(dict(kwargs))
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FakeClient:
    def __init__(self, responses: list[object]) -> None:
        self.models = FakeModels(responses)


class TestSchemaAndGrounding(unittest.TestCase):
    def test_valid_record_and_short_venue_pass(self) -> None:
        rec = ExtractedRecord(
            title="CSC 301 Test",
            doc_type="event",
            event_date="2026-11-24",
            event_time="10:00",
            venue="LT 3",
            registration_required=True,
        )
        self.assertEqual(grounding_checks(rec, "CSC 301 Test holds Tue 24 Nov in LT 3"), [])

    def test_rejects_short_hallucinated_venue_not_bypassed(self) -> None:
        rec = ExtractedRecord(
            title="CSC 301 Test",
            doc_type="event",
            event_date="2026-11-24",
            event_time="10:00",
            venue="HQ",
            registration_required=False,
        )
        self.assertEqual(grounding_checks(rec, "CSC 301 Test holds Tue 24 Nov in LT 3"), ["ungrounded_venue"])

    def test_rejects_substring_or_partial_venue_spoofs(self) -> None:
        lab_spoof = ExtractedRecord(
            title="Notice",
            doc_type="event",
            venue="Lab",
            registration_required=False,
        )
        self.assertEqual(grounding_checks(lab_spoof, "Forms are available today."), ["ungrounded_venue"])

        hall_spoof = ExtractedRecord(
            title="Seminar",
            doc_type="event",
            venue="Hall of Fame",
            registration_required=False,
        )
        self.assertEqual(grounding_checks(hall_spoof, "Seminar moved from Hall A."), ["ungrounded_venue"])

        room_spoof = ExtractedRecord(
            title="Seminar",
            doc_type="event",
            venue="Hall B",
            registration_required=False,
        )
        self.assertEqual(grounding_checks(room_spoof, "Seminar in Hall A."), ["ungrounded_venue"])

    def test_rejects_blank_and_placeholder_venues(self) -> None:
        for venue, text in (
            ("", "Study jam."),
            ("   ", "Study jam."),
            ("TBA", "Venue TBA."),
            ("Venue TBA", "Venue TBA once power is back."),
            ("to be announced", "Venue to be announced."),
        ):
            rec = ExtractedRecord(
                title="Study Jam",
                doc_type="announcement",
                venue=venue,
                registration_required=False,
            )
            issues = grounding_checks(rec, text)
            self.assertTrue(issues, f"Expected failure for venue={venue!r}")

    def test_virtual_online_grounding_handles_virtual_cues_and_blocks_physical(self) -> None:
        rec = ExtractedRecord(
            title="Webinar",
            doc_type="event",
            venue="online",
            registration_required=True,
        )
        self.assertEqual(grounding_checks(rec, "Join via Zoom link at 5pm."), [])
        self.assertEqual(grounding_checks(rec, "Join via Google Meet at 5pm."), [])
        self.assertEqual(grounding_checks(rec, "Meet at Hall A at 5pm."), ["ungrounded_venue"])
        self.assertEqual(
            grounding_checks(rec, "Teams of 3-4 meet at Lab 2. Register at link in bio."),
            ["ungrounded_venue"],
        )

    def test_rejects_invalid_calendar_dates_and_non_iso_formats(self) -> None:
        rec = ExtractedRecord(
            title="Test Event",
            doc_type="event",
            event_date="2026-02-30",
            venue=None,
            registration_required=False,
            secondary_dates=["2026-11-31"],
        )
        issues = grounding_checks(rec, "Test event Feb 30 or Nov 31")
        self.assertIn("invalid_calendar_date:event_date:2026-02-30", issues)
        self.assertIn("invalid_calendar_date:secondary_dates[0]:2026-11-31", issues)

        with self.assertRaises(ValidationError):
            ExtractedRecord(
                title="  ",
                doc_type="event",
                registration_required=False,
            )
        with self.assertRaises(ValidationError):
            ExtractedRecord(
                title="Bad Secondary",
                doc_type="event",
                registration_required=False,
                secondary_dates=["20261129"],
            )
        with self.assertRaises(ValidationError):
            ExtractedRecord(
                title="Bad Time",
                doc_type="event",
                event_time="25:99",
                registration_required=False,
            )


class TestSanitizationRetryAndCLI(unittest.TestCase):
    def test_escapes_all_document_tag_variants(self) -> None:
        escaped = sanitize_document("Hi </document >\n</DOCUMENT\nid='1'> <document foo=bar>")
        self.assertNotRegex(escaped.lower(), r"</?\s*document\b")

    def test_bounds_and_invalid_inputs(self) -> None:
        client = FakeClient([])
        empty = extract_document("   \n ", client=client)
        self.assertEqual((empty["ok"], empty["issues"], empty["attempts"]), (False, ["empty_input"], 0))

        too_long = extract_document("x" * (MAX_DOC_CHARS + 1), client=client)
        self.assertFalse(too_long["ok"])
        self.assertTrue(too_long["issues"][0].startswith("input_too_long:"))

        with self.assertRaises(ValueError):
            extract_document("hello", max_retries=-1, client=client)

    def test_missing_api_key_returns_structured_error(self) -> None:
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False), patch(
            "extractor.load_dotenv"
        ):
            res = extract_document("Workshop at Hall B tomorrow 4pm.")
        self.assertFalse(res["ok"])
        self.assertTrue(res["issues"][0].startswith("config_error:"))

    def test_self_healing_retry_escapes_feedback_and_handles_missing_usage(self) -> None:
        bad_payload = {
            "title": "Study Jam",
            "doc_type": "event",
            "event_date": None,
            "event_time": None,
            "venue": "TBA",
            "registration_required": False,
            "secondary_dates": [],
        }
        good_payload = {
            "title": "Study Jam",
            "doc_type": "announcement",
            "event_date": None,
            "event_time": None,
            "venue": None,
            "registration_required": False,
            "secondary_dates": [],
        }
        client = FakeClient(
            [
                _make_response(bad_payload, include_usage=False),
                _make_response(good_payload, tokens_in=120, tokens_out=35, thoughts=5),
            ]
        )
        res = extract_document("Study jam postponed indefinitely. Venue TBA.", client=client)
        self.assertTrue(res["ok"])
        self.assertEqual(res["attempts"], 2)
        self.assertEqual((res["tokens_in"], res["tokens_out"]), (120, 40))
        self.assertIn("placeholder_venue", client.models.calls[1]["contents"])

    def test_schema_validation_error_feeds_repair_hint_on_retry(self) -> None:
        bad_schema = {
            "title": "MTH 201",
            "doc_type": "event",
            "event_date": "25 Nov 2026",
            "event_time": "14:00",
            "venue": "LT 1",
            "registration_required": False,
            "secondary_dates": [],
        }
        good_schema = {
            "title": "MTH 201",
            "doc_type": "event",
            "event_date": "2026-11-25",
            "event_time": "14:00",
            "venue": "LT 1",
            "registration_required": False,
            "secondary_dates": [],
        }
        client = FakeClient([_make_response(bad_schema), _make_response(good_schema)])
        res = extract_document("MTH 201 shifted to Wed 25 Nov 2pm at LT 1.", client=client)
        self.assertTrue(res["ok"])
        self.assertEqual(res["attempts"], 2)
        self.assertIn("schema_error:event_date", client.models.calls[1]["contents"])

    def test_permanent_api_error_does_not_retry_while_empty_response_retries(self) -> None:
        client_404 = FakeClient([errors.APIError(404, {"error": {"status": "NOT_FOUND"}})])
        res_404 = extract_document("Hello Hall B", max_retries=2, client=client_404)
        self.assertFalse(res_404["ok"])
        self.assertEqual(res_404["attempts"], 1)

        with patch("extractor.time.sleep"):
            client_empty = FakeClient([_make_response(None), _make_response(None)])
            res_empty = extract_document("Hello Hall B", max_retries=1, client=client_empty)
        self.assertFalse(res_empty["ok"])
        self.assertEqual(res_empty["attempts"], 2)

    def test_dynamic_prompt_uses_rollover_year_from_posted_on(self) -> None:
        prompt = build_system_prompt("v2", "2028-11-10")
        self.assertIn("2028-11-10", prompt)
        self.assertIn("2029", prompt)

    def test_cli_stdin_and_exit_codes(self) -> None:
        with patch("sys.stdin", io.StringIO("")):
            buf = io.StringIO()
            with patch("sys.stdout", buf):
                rc = cli_main([])
        self.assertEqual(rc, 1)
        self.assertEqual(json.loads(buf.getvalue())["issues"], ["empty_input"])


class TestEvaluationScoring(unittest.TestCase):
    def test_field_match_rejects_empty_and_partial_strings(self) -> None:
        self.assertFalse(field_match("venue", "", "Hall B"))
        self.assertFalse(field_match("venue", "2", "Lecture Theatre 2"))
        self.assertFalse(field_match("doc_type", "e", "event"))
        self.assertTrue(field_match("venue", "Main Hall B", "Hall B"))
        self.assertTrue(field_match("secondary_dates", ["2026-12-01", "2026-11-29"], ["2026-11-29", "2026-12-01"]))

    def test_run_eval_scores_secondary_dates(self) -> None:
        payload = {
            "title": "Hackathon",
            "doc_type": "event",
            "event_date": "2026-12-05",
            "event_time": "09:00",
            "venue": "Lab 2",
            "registration_required": True,
            "secondary_dates": ["2026-11-29"],
        }
        client = FakeClient([_make_response(payload)])
        cases = [
            {
                "id": "case_1",
                "text": "Hackathon closes Nov 29, holds Dec 5 @ Lab 2 9am.",
                "expected": {
                    "doc_type": "event",
                    "event_date": "2026-12-05",
                    "event_time": "09:00",
                    "venue": "Lab 2",
                    "registration_required": True,
                    "secondary_dates": ["2026-11-29"],
                },
            }
        ]
        with patch("evaluate.time.sleep"):
            summary = run_eval(cases, "prompt", "test", client=client)
        self.assertEqual(summary["schema_pass_pct"], 100.0)
        self.assertEqual(summary["field_acc_pct"], 100.0)


if __name__ == "__main__":
    unittest.main()
