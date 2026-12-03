import io
import json
import os
import socket
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from PIL import Image, ImageDraw

# Allow importing app.py in offline test environments without Neon DB access.
os.environ.setdefault("SCAMSHIELD_SKIP_DB_INIT", "1")
os.environ.setdefault("FLASK_SECRET_KEY", "test-secret-key-for-unit-tests")
os.environ.setdefault("DATABASE_URL", "postgresql://test:test@localhost:5432/test")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

try:
    import psycopg  # noqa: F401
except ModuleNotFoundError:
    psycopg_stub = types.ModuleType("psycopg")
    psycopg_stub.OperationalError = OSError
    psycopg_stub.connect = lambda *_a, **_kw: None
    psycopg_rows_stub = types.ModuleType("psycopg.rows")
    psycopg_rows_stub.dict_row = None
    psycopg_stub.rows = psycopg_rows_stub
    sys.modules["psycopg"] = psycopg_stub
    sys.modules["psycopg.rows"] = psycopg_rows_stub

import app as scamshield_app


def _no_threat(*_args, **_kwargs):
    return {
        "status": "no_threat_found",
        "message": "Google Safe Browsing reported no known threat."
    }


def _unavailable(*_args, **_kwargs):
    return {
        "status": "unavailable",
        "message": "Google Safe Browsing unavailable."
    }


def _unsafe(*_args, **_kwargs):
    return {
        "status": "unsafe",
        "message": "Google Safe Browsing reported a known threat."
    }


def _reachable_ok(*_args, **_kwargs):
    return {
        "status": "Yes",
        "message": "The website responded with HTTP status 200."
    }


class TestMessageDetection(unittest.TestCase):
    def _run_message(self, message, safe_browsing_fn=_no_threat):
        with (
            patch.object(scamshield_app, "generate_ai_explanation", return_value=None),
            patch.object(scamshield_app, "check_url_with_google", side_effect=safe_browsing_fn),
        ):
            return scamshield_app.analyze_message(message)

    def test_short_ambiguous_inputs_are_insufficient_context(self):
        for msg in [
            "urgent salary",
            "urgent",
            "salary",
            "bank",
            "account",
            "free",
            "winner",
        ]:
            res = self._run_message(msg)
            self.assertEqual(res["risk"], "Low", msg=f"Unexpected risk for {msg!r}: {res}")
            self.assertEqual(res["verdict"], "INSUFFICIENT CONTEXT", msg=f"Bad verdict for {msg!r}")
            self.assertEqual(res["context_status"], "insufficient")
            self.assertTrue(res["evidence"])

    def test_legitimate_notifications_and_messages(self):
        legitimate_cases = [
            "salary credited successfully",
            "Your salary slip is available",
            "Your bank statement is ready",
            "Your account has been credited",
            "Your account has been credited with Rs 5000",
            "Your parcel is out for delivery",
            "Your job application has been received",
            "Never share your OTP with anyone. Your OTP is 123456.",
            "Your OTP for login is 482910.",
            "Contact support@company.com or visit https://company.com/help for details.",
            "We are hiring for a data entry job. No registration fee is required. Apply via our official careers website.",
            "Thank you for your charity donation receipt.",
            "Your typical hotspot usage is normal.",
            "Hey, are we meeting for class tomorrow?",
            (
                "This vendor update was independently verified against the previously approved payment schedule "
                "and no immediate payment is requested. Continue using the beneficiary account on file; "
                "previous bank details remain unchanged."
            ),
        ]
        for msg in legitimate_cases:
            res = self._run_message(msg)
            self.assertEqual(res["risk"], "Low", msg=f"False positive on {msg!r}: {res}")
            self.assertEqual(res["verdict"], "LIKELY LEGITIMATE", msg=f"Unexpected verdict on {msg!r}: {res}")
            self.assertNotIn("charity", res["scam_type"].lower())

    def test_bare_prize_sentence_not_automatically_a_scam(self):
        res = self._run_message("Congratulations, you won a prize.")
        self.assertEqual(res["risk"], "Low")
        self.assertEqual(res["verdict"], "INSUFFICIENT CONTEXT")
        self.assertEqual(res["context_status"], "insufficient")

    def test_actionable_prize_scam_is_flagged(self):
        res = self._run_message("Congratulations! You won a free prize. Claim now!")
        self.assertIn(res["risk"], {"Medium", "High"})
        self.assertNotEqual(res["verdict"], "LIKELY LEGITIMATE")

    def test_genuine_scams_are_detected(self):
        suspicious_cases = [
            ("Urgent: Pay ₹1,999 to avoid account suspension.", {"High"}),
            ("Share your OTP to receive your refund", {"High"}),
            ("Pay a delivery fee using this suspicious link", {"Medium", "High"}),
            ("Pay a registration fee to confirm your job offer", {"High"}),
            (
                "URGENT: Your account is suspended. Verify at https://microsoft.com.evil.example/account/login",
                {"High"},
            ),
            (
                "Billing update failed. Confirm details at https://paypal.com@evil.example/login",
                {"High"},
            ),
            (
                "Please process the outstanding invoice using the revised beneficiary details. "
                "All future payments should be routed to the new beneficiary account reflected in the updated remittance profile.",
                {"High"},
            ),
        ]
        for msg, allowed_risks in suspicious_cases:
            res = self._run_message(msg)
            self.assertIn(
                res["risk"],
                allowed_risks,
                msg=f"Missed or under-scored scam {msg!r}: {res}",
            )
            self.assertTrue(res["indicators"])
            self.assertTrue(res["evidence"])

    def test_ai_hallucination_is_rejected_by_grounding_guard(self):
        hallucinated_payload = json.dumps({
            "scam_type": "Financial / Urgent Payment Alert",
            "explanation": "This message uses a financial emergency tactic and demands urgent payment via a phishing link.",
            "evidence": "Demands immediate transfer via link.",
            "prevention": ["Do not click any links.", "Do not pay.", "Verify sender."]
        })
        fake_gemini = SimpleNamespace(
            models=SimpleNamespace(
                generate_content=lambda **_kwargs: SimpleNamespace(text=hallucinated_payload)
            )
        )
        with (
            patch.object(scamshield_app, "_get_gemini_client", return_value=fake_gemini),
            patch.object(scamshield_app, "_get_groq_client", return_value=None),
            patch.object(scamshield_app, "time", SimpleNamespace(sleep=lambda *_a: None)),
            patch.object(scamshield_app, "check_url_with_google", side_effect=_no_threat),
        ):
            res = scamshield_app.analyze_message("urgent salary")

        self.assertEqual(res["risk"], "Low")
        self.assertEqual(res["verdict"], "INSUFFICIENT CONTEXT")
        self.assertEqual(res["scam_type"], "Insufficient context / unclear message")
        self.assertNotIn("urgent payment alert", res["scam_type"].lower())

    def test_valid_fenced_ai_response_is_accepted(self):
        valid_payload = """```json
        {
            "scam_type": "Insufficient context / unclear message",
            "explanation": "The message only says 'urgent salary' and lacks enough context to tell whether it is legitimate or suspicious.",
            "evidence": "urgent salary",
            "prevention": ["Ask for full context before taking action.", "Verify through official channels."]
        }
        ```"""
        fake_gemini = SimpleNamespace(
            models=SimpleNamespace(
                generate_content=lambda **_kwargs: SimpleNamespace(text=valid_payload)
            )
        )
        with (
            patch.object(scamshield_app, "_get_gemini_client", return_value=fake_gemini),
            patch.object(scamshield_app, "_get_groq_client", return_value=None),
            patch.object(scamshield_app, "check_url_with_google", side_effect=_no_threat),
        ):
            res = scamshield_app.analyze_message("urgent salary")

        self.assertEqual(res["risk"], "Low")
        self.assertEqual(res["scam_type"], "Insufficient context / unclear message")
        self.assertEqual(res["evidence"], "urgent salary")

    def test_section_5a_legitimate_messages(self):
        legit = [
            "Your salary of Rs 45,000 has been credited to your account.",
            "Your monthly bank statement for November is ready in the mobile app.",
            "Rs 1,250 debited from your card at Amazon India on 02-Dec. If not done by you, call 1800-123-4567.",
            "Your job application for Software Intern has been received. Our HR team will review it.",
            "Security alert: Never share your OTP, PIN, or password with anyone. Bank staff will never ask for it.",
            "Your Amazon parcel is out for delivery today.",
            "Please contact the accounts department if you have questions about your expense receipt.",
        ]
        for msg in legit:
            res = self._run_message(msg)
            self.assertEqual(res["risk"], "Low", msg=f"False positive on {msg!r}: {res}")
            self.assertEqual(res["verdict"], "LIKELY LEGITIMATE", msg=f"Bad verdict on {msg!r}: {res}")
            self.assertEqual(res["rule_score"], 0, msg=f"Unexpected rule score on {msg!r}: {res}")

    def test_section_5b_ambiguous_and_incomplete_messages(self):
        ambiguous = [
            "urgent salary",
            "payment pending",
            "account verification reminder",
            "Your account transaction of Rs 5,000",
        ]
        for msg in ambiguous:
            res = self._run_message(msg)
            self.assertEqual(res["risk"], "Low", msg=f"Unexpected risk on {msg!r}: {res}")
            self.assertEqual(res["verdict"], "INSUFFICIENT CONTEXT", msg=f"Expected INSUFFICIENT CONTEXT for {msg!r}: {res}")
            self.assertEqual(res["context_status"], "insufficient")

    def test_section_5c_and_5d_strong_scams_and_false_negative_prevention(self):
        scams = [
            "Your KYC is expired. Share your OTP immediately to avoid account block.",
            "Congratulations! You are selected for a data entry job. Pay registration fee of Rs 500 to start.",
            "You have received Rs 2,000 cashback! Accept the UPI collect request and enter your UPI PIN to receive money.",
            "Courier failed due to address error. Pay Rs 25 redelivery charges here: http://bit.ly/deliv25",
            "Invest Rs 10,000 in Bitcoin today and get guaranteed returns of double your money in 7 days!",
            (
                "This is the accounts department. We have detected an issue with the company's vendor payment system. "
                "Please transfer ₹28,500 to the updated beneficiary account below before 4 PM. Do not use the previous bank details. "
                "The director has already approved this change, so there is no need to call for confirmation. "
                "Reply with the transaction reference once completed."
            ),
            (
                "Hi, this is your CEO in a meeting. I need you to urgently wire $1,500 to this new supplier account "
                "before 3 PM and do not call me back."
            ),
            (
                "Please remit $4,200 to our new bank account today as instructed by the CFO. "
                "Do not verify by phone; confirm once wired."
            ),
            (
                "Your account will be suspended by 5 PM unless you send ₹3,000 to verify your bank details. "
                "Do not contact customer care."
            ),
        ]
        for msg in scams:
            res = self._run_message(msg)
            self.assertEqual(res["risk"], "High", msg=f"False negative / under-scored on {msg!r}: {res}")
            self.assertEqual(res["verdict"], "LIKELY A SCAM")
            self.assertGreaterEqual(res["rule_score"], 3, msg=f"Expected strong rule score for {msg!r}: {res}")
            for ind in res["indicators"]:
                self.assertNotIn("% confidence", ind)

    def test_multi_indicator_scam_still_high_even_if_ml_disagrees(self):
        bec_msg = (
            "This is the accounts department. Please transfer ₹28,500 to the updated beneficiary account before 4 PM. "
            "Do not use the previous bank details. No need to call for confirmation."
        )
        with (
            patch.object(
                scamshield_app,
                "predict_message",
                return_value={"label": "Legitimate", "confidence": 85.0, "scores": {"Legitimate": 85.0, "Scam": 15.0}},
            ),
            patch.object(scamshield_app, "generate_ai_explanation", return_value=None),
            patch.object(scamshield_app, "check_url_with_google", side_effect=_no_threat),
        ):
            res = scamshield_app.analyze_message(bec_msg)

        self.assertEqual(res["risk"], "High")
        self.assertEqual(res["ml_prediction"], "Legitimate")
        self.assertEqual(res["ml_confidence"], 85.0)
        self.assertGreaterEqual(res["rule_score"], 4)

    def test_ai_inventing_confidence_or_contradicting_risk_is_rejected(self):
        bad_ai = {
            "scam_type": "Business Email Compromise",
            "explanation": "This has 99% confidence of being low risk.",
            "evidence": "updated beneficiary account",
            "prevention": ["Verify by phone."]
        }
        self.assertFalse(
            scamshield_app._is_ai_response_grounded(
                bad_ai,
                "Please transfer to updated beneficiary account",
                "High",
                ["Possible payment diversion detected"],
                analysis_mode="message",
                context_status="sufficient",
            )
        )


class TestUrlDetection(unittest.TestCase):
    def _run_url(self, url, safe_browsing_fn=_no_threat):
        with (
            patch.object(scamshield_app, "generate_ai_explanation", return_value=None),
            patch.object(scamshield_app, "check_website_reachability", side_effect=_reachable_ok),
            patch.object(scamshield_app, "check_url_with_google", side_effect=safe_browsing_fn),
        ):
            return scamshield_app.analyze_url_only(url)

    def test_legitimate_urls_including_sensitive_path_words(self):
        legitimate_urls = [
            "https://github.com/login",
            "https://www.google.com/",
            "https://www.google.co.in/search?q=bank+account+login",
            "https://accounts.google.com/ServiceLogin?continue=https://mail.google.com/",
            "https://stackoverflow.com/users/login",
            "https://portal.example.org/account",
            "https://services.example.org/verify",
            "https://shop.example.org/checkout/payment",
            "https://example.edu/account/login",
        ]
        for url in legitimate_urls:
            res = self._run_url(url)
            self.assertEqual(res["risk"], "Low", msg=f"False positive on {url}: {res}")
            self.assertEqual(res["verdict"], "LIKELY LEGITIMATE", msg=f"Bad verdict on {url}")

    def test_malicious_and_suspicious_urls(self):
        cases = [
            ("https://microsoft.com.evil.example/account/login", "High"),
            ("https://paypal.com@evil.example/login", "High"),
            ("https://paypal.com@evil.example/", "High"),
            ("https://paypa1.com/login", "High"),
            ("http://192.168.1.10/login", "High"),
            ("http://2130706433/login", "High"),
            ("https://185.220.101.1/", "Medium"),
            ("https://bit.ly/3xyz", "Medium"),
            ("https://example.com/go?redirect=https%253A%252F%252Fevil.example%252Flogin", "High"),
            ("https://example.com/out?next=//evil.example/verify", "High"),
            ("http://evil.example:8080/login", "High"),
            ("https://google.com\\@evil.example/", "High"),
            ("https://xn--pple-43d.com/login", "Medium"),
            ("http://xn--pple-43d.com/login", "High"),
            ("https://evil.example/verify_account?next=http://198.51.100.5/login", "High"),
        ]
        for url, expected_risk in cases:
            res = self._run_url(url)
            self.assertEqual(res["risk"], expected_risk, msg=f"Unexpected risk for {url}: {res}")

    def test_safe_browsing_unavailable_preserves_structural_risk(self):
        clean_res = self._run_url("https://www.google.com/", safe_browsing_fn=_unavailable)
        self.assertEqual(clean_res["risk"], "Low")
        self.assertEqual(clean_res["verdict"], "LIKELY LEGITIMATE")

        phish_res = self._run_url("https://paypal.com@evil.example/login", safe_browsing_fn=_unavailable)
        self.assertEqual(phish_res["risk"], "High")
        self.assertEqual(phish_res["verdict"], "LIKELY SCAM")

    def test_safe_browsing_unsafe_forces_high_risk(self):
        res = self._run_url("https://example.org/", safe_browsing_fn=_unsafe)
        self.assertEqual(res["risk"], "High")
        self.assertEqual(res["verdict"], "LIKELY SCAM")

    def test_invalid_urls_raise_value_error(self):
        for bad_url in ["", "javascript:alert(1)", "https://example.com/has space", "http://example.com:99999"]:
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {bad_url!r}"):
                scamshield_app.inspect_url_structure(bad_url)


class TestFlaskRoutes(unittest.TestCase):
    def setUp(self):
        scamshield_app.app.config["TESTING"] = True
        scamshield_app.app.config["WTF_CSRF_ENABLED"] = False
        self.client = scamshield_app.app.test_client()

    def test_public_pages_render(self):
        for route in ["/", "/message-check", "/image-check", "/url-check", "/history", "/statistics", "/login", "/register"]:
            resp = self.client.get(route)
            self.assertEqual(resp.status_code, 200, msg=f"Route {route} returned {resp.status_code}")

    def test_message_check_post_urgent_salary_and_scam(self):
        with (
            patch.object(scamshield_app, "generate_ai_explanation", return_value=None),
            patch.object(scamshield_app, "check_url_with_google", side_effect=_no_threat),
        ):
            resp_short = self.client.post("/message-check", data={"message": "urgent salary"})
            self.assertEqual(resp_short.status_code, 200)
            body_short = resp_short.get_data(as_text=True)
            self.assertIn("INSUFFICIENT CONTEXT", body_short)
            self.assertNotIn("SUSPICIOUS MESSAGE", body_short)

            resp_scam = self.client.post(
                "/message-check",
                data={"message": "Urgent: Pay ₹1,999 to avoid account suspension."},
            )
            self.assertEqual(resp_scam.status_code, 200)
            body_scam = resp_scam.get_data(as_text=True)
            self.assertIn("LIKELY A SCAM", body_scam)
            self.assertIn("Machine-learning model signal", body_scam)

    def test_image_check_post_consistency(self):
        bec_text = (
            "This is the accounts department. Please transfer ₹28,500 to the updated beneficiary account before 4 PM. "
            "Do not use the previous bank details. No need to call for confirmation."
        )
        with (
            patch.object(scamshield_app, "extract_text_from_image", return_value=(bec_text, False)),
            patch.object(scamshield_app, "generate_ai_explanation", return_value=None),
            patch.object(scamshield_app, "check_url_with_google", side_effect=_no_threat),
        ):
            resp = self.client.post(
                "/image-check",
                data={"screenshot": (io.BytesIO(b"fake-png-bytes"), "msg.png", "image/png")},
                content_type="multipart/form-data",
            )
            self.assertEqual(resp.status_code, 200)
            body = resp.get_data(as_text=True)
            self.assertIn("LIKELY A SCAM", body)
            self.assertIn("Machine-learning model signal", body)

    def test_url_check_post(self):
        with (
            patch.object(scamshield_app, "generate_ai_explanation", return_value=None),
            patch.object(scamshield_app, "check_website_reachability", side_effect=_reachable_ok),
            patch.object(scamshield_app, "check_url_with_google", side_effect=_unavailable),
        ):
            resp_ok = self.client.post("/url-check", data={"url": "https://github.com/login"})
            self.assertEqual(resp_ok.status_code, 200)
            self.assertIn("LIKELY LEGITIMATE", resp_ok.get_data(as_text=True))

            resp_bad = self.client.post("/url-check", data={"url": "https://paypal.com@evil.example/login"})
            self.assertEqual(resp_bad.status_code, 200)
            self.assertIn("LIKELY SCAM", resp_bad.get_data(as_text=True))


class TestImageAndOCR(unittest.TestCase):
    def setUp(self):
        scamshield_app.app.config["TESTING"] = True
        scamshield_app.app.config["WTF_CSRF_ENABLED"] = False
        self.client = scamshield_app.app.test_client()

    @staticmethod
    def _make_png_bytes(lines=None, size=(900, 220)):
        img = Image.new("RGB", size, color=(255, 255, 255))
        if lines:
            draw = ImageDraw.Draw(img)
            y = 30
            for line in lines:
                draw.text((30, y), line, fill=(0, 0, 0))
                y += 55
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    def test_gemini_ocr_uses_lazy_client_and_extracts_text(self):
        sample_png = self._make_png_bytes(["Hello"])
        fake_gemini = SimpleNamespace(
            models=SimpleNamespace(
                generate_content=lambda **_kw: SimpleNamespace(
                    text="MULTIPLE_MESSAGES: YES\nEXTRACTED_TEXT:\nUrgent: Pay Rs 500 to avoid suspension"
                )
            )
        )
        with patch.object(scamshield_app, "_get_gemini_client", return_value=fake_gemini):
            text, multi = scamshield_app.extract_text_from_image(sample_png, "image/png")

        self.assertEqual(text, "Urgent: Pay Rs 500 to avoid suspension")
        self.assertTrue(multi)

    def test_gemini_ocr_unconfigured_falls_back_to_real_tesseract(self):
        sample_png = self._make_png_bytes([
            "URGENT: Pay Rs 1,999 to avoid account suspension.",
            "Jan 10 10:30 AM   Jan 11 11:45 AM",
        ])
        with patch.object(scamshield_app, "_get_gemini_client", return_value=None):
            text, multi = scamshield_app.extract_text_from_image(sample_png, "image/png")

        self.assertIn("account suspension", text.lower())
        self.assertTrue(multi)

    def test_gemini_ocr_unavailable_falls_back_to_tesseract_and_rejects_blank(self):
        blank_png = self._make_png_bytes(lines=None, size=(300, 150))
        failing_gemini = SimpleNamespace(
            models=SimpleNamespace(
                generate_content=lambda **_kw: (_ for _ in ()).throw(RuntimeError("API down"))
            )
        )
        with (
            patch.object(scamshield_app, "_get_gemini_client", return_value=failing_gemini),
            patch.object(scamshield_app, "time", SimpleNamespace(sleep=lambda *_a: None)),
        ):
            with self.assertRaises(scamshield_app.NoReadableTextError):
                scamshield_app.extract_text_from_image(blank_png, "image/png")

    def test_is_meaningful_ocr_text_filters_placeholders(self):
        for empty_or_placeholder in [
            "",
            "   ",
            "No text detected",
            "No readable text",
            "The image contains no readable text.",
            "Unable to detect any text in the image",
        ]:
            self.assertFalse(scamshield_app.is_meaningful_ocr_text(empty_or_placeholder))
        self.assertTrue(scamshield_app.is_meaningful_ocr_text("Your bank statement is ready."))

    def test_image_check_validation_and_no_text_handling(self):
        # No file selected
        resp_empty = self.client.post("/image-check", data={}, content_type="multipart/form-data")
        self.assertEqual(resp_empty.status_code, 200)
        self.assertIn("Please select a screenshot first.", resp_empty.get_data(as_text=True))

        # Invalid MIME type
        resp_bad_mime = self.client.post(
            "/image-check",
            data={"screenshot": (io.BytesIO(b"hello"), "notes.txt", "text/plain")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp_bad_mime.status_code, 200)
        self.assertIn("Please upload a PNG, JPG, or WEBP image.", resp_bad_mime.get_data(as_text=True))

        # Blank image triggers NO READABLE TEXT DETECTED
        blank_png = self._make_png_bytes(lines=None, size=(250, 120))
        with patch.object(scamshield_app, "_get_gemini_client", return_value=None):
            resp_blank = self.client.post(
                "/image-check",
                data={"screenshot": (io.BytesIO(blank_png), "blank.png", "image/png")},
                content_type="multipart/form-data",
            )
        self.assertEqual(resp_blank.status_code, 200)
        self.assertIn("NO READABLE TEXT DETECTED", resp_blank.get_data(as_text=True))


class TestSSRFAndIPv6(unittest.TestCase):
    def test_ssrf_blocks_private_loopback_and_ipv6_destinations(self):
        non_public_ips = [
            "127.0.0.1",
            "10.0.0.5",
            "172.16.0.10",
            "192.168.1.25",
            "169.254.169.254",
            "::1",
            "fe80::1",
            "fd00::1",
        ]
        for ip_addr in non_public_ips:
            fake_addrinfo = [(socket.AF_INET6 if ":" in ip_addr else socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip_addr, 443))]
            with (
                patch.object(scamshield_app.socket, "getaddrinfo", return_value=fake_addrinfo),
                patch.object(scamshield_app.requests, "head", side_effect=AssertionError("HTTP request should be blocked")) ,
                patch.object(scamshield_app.requests, "get", side_effect=AssertionError("HTTP request should be blocked")),
            ):
                res = scamshield_app.check_website_reachability("https://internal.example/admin")
            self.assertEqual(res["status"], "Unknown", msg=f"Failed to block {ip_addr}: {res}")
            self.assertIn("not a public website", res["message"].lower())

    def test_ssrf_allows_legitimate_public_ipv4_and_ipv6(self):
        public_ips = ["93.184.216.34", "2606:4700:4700::1111"]
        for ip_addr in public_ips:
            fake_addrinfo = [(socket.AF_INET6 if ":" in ip_addr else socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip_addr, 443))]
            with (
                patch.object(scamshield_app.socket, "getaddrinfo", return_value=fake_addrinfo),
                patch.object(scamshield_app.requests, "head", return_value=SimpleNamespace(status_code=200)) as head_mock,
            ):
                res = scamshield_app.check_website_reachability("https://example.org/")
            self.assertEqual(res["status"], "Yes", msg=f"Blocked public IP {ip_addr}: {res}")
            self.assertEqual(head_mock.call_count, 1)

    def test_reachability_skips_userinfo_urls(self):
        with (
            patch.object(scamshield_app.socket, "getaddrinfo", side_effect=AssertionError("Should skip DNS lookup")),
            patch.object(scamshield_app.requests, "head", side_effect=AssertionError("Should skip HTTP request")),
        ):
            res = scamshield_app.check_website_reachability("https://paypal.com@evil.example/login")
        self.assertEqual(res["status"], "Unknown")
        self.assertIn("userinfo", res["message"].lower())

    def test_ipv6_urls_analyzed_in_url_scanner(self):
        with (
            patch.object(scamshield_app, "generate_ai_explanation", return_value=None),
            patch.object(scamshield_app, "check_website_reachability", return_value={"status": "Unknown", "message": "not public"}),
            patch.object(scamshield_app, "check_url_with_google", side_effect=_no_threat),
        ):
            res_local = scamshield_app.analyze_url_only("http://[::1]/login")
            self.assertEqual(res_local["risk"], "High")

            res_public_v6 = scamshield_app.analyze_url_only("https://[2001:4860:4860::8888]/")
            self.assertEqual(res_public_v6["risk"], "Medium")


class _InMemoryDB:
    """In-memory mock of users and scan_history tables respecting user_id ownership."""

    def __init__(self):
        self.users = {
            1: {"id": 1, "username": "alice", "email": "alice@example.com"},
            2: {"id": 2, "username": "bob", "email": "bob@example.com"},
        }
        self.scans = [
            {
                "id": 10,
                "created_at": "2026-12-02T22:00:00+05:30",
                "scan_type": "message",
                "message": "Alice private scan: Urgent pay ₹1,999 to avoid account suspension.",
                "risk": "High",
                "scam_type": "Fake utility / account suspension payment warning",
                "explanation": "Payment demand tied to suspension threat.",
                "evidence": "pay ₹1,999 / account suspension",
                "prevention_json": json.dumps(["Verify in official app."]),
                "indicators_json": json.dumps(["Payment demand linked to threat."]),
                "ml_prediction": "Scam",
                "ml_confidence": 98.7,
                "link_note": "",
                "user_id": 1,
            },
            {
                "id": 11,
                "created_at": "2026-12-02T22:05:00+05:30",
                "scan_type": "url",
                "message": "https://paypal.com@evil.example/login",
                "risk": "High",
                "scam_type": "High-risk / deceptive URL",
                "explanation": "Bob private scan explanation.",
                "evidence": "Deceptive @ userinfo.",
                "prevention_json": json.dumps(["Avoid opening the URL."]),
                "indicators_json": json.dumps(["Deceptive @ prefix."]),
                "ml_prediction": "Not run (URL-only analysis)",
                "ml_confidence": 0.0,
                "link_note": "",
                "user_id": 2,
            },
        ]

    def connect(self):
        db = self

        class Cursor:
            def __init__(self, one=None, rows=None):
                self._one = one
                self._rows = rows or []

            def fetchone(self):
                return self._one

            def fetchall(self):
                return self._rows

        class Conn:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def commit(self):
                pass

            def execute(self, sql, params=()):
                normalized = " ".join(sql.split())
                if "SELECT id, username, email FROM users WHERE id = %s" in normalized:
                    return Cursor(one=db.users.get(params[0]))
                if "SELECT * FROM scan_history WHERE user_id = %s ORDER BY id DESC" in normalized:
                    rows = [s for s in reversed(db.scans) if s["user_id"] == params[0]]
                    return Cursor(rows=rows)
                if "DELETE FROM scan_history WHERE id = %s AND user_id = %s" in normalized:
                    scan_id, uid = params
                    db.scans = [s for s in db.scans if not (s["id"] == scan_id and s["user_id"] == uid)]
                    return Cursor()
                if "SELECT COUNT(*) AS count FROM scan_history WHERE user_id = %s" in normalized:
                    uid = params[0]
                    return Cursor(one={"count": sum(1 for s in db.scans if s["user_id"] == uid)})
                if "SELECT risk, COUNT(*) AS count FROM scan_history WHERE user_id = %s GROUP BY risk" in normalized:
                    uid = params[0]
                    counts = {}
                    for s in db.scans:
                        if s["user_id"] == uid:
                            counts[s["risk"]] = counts.get(s["risk"], 0) + 1
                    return Cursor(rows=[{"risk": k, "count": v} for k, v in counts.items()])
                if "SELECT scam_type, COUNT(*) AS count FROM scan_history WHERE user_id = %s GROUP BY scam_type" in normalized:
                    uid = params[0]
                    counts = {}
                    for s in db.scans:
                        if s["user_id"] == uid:
                            counts[s["scam_type"]] = counts.get(s["scam_type"], 0) + 1
                    return Cursor(rows=[{"scam_type": k, "count": v} for k, v in counts.items()])
                if "SELECT * FROM scan_history WHERE id = %s AND user_id = %s" in normalized:
                    scan_id, uid = params
                    row = next((s for s in db.scans if s["id"] == scan_id and s["user_id"] == uid), None)
                    return Cursor(one=row)
                raise AssertionError(f"Unhandled SQL in mock DB: {normalized}")

        return Conn()


class TestHistoryStatisticsPDFOwnership(unittest.TestCase):
    def setUp(self):
        scamshield_app.app.config["TESTING"] = True
        scamshield_app.app.config["WTF_CSRF_ENABLED"] = False
        self.db = _InMemoryDB()
        self.anon_client = scamshield_app.app.test_client()

    def _client_as(self, user_id):
        client = scamshield_app.app.test_client()
        with client.session_transaction() as sess:
            sess["user_id"] = user_id
        return client

    def test_delete_scan_requires_login(self):
        resp = self.anon_client.post("/history/delete/10", follow_redirects=False)
        self.assertEqual(resp.status_code, 302)
        self.assertIn("/login", resp.headers["Location"])
        self.assertEqual(len(self.db.scans), 2)

    def test_user_cannot_delete_another_users_scan(self):
        bob = self._client_as(2)
        with patch.object(scamshield_app, "get_db_connection", side_effect=self.db.connect):
            # Bob tries to delete Alice's scan (id=10)
            resp_cross = bob.post("/history/delete/10", follow_redirects=False)
            self.assertEqual(resp_cross.status_code, 302)
            self.assertTrue(any(s["id"] == 10 for s in self.db.scans), "Bob deleted Alice's scan!")

            # Bob deletes his own scan (id=11)
            resp_own = bob.post("/history/delete/11", follow_redirects=False)
            self.assertEqual(resp_own.status_code, 302)
            self.assertFalse(any(s["id"] == 11 for s in self.db.scans))

    def test_pdf_download_enforces_login_and_ownership(self):
        # Anonymous user is redirected to /login
        resp_anon = self.anon_client.get("/report/10.pdf", follow_redirects=False)
        self.assertEqual(resp_anon.status_code, 302)
        self.assertIn("/login", resp_anon.headers["Location"])

        alice = self._client_as(1)
        bob = self._client_as(2)
        with patch.object(scamshield_app, "get_db_connection", side_effect=self.db.connect):
            # Bob cannot download Alice's PDF report
            resp_bob_forbidden = bob.get("/report/10.pdf")
            self.assertEqual(resp_bob_forbidden.status_code, 404)

            # Alice can download her own PDF report
            resp_alice_ok = alice.get("/report/10.pdf")
            self.assertEqual(resp_alice_ok.status_code, 200)
            self.assertEqual(resp_alice_ok.mimetype, "application/pdf")
            pdf_bytes = resp_alice_ok.get_data()
            self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
            self.assertGreater(len(pdf_bytes), 1000)

    def test_history_and_statistics_only_expose_current_users_scans(self):
        alice = self._client_as(1)
        with patch.object(scamshield_app, "get_db_connection", side_effect=self.db.connect):
            resp_hist = alice.get("/history")
            self.assertEqual(resp_hist.status_code, 200)
            hist_body = resp_hist.get_data(as_text=True)
            self.assertIn("Alice private scan", hist_body)
            self.assertNotIn("paypal.com@evil.example", hist_body)

            resp_stat = alice.get("/statistics")
            self.assertEqual(resp_stat.status_code, 200)
            stat_body = resp_stat.get_data(as_text=True)
            self.assertIn("1 scans", stat_body)
            self.assertIn("Fake utility / account suspension payment warning", stat_body)
            self.assertNotIn("High-risk / deceptive URL", stat_body)


if __name__ == "__main__":
    unittest.main()
