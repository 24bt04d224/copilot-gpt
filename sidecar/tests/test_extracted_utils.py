"""Unit tests for P01-C extracted and adapted utilities (ssrf.py and coach_rules.py)."""

import socket
import pytest

from app.security.ssrf import SSRFError, is_blocked_ip, validate_external_url
from app.prompts.coach_rules import (
    COACH_RULES,
    INTERVIEWERS,
    DeliverySignals,
    DocText,
    build_system_prompt,
    format_delivery,
    format_document,
)


class TestSSRFBlocklist:
    @pytest.mark.parametrize(
        "ip",
        [
            "0.0.0.0",
            "0.255.255.255",
            "10.0.0.1",
            "10.255.255.254",
            "100.64.0.1",
            "100.127.255.254",
            "127.0.0.1",
            "127.0.1.1",
            "169.254.169.254",  # AWS/GCP/Azure metadata
            "172.16.0.1",
            "172.31.255.254",
            "192.0.0.1",
            "192.168.1.1",
            "198.18.0.1",
            "224.0.0.1",  # multicast
            "240.0.0.1",  # reserved
            "::",
            "::1",
            "fc00::1",    # IPv6 ULA
            "fd12:3456::1",
            "fe80::1",    # IPv6 link-local
            "fe80::1%eth0",
            "ff02::1",    # IPv6 multicast
            "::ffff:127.0.0.1",        # IPv4-mapped loopback
            "::ffff:169.254.169.254",  # IPv4-mapped metadata
            "64:ff9b::10.0.0.1",       # NAT64 private
            "2002:0a00:0001::1",       # 6to4 10.0.0.1
            "not-an-ip",               # fail-closed on unparseable input
        ],
    )
    def test_blocked_ips(self, ip: str):
        assert is_blocked_ip(ip) is True

    @pytest.mark.parametrize(
        "ip",
        [
            "1.1.1.1",
            "8.8.8.8",
            "93.184.216.34",
            "100.63.255.254",   # just below CGNAT
            "100.128.0.1",      # just above CGNAT
            "172.15.255.254",   # just below RFC1918 172.16/12
            "172.32.0.1",       # just above RFC1918 172.16/12
            "2606:4700:4700::1111",
        ],
    )
    def test_public_ips_allowed(self, ip: str):
        assert is_blocked_ip(ip) is False


class TestValidateExternalURL:
    @pytest.mark.parametrize(
        "bad_url",
        [
            "",
            "   ",
            "file:///etc/passwd",
            "ftp://example.com/file.txt",
            "gopher://127.0.0.1:6379/_INFO",
            "javascript:alert(1)",
            "http://",
            "https://user:pass@example.com/",
            "http://localhost:8765/health",
            "http://sub.localhost/api",
            "http://127.0.0.1:8080/internal",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.5/admin",
            "http://[::1]:8000/",
            "http://[fe80::1]/",
        ],
    )
    def test_rejects_unsafe_urls(self, bad_url: str):
        with pytest.raises(SSRFError):
            validate_external_url(bad_url)

    def test_accepts_public_http_and_https(self):
        assert validate_external_url("https://api.example.com/v1/docs") == "https://api.example.com/v1/docs"
        assert validate_external_url("http://93.184.216.34/index.html") == "http://93.184.216.34/index.html"

    def test_dns_resolution_blocks_private_target(self, monkeypatch):
        def fake_getaddrinfo(host, port, type=0):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port))]

        monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
        with pytest.raises(SSRFError, match="resolved to blocked IP"):
            validate_external_url("https://rebind.example.com/", resolve_dns=True)

    def test_dns_resolution_allows_public_target(self, monkeypatch):
        def fake_getaddrinfo(host, port, type=0):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]

        monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
        assert (
            validate_external_url("https://example.com/resume.pdf", resolve_dns=True)
            == "https://example.com/resume.pdf"
        )


class TestCoachRules:
    def test_coach_rules_groundedness_and_style(self):
        assert "No markdown, no bullet points" in COACH_RULES
        assert "Never invent employers" in COACH_RULES
        assert "Try saying it something like this:" in COACH_RULES

    def test_all_six_interviewers_present(self):
        expected = {"recruiter", "hiring-manager", "technical", "behavioral", "vc", "executive"}
        assert set(INTERVIEWERS.keys()) == expected

    def test_build_system_prompt_with_documents_and_question(self):
        doc = DocText(name="resume.pdf", text="Built FastAPI sidecar with Silero VAD.", chars=37)
        prompt = build_system_prompt([doc], action="question", interviewer="technical")
        assert "senior engineer running a technical interview" in prompt
        assert "### resume.pdf (37 extracted characters)" in prompt
        assert "Built FastAPI sidecar with Silero VAD." in prompt
        assert "Ask the candidate ONE new interview question" in prompt

    def test_build_system_prompt_without_documents_and_respond(self):
        prompt = build_system_prompt([], action="respond", interviewer="unknown-role")
        # Unknown interviewer falls back to hiring-manager
        assert "the hiring manager who owns this role" in prompt
        assert "(No documents were uploaded." in prompt
        assert "The candidate just spoke." in prompt

    def test_format_document_truncated_and_vision_method(self):
        doc = DocText(
            name="deck.pdf",
            text="Slide 1",
            chars=1000,
            included_chars=7,
            truncated=True,
            extraction_method="pdf-vision",
        )
        formatted = format_document(doc)
        assert "showing 7 of 1,000 extracted characters, extracted with PDF vision from visual pages" in formatted

    def test_format_delivery(self):
        signals = DeliverySignals(
            duration_sec=42.5,
            words_per_minute=138,
            word_count=98,
            filler_count=2,
            fillers=("um", "like"),
            long_pauses=1,
        )
        rendered = format_delivery(signals)
        assert "42.5s" in rendered
        assert "138 words/min" in rendered
        assert "2 filler words (um, like)" in rendered
        assert "1 long pause(s)" in rendered
