"""SSRF IP-blocklist and external URL validator.

Adapted from ukez15-interview-copilot (MIT License, commit 4a80d84):
  src/backend/src/InterviewCopilot.Infrastructure/Web/BlockedAddresses.cs
"""

from __future__ import annotations

import ipaddress
import socket
from typing import Union
from urllib.parse import urlsplit

IPAddressLike = Union[str, ipaddress.IPv4Address, ipaddress.IPv6Address]

_ALLOWED_SCHEMES = frozenset({"http", "https"})
_BLOCKED_HOSTNAMES = frozenset({"localhost", "localhost.localdomain"})


class SSRFError(ValueError):
    """Raised when a URL or IP address violates SSRF guardrails."""


def _is_blocked_v4_bytes(b: bytes) -> bool:
    """Return True if 4-byte IPv4 address falls in a blocked/non-public range."""
    return (
        b[0] == 0                                        # 0.0.0.0/8 (unspecified)
        or b[0] == 10                                    # 10.0.0.0/8 (RFC1918 private)
        or (b[0] == 100 and (b[1] & 0xC0) == 64)         # 100.64.0.0/10 (RFC6598 CGNAT)
        or b[0] == 127                                   # 127.0.0.0/8 (loopback)
        or (b[0] == 169 and b[1] == 254)                 # 169.254.0.0/16 (link-local / metadata)
        or (b[0] == 172 and (b[1] & 0xF0) == 16)         # 172.16.0.0/12 (RFC1918 private)
        or (b[0] == 192 and b[1] == 0 and b[2] == 0)     # 192.0.0.0/24 (IETF protocol)
        or (b[0] == 192 and b[1] == 168)                 # 192.168.0.0/16 (RFC1918 private)
        or (b[0] == 198 and (b[1] & 0xFE) == 18)         # 198.18.0.0/15 (benchmarking)
        or b[0] >= 224                                   # 224.0.0.0/4 multicast + 240.0.0.0/4 reserved
    )


def _is_blocked_v6_bytes(b: bytes) -> bool:
    """Return True if 16-byte IPv6 address falls in a blocked/non-public range."""
    if (b[0] & 0xFE) == 0xFC:                            # fc00::/7 (unique local / ULA)
        return True
    if b[0] == 0xFE and (b[1] & 0xC0) == 0x80:           # fe80::/10 (link-local)
        return True
    if b[0] == 0xFF:                                     # ff00::/8 (multicast)
        return True
    if b[:12] == b"\x00" * 12:                           # ::/96 (::, ::1, deprecated IPv4-compatible)
        return True
    if b[0] == 0x00 and b[1] == 0x64 and b[2] == 0xFF and b[3] == 0x9B and b[4:12] == b"\x00" * 8:
        return _is_blocked_v4_bytes(b[12:16])            # 64:ff9b::/96 (NAT64 embedded IPv4)
    if b[0] == 0x20 and b[1] == 0x02:
        return _is_blocked_v4_bytes(b[2:6])              # 2002::/16 (6to4 embedded IPv4)
    return False


def is_blocked_ip(address: IPAddressLike) -> bool:
    """Return True if an IP address is unsafe for outbound sidecar requests.

    Blocks loopback, RFC1918 private, link-local, CGNAT, multicast, reserved,
    unspecified, IPv6 ULA/link-local/multicast, and IPv4-mapped/NAT64/6to4
    addresses embedding blocked IPv4 ranges. Unparseable inputs fail closed.
    """
    try:
        if isinstance(address, str):
            # Strip IPv6 zone identifier (e.g. fe80::1%eth0) before parsing
            cleaned = address.strip().strip("[]").split("%", 1)[0]
            parsed = ipaddress.ip_address(cleaned)
        elif isinstance(address, (ipaddress.IPv4Address, ipaddress.IPv6Address)):
            parsed = address
        else:
            return True
    except ValueError:
        return True

    if isinstance(parsed, ipaddress.IPv4Address):
        return _is_blocked_v4_bytes(parsed.packed)

    if parsed.ipv4_mapped is not None:
        return _is_blocked_v4_bytes(parsed.ipv4_mapped.packed)

    return _is_blocked_v6_bytes(parsed.packed)


def validate_external_url(url: str, *, resolve_dns: bool = False) -> str:
    """Validate that a user-supplied URL is an external HTTP(S) target.

    Rejects non-HTTP(S) schemes, missing hostnames, embedded credentials,
    localhost hostnames, and literal blocked IP addresses. When ``resolve_dns``
    is True, also resolves DNS and rejects any blocked target IP.
    """
    if not isinstance(url, str) or not url.strip():
        raise SSRFError("URL must be a non-empty string")

    candidate = url.strip()
    parsed = urlsplit(candidate)
    scheme = parsed.scheme.lower()
    if scheme not in _ALLOWED_SCHEMES:
        raise SSRFError(f"Blocked URL scheme: {scheme or '<empty>'}")

    if parsed.username is not None or parsed.password is not None:
        raise SSRFError("URLs with embedded credentials are not allowed")

    hostname = (parsed.hostname or "").strip().rstrip(".").lower()
    if not hostname:
        raise SSRFError("URL must include a hostname")

    if hostname in _BLOCKED_HOSTNAMES or hostname.endswith(".localhost"):
        raise SSRFError(f"Blocked localhost hostname: {hostname}")

    # Check literal IPv4 / IPv6 hostnames directly
    try:
        ip_obj = ipaddress.ip_address(hostname.split("%", 1)[0])
    except ValueError:
        ip_obj = None

    if ip_obj is not None:
        if is_blocked_ip(ip_obj):
            raise SSRFError(f"Blocked IP address: {hostname}")
        return candidate

    if resolve_dns:
        port = parsed.port or (443 if scheme == "https" else 80)
        try:
            infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise SSRFError(f"DNS resolution failed for {hostname}: {exc}") from exc

        if not infos:
            raise SSRFError(f"DNS resolution returned no addresses for {hostname}")

        for info in infos:
            sockaddr = info[4]
            if not sockaddr:
                raise SSRFError(f"Invalid resolved address for {hostname}")
            if is_blocked_ip(sockaddr[0]):
                raise SSRFError(f"Hostname {hostname} resolved to blocked IP {sockaddr[0]}")

    return candidate
