"""URL feature extractor combining DSA string analysis, cybersecurity heuristics, and WHOIS domain age."""

from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache
from typing import Any
from urllib.parse import urlparse

from src.dsa_utils import (
    KeywordTrie,
    is_ip_address,
    min_edit_distance,
    shannon_entropy,
    single_pass_char_stats,
)

SUSPICIOUS_KEYWORDS = [
    "login",
    "signin",
    "verify",
    "update",
    "secure",
    "account",
    "banking",
    "confirm",
    "webscr",
    "ebayisapi",
    "suspend",
    "password",
    "wallet",
    "recover",
    "unlock",
    "billing",
    "authenticate",
    "validation",
    "security",
    "cmd",
    "admin",
]

TARGET_BRANDS = [
    "paypal",
    "google",
    "apple",
    "microsoft",
    "amazon",
    "netflix",
    "facebook",
    "instagram",
    "chase",
    "wellsfargo",
    "bankofamerica",
    "citibank",
    "dropbox",
    "github",
    "linkedin",
    "adobe",
    "yahoo",
    "outlook",
    "binance",
    "coinbase",
]

URL_SHORTENERS = {
    "bit.ly",
    "tinyurl.com",
    "goo.gl",
    "t.co",
    "ow.ly",
    "is.gd",
    "buff.ly",
    "adf.ly",
    "bit.do",
    "mcafee.com",
    "su.pr",
    "cutt.ly",
    "rb.gy",
    "shorturl.at",
    "tiny.cc",
}

SUSPICIOUS_TLDS = {
    "tk",
    "ml",
    "ga",
    "cf",
    "gq",
    "xyz",
    "top",
    "work",
    "click",
    "link",
    "zip",
    "mov",
    "buzz",
    "country",
    "stream",
    "kim",
    "pw",
    "club",
    "info",
    "support",
}

# Common second-level domains used in ccTLDs (e.g., co.uk, com.au)
SECOND_LEVEL_TLDS = {"co", "com", "org", "net", "gov", "edu", "ac"}

_KEYWORD_TRIE = KeywordTrie(SUSPICIOUS_KEYWORDS)
_BRAND_TRIE = KeywordTrie(TARGET_BRANDS)

LEXICAL_FEATURE_NAMES = [
    "url_length",
    "hostname_length",
    "path_length",
    "query_length",
    "tld_length",
    "dot_count",
    "hyphen_count",
    "underscore_count",
    "slash_count",
    "question_count",
    "equal_count",
    "at_symbol_count",
    "ampersand_count",
    "percent_count",
    "special_char_count",
    "special_char_ratio",
    "digit_count",
    "digit_ratio",
    "max_digit_run",
    "uppercase_count",
    "has_ip_address",
    "has_port",
    "subdomain_count",
    "prefix_suffix_hyphen",
    "is_shortened_url",
    "suspicious_tld",
    "has_punycode",
    "url_entropy",
    "hostname_entropy",
    "suspicious_keyword_count",
    "brand_impersonation",
    "brand_typosquatting",
]


def strip_scheme(url: str) -> str:
    """Remove leading http:// or https:// scheme for scheme-agnostic lexical analysis."""
    cleaned = url.strip()
    lower = cleaned.lower()
    if lower.startswith("https://"):
        return cleaned[8:]
    if lower.startswith("http://"):
        return cleaned[7:]
    return cleaned


def normalize_url(url: str) -> str:
    """Ensure URL has a scheme for consistent parsing."""
    cleaned = url.strip()
    if not cleaned:
        return "http://"
    if "://" not in cleaned:
        return f"http://{cleaned}"
    return cleaned


def _split_domain_parts(hostname: str) -> tuple[str, str, str]:
    """Return (subdomains, registrable_label, tld) for a non-IP hostname."""
    if not hostname or is_ip_address(hostname):
        return "", hostname, ""

    parts = [p for p in hostname.lower().split(".") if p]
    if len(parts) == 1:
        return "", parts[0], ""
    if len(parts) >= 3 and parts[-2] in SECOND_LEVEL_TLDS and len(parts[-1]) == 2:
        tld = f"{parts[-2]}.{parts[-1]}"
        reg_label = parts[-3]
        subdomains = ".".join(parts[:-3])
        return subdomains, reg_label, tld

    tld = parts[-1]
    reg_label = parts[-2]
    subdomains = ".".join(parts[:-2])
    return subdomains, reg_label, tld


@lru_cache(maxsize=512)
def lookup_domain_age_days(hostname: str) -> int:
    """Query WHOIS creation date and return domain age in days, or -1 if unavailable."""
    if not hostname or is_ip_address(hostname):
        return -1

    try:
        import whois  # type: ignore
    except ImportError:
        return -1

    try:
        record = whois.whois(hostname)
        creation_date = getattr(record, "creation_date", None)
        if isinstance(creation_date, list):
            creation_date = creation_date[0] if creation_date else None
        if not isinstance(creation_date, datetime):
            return -1

        if creation_date.tzinfo is None:
            creation_date = creation_date.replace(tzinfo=timezone.utc)
        now = datetime.now(timezone.utc)
        age = (now - creation_date).days
        return max(age, 0)
    except Exception:
        return -1


def extract_features(
    url: str,
    include_domain_age: bool = False,
    return_details: bool = False,
) -> dict[str, Any]:
    """Extract lexical, DSA string, and cybersecurity features from a URL."""
    original_url = url.strip()
    lexical_url = strip_scheme(original_url)
    normalized = normalize_url(original_url)
    parsed = urlparse(normalized)

    hostname = (parsed.hostname or "").lower()
    path = parsed.path or ""
    query = parsed.query or ""

    char_stats = single_pass_char_stats(lexical_url)
    url_len = max(len(lexical_url), 1)

    has_ip = int(is_ip_address(hostname))
    subdomains, reg_label, tld = _split_domain_parts(hostname)

    subdomain_count = 0 if has_ip or not subdomains else len(subdomains.split("."))
    tld_leaf = tld.split(".")[-1] if tld else ""

    # Check port safely (malformed URLs may fail parsed.port)
    has_port = 0
    try:
        if parsed.port is not None:
            has_port = 1
    except ValueError:
        has_port = 1

    keyword_matches = _KEYWORD_TRIE.find_matches(lexical_url)
    non_domain_text = f"{subdomains} {path} {query}"
    impersonated_brands = [
        brand for brand in _BRAND_TRIE.find_matches(non_domain_text) if brand != reg_label
    ]

    typosquat_match = ""
    if reg_label and reg_label not in TARGET_BRANDS and not has_ip:
        for brand in TARGET_BRANDS:
            if abs(len(reg_label) - len(brand)) <= 1 and min_edit_distance(reg_label, brand) == 1:
                typosquat_match = brand
                break

    features: dict[str, Any] = {
        "url_length": len(lexical_url),
        "hostname_length": len(hostname),
        "path_length": len(path),
        "query_length": len(query),
        "tld_length": len(tld_leaf),
        "dot_count": char_stats["dots"],
        "hyphen_count": char_stats["hyphens"],
        "underscore_count": char_stats["underscores"],
        "slash_count": char_stats["slashes"],
        "question_count": char_stats["questions"],
        "equal_count": char_stats["equals"],
        "at_symbol_count": char_stats["at_symbols"],
        "ampersand_count": char_stats["ampersands"],
        "percent_count": char_stats["percents"],
        "special_char_count": char_stats["special_chars"],
        "special_char_ratio": round(char_stats["special_chars"] / url_len, 4),
        "digit_count": char_stats["digits"],
        "digit_ratio": round(char_stats["digits"] / url_len, 4),
        "max_digit_run": char_stats["max_digit_run"],
        "uppercase_count": char_stats["uppercase"],
        "has_ip_address": has_ip,
        "uses_https": int(parsed.scheme.lower() == "https"),
        "has_port": has_port,
        "subdomain_count": subdomain_count,
        "prefix_suffix_hyphen": int("-" in reg_label),
        "is_shortened_url": int(hostname in URL_SHORTENERS),
        "suspicious_tld": int(tld_leaf in SUSPICIOUS_TLDS),
        "has_punycode": int("xn--" in hostname),
        "url_entropy": round(shannon_entropy(lexical_url), 4),
        "hostname_entropy": round(shannon_entropy(hostname), 4),
        "suspicious_keyword_count": len(keyword_matches),
        "brand_impersonation": int(len(impersonated_brands) > 0),
        "brand_typosquatting": int(bool(typosquat_match)),
    }

    if include_domain_age:
        features["domain_age_days"] = lookup_domain_age_days(hostname)

    if return_details:
        features["_details"] = {
            "hostname": hostname,
            "registrable_label": reg_label,
            "tld": tld,
            "keyword_matches": keyword_matches,
            "impersonated_brands": impersonated_brands,
            "typosquat_target": typosquat_match,
        }

    return features


def extract_feature_vector(url: str) -> list[float]:
    """Return ordered numeric feature vector matching LEXICAL_FEATURE_NAMES."""
    feats = extract_features(url, include_domain_age=False, return_details=False)
    return [float(feats[name]) for name in LEXICAL_FEATURE_NAMES]


def explain_url_risk(features: dict[str, Any]) -> list[str]:
    """Generate human-readable cybersecurity findings for a URL."""
    reasons: list[str] = []
    details = features.get("_details", {})

    if features["has_ip_address"]:
        reasons.append("Uses raw IP address instead of a domain name (common phishing obfuscation).")
    if features["at_symbol_count"] > 0:
        reasons.append("Contains '@' symbol, which can mask the true destination host in browsers.")
    if not features["uses_https"]:
        reasons.append("Does not use HTTPS encryption.")
    if features["url_length"] > 75:
        reasons.append(f"Unusually long URL ({features['url_length']} characters).")
    if features["subdomain_count"] >= 3:
        reasons.append(f"Excessive subdomain nesting ({features['subdomain_count']} subdomains).")
    if features["prefix_suffix_hyphen"]:
        reasons.append("Domain contains hyphen '-' (frequently used in lookalike domains).")
    if features["suspicious_tld"]:
        reasons.append(f"Uses high-risk TLD '.{details.get('tld', '')}'.")
    if features["has_punycode"]:
        reasons.append("Contains Punycode ('xn--'), indicating possible IDN homograph attack.")
    if features["is_shortened_url"]:
        reasons.append("Uses a URL shortener that hides the final destination.")
    if features["suspicious_keyword_count"] > 0:
        matched = ", ".join(details.get("keyword_matches", []))
        reasons.append(f"Contains phishing-associated keywords: {matched}.")
    if features["brand_impersonation"]:
        brands = ", ".join(details.get("impersonated_brands", []))
        reasons.append(f"Brand name ({brands}) appears in subdomain/path rather than main domain.")
    if features["brand_typosquatting"]:
        target = details.get("typosquat_target", "known brand")
        reasons.append(f"Main domain looks like a 1-character typo of '{target}'.")
    if features["url_entropy"] > 4.3:
        reasons.append(f"High string entropy ({features['url_entropy']}), suggesting random/obfuscated tokens.")

    domain_age = features.get("domain_age_days")
    if isinstance(domain_age, int) and domain_age >= 0:
        if domain_age < 90:
            reasons.append(f"Newly registered domain ({domain_age} days old — high phishing risk).")
        elif domain_age > 365:
            reasons.append(f"Established domain age ({domain_age} days / ~{domain_age // 365} years).")

    if not reasons:
        reasons.append("No strong lexical phishing indicators detected.")
    return reasons
