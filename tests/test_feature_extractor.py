"""Unit tests for DSA string utilities and phishing URL feature extraction."""

from src.dsa_utils import (
    KeywordTrie,
    is_ip_address,
    min_edit_distance,
    shannon_entropy,
    single_pass_char_stats,
)
from src.feature_extractor import (
    LEXICAL_FEATURE_NAMES,
    explain_url_risk,
    extract_feature_vector,
    extract_features,
)


def test_keyword_trie_matches_concatenated_keywords() -> None:
    trie = KeywordTrie(["login", "paypal", "verify", "secure"])
    matches = trie.find_matches("http://paypallogin-secure.tk/verify-account")
    assert matches == ["login", "paypal", "secure", "verify"]


def test_single_pass_char_stats() -> None:
    stats = single_pass_char_stats("https://sub.example-123.com/a_b?x=1&y=2@z%20")
    assert stats["dots"] == 2
    assert stats["hyphens"] == 1
    assert stats["underscores"] == 1
    assert stats["slashes"] == 3
    assert stats["questions"] == 1
    assert stats["equals"] == 2
    assert stats["at_symbols"] == 1
    assert stats["ampersands"] == 1
    assert stats["percents"] == 1
    assert stats["max_digit_run"] == 3


def test_shannon_entropy() -> None:
    assert shannon_entropy("") == 0.0
    assert shannon_entropy("aaaa") == 0.0
    assert shannon_entropy("ab") == 1.0
    assert shannon_entropy("x9k2m8q1z4") > shannon_entropy("google.com")


def test_is_ip_address() -> None:
    assert is_ip_address("192.168.1.1") is True
    assert is_ip_address("10.0.0.255") is True
    assert is_ip_address("0x7f000001") is True
    assert is_ip_address("2130706433") is True
    assert is_ip_address("[2001:db8::1]") is True
    assert is_ip_address("999.168.1.1") is False
    assert is_ip_address("www.google.com") is False


def test_min_edit_distance() -> None:
    assert min_edit_distance("paypal", "paypal") == 0
    assert min_edit_distance("paypal", "paypa1") == 1
    assert min_edit_distance("google", "gogle") == 1
    assert min_edit_distance("amazon", "google") > 1


def test_extract_features_phishing_vs_safe() -> None:
    phishing_url = "http://192.168.0.10/paypal/login/verify.php?user=test@evil"
    safe_url = "https://www.google.com/search?q=cybersecurity"

    phish_feats = extract_features(phishing_url, return_details=True)
    safe_feats = extract_features(safe_url, return_details=True)

    assert phish_feats["has_ip_address"] == 1
    assert phish_feats["uses_https"] == 0
    assert phish_feats["at_symbol_count"] == 1
    assert phish_feats["brand_impersonation"] == 1
    assert phish_feats["suspicious_keyword_count"] >= 2

    assert safe_feats["has_ip_address"] == 0
    assert safe_feats["uses_https"] == 1
    assert safe_feats["brand_impersonation"] == 0

    vec = extract_feature_vector(phishing_url)
    assert len(vec) == len(LEXICAL_FEATURE_NAMES)


def test_typosquatting_detection() -> None:
    feats = extract_features("http://paypa1-secure.tk/login", return_details=True)
    assert feats["prefix_suffix_hyphen"] == 1
    assert feats["suspicious_tld"] == 1
    assert feats["suspicious_keyword_count"] >= 2

    typo_feats = extract_features("http://paypa1.com/signin", return_details=True)
    assert typo_feats["brand_typosquatting"] == 1
    reasons = explain_url_risk(typo_feats)
    assert any("typo" in r.lower() for r in reasons)


def test_scheme_agnostic_lexical_features() -> None:
    f_https = extract_features("https://docs.python.org/3/library/urllib.parse.html")
    f_bare = extract_features("docs.python.org/3/library/urllib.parse.html")
    assert f_https["uses_https"] == 1
    assert f_bare["uses_https"] == 0
    for key in LEXICAL_FEATURE_NAMES:
        assert f_https[key] == f_bare[key]
