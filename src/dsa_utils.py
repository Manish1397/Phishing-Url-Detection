"""DSA I (Strings) utilities for URL lexical and security analysis.

Implements:
- KeywordTrie: Prefix tree (Trie) for multi-pattern substring matching.
- single_pass_char_stats: O(n) single-pass string scanner for character counts.
- shannon_entropy: O(n) frequency-map entropy calculation for obfuscation detection.
- is_ip_address: String-based parser for IPv4, integer/hex IP, and IPv6 hostnames.
- min_edit_distance: Dynamic programming Levenshtein distance for brand typosquatting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class TrieNode:
    """Single node in a character-level prefix tree."""

    children: dict[str, "TrieNode"] = field(default_factory=dict)
    is_end: bool = False
    word: str = ""


class KeywordTrie:
    """Prefix tree (Trie) for multi-pattern keyword matching in URLs.

    Insertion takes O(m) per keyword of length m.
    Scanning a URL of length n takes O(n * L_max) worst-case, where L_max
    is the length of the longest keyword in the Trie.
    """

    def __init__(self, words: list[str] | None = None) -> None:
        self.root = TrieNode()
        if words:
            for word in words:
                self.insert(word)

    def insert(self, word: str) -> None:
        node = self.root
        for ch in word.lower():
            if ch not in node.children:
                node.children[ch] = TrieNode()
            node = node.children[ch]
        node.is_end = True
        node.word = word.lower()

    def find_matches(self, text: str) -> list[str]:
        """Return unique keywords present as substrings in text."""
        lowered = text.lower()
        found: set[str] = set()
        n = len(lowered)

        for start in range(n):
            node = self.root
            idx = start
            while idx < n and lowered[idx] in node.children:
                node = node.children[lowered[idx]]
                if node.is_end:
                    found.add(node.word)
                idx += 1

        return sorted(found)


def single_pass_char_stats(url: str) -> dict[str, int]:
    """Compute character frequencies and longest digit run in a single O(n) pass."""
    stats = {
        "dots": 0,
        "hyphens": 0,
        "underscores": 0,
        "slashes": 0,
        "questions": 0,
        "equals": 0,
        "at_symbols": 0,
        "ampersands": 0,
        "percents": 0,
        "tildes": 0,
        "digits": 0,
        "letters": 0,
        "uppercase": 0,
        "special_chars": 0,
        "max_digit_run": 0,
    }

    current_digit_run = 0
    for ch in url:
        if ch == ".":
            stats["dots"] += 1
            stats["special_chars"] += 1
            current_digit_run = 0
        elif ch == "-":
            stats["hyphens"] += 1
            stats["special_chars"] += 1
            current_digit_run = 0
        elif ch == "_":
            stats["underscores"] += 1
            stats["special_chars"] += 1
            current_digit_run = 0
        elif ch == "/":
            stats["slashes"] += 1
            stats["special_chars"] += 1
            current_digit_run = 0
        elif ch == "?":
            stats["questions"] += 1
            stats["special_chars"] += 1
            current_digit_run = 0
        elif ch == "=":
            stats["equals"] += 1
            stats["special_chars"] += 1
            current_digit_run = 0
        elif ch == "@":
            stats["at_symbols"] += 1
            stats["special_chars"] += 1
            current_digit_run = 0
        elif ch == "&":
            stats["ampersands"] += 1
            stats["special_chars"] += 1
            current_digit_run = 0
        elif ch == "%":
            stats["percents"] += 1
            stats["special_chars"] += 1
            current_digit_run = 0
        elif ch == "~":
            stats["tildes"] += 1
            stats["special_chars"] += 1
            current_digit_run = 0
        elif "0" <= ch <= "9":
            stats["digits"] += 1
            current_digit_run += 1
            if current_digit_run > stats["max_digit_run"]:
                stats["max_digit_run"] = current_digit_run
        elif ch.isalpha():
            stats["letters"] += 1
            if ch.isupper():
                stats["uppercase"] += 1
            current_digit_run = 0
        else:
            stats["special_chars"] += 1
            current_digit_run = 0

    return stats


def shannon_entropy(text: str) -> float:
    """Compute Shannon entropy H(X) = -sum(p * log2(p)) over characters in O(n)."""
    if not text:
        return 0.0

    freq: dict[str, int] = {}
    for ch in text:
        freq[ch] = freq.get(ch, 0) + 1

    length = len(text)
    entropy = 0.0
    for count in freq.values():
        p = count / length
        entropy -= p * math.log2(p)
    return entropy


def _is_valid_ipv4_dotted(host: str) -> bool:
    parts = host.split(".")
    if len(parts) != 4:
        return False
    for part in parts:
        if not part or not part.isdigit():
            return False
        if len(part) > 1 and part[0] == "0":
            # Leading zero octet can also be octal IP obfuscation; treat numeric octets <= 255 as IP
            pass
        value = int(part)
        if value < 0 or value > 255:
            return False
    return True


def _is_hex_octet(part: str) -> bool:
    if part.lower().startswith("0x") and len(part) > 2:
        hex_digits = part[2:]
        if all(c in "0123456789abcdefABCDEF" for c in hex_digits):
            return 0 <= int(part, 16) <= 255
    return False


def _is_hex_or_int_ip(host: str) -> bool:
    if host.isdigit():
        value = int(host)
        return 0 <= value <= 0xFFFFFFFF
    if host.lower().startswith("0x") and len(host) > 2:
        hex_digits = host[2:]
        if all(c in "0123456789abcdefABCDEF" for c in hex_digits):
            return 0 <= int(host, 16) <= 0xFFFFFFFF
    return False


def is_ip_address(hostname: str) -> bool:
    """Detect IPv4 dotted-decimal, hex/integer IP, or bracketed IPv6 in a hostname."""
    if not hostname:
        return False

    cleaned = hostname.strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        inner = cleaned[1:-1]
        return ":" in inner and all(c in "0123456789abcdefABCDEF:." for c in inner)

    if ":" in cleaned and all(c in "0123456789abcdefABCDEF:" for c in cleaned):
        return True

    if _is_valid_ipv4_dotted(cleaned):
        return True

    # Check hex-encoded dotted IPv4 like 0x7f.0x0.0x0.0x1
    parts = cleaned.split(".")
    if len(parts) == 4 and all(_is_hex_octet(p) or (p.isdigit() and 0 <= int(p) <= 255) for p in parts):
        return True

    return _is_hex_or_int_ip(cleaned)


def min_edit_distance(a: str, b: str) -> int:
    """Compute Levenshtein edit distance using O(min(m, n)) space DP."""
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)

    prev = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, start=1):
        curr = [i]
        for j, ch_b in enumerate(b, start=1):
            cost = 0 if ch_a == ch_b else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]
