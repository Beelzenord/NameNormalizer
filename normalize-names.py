"""
Company / office name normalizer.

Turns SHOUTING names into Title Case while protecting two kinds of tokens:

  1. Organisation-form suffixes (a fixed, known set in Norway): AS, ASA, ANS,
     DA, BA, KS, NUF, SE, IKS, ... -> always kept UPPERCASE.
  2. Business acronyms (IBM, DNB, NRK, ...): kept UPPERCASE. These cannot be
     detected by rules alone, so we use a hybrid:
        a maintained whitelist  ->  an optional AI classification pass
        (one batched call for the whole dataset)  ->  cached.

Norwegian connector words (og, i, av, ...) are lowercased when they are not the
first word.

Safety rule: a name is only transformed when ALL of its cased letters are
uppercase. If a name already contains any lowercase letter it is assumed to be
intentionally cased and is left untouched.

Every AI-classified token and every changed name is recorded so you can review
the decisions and grow the whitelist over time.

Usage as a module:
    from normalize_names import NameNormalizer
    nn = NameNormalizer(use_ai=True)          # reads ANTHROPIC_API_KEY
    nn.prepare(list_of_all_names)             # one batched AI call here
    clean = nn.normalize("NORDLYS SHIPPING AS")   # -> "Nordlys Shipping AS"
    nn.review_log                             # list of decisions for review
"""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass, field

import requests


# ---------------------------------------------------------------------------
# Known org-form suffixes (closed set). Always uppercase.
# ---------------------------------------------------------------------------
ORG_SUFFIXES = {
    "AS", "ASA", "ANS", "DA", "BA", "SA", "KS", "NUF", "SE", "BL",
    "FKF", "IKS", "KF", "RHF", "HF", "SF", "BBL", "L",
}

# Seed whitelist of well-known acronyms/initialisms kept uppercase.
# Grow this from the review log over time.
DEFAULT_WHITELIST = {
    "IBM", "DNB", "NRK", "KLP", "NHO", "LO", "ABB", "BMW", "KPMG",
    "SAS", "TINE", "REMA", "NSB", "SATS", "DNV", "GIEK", "SSB",
}

# Norwegian connector / function words: lowercase unless they are the first word.
SMALL_WORDS = {
    "og", "i", "på", "av", "for", "til", "med", "mot", "ved",
    "en", "et", "ei", "den", "det", "de", "som", "eller", "the", "of", "and",
}

# A "word" token = letters (incl. Norwegian), digits, apostrophes.
_TOKEN_RE = re.compile(r"[A-Za-zÆØÅæøå0-9''']+|[^A-Za-zÆØÅæøå0-9''']+")
_HAS_LOWER_RE = re.compile(r"[a-zæøå]")
_IS_ALPHA_UPPER_RE = re.compile(r"^[A-ZÆØÅ]{2,}$")


def name_is_all_caps(name: str) -> bool:
    """True if the name has cased letters and none of them are lowercase."""
    if not name:
        return False
    has_letter = re.search(r"[A-Za-zÆØÅæøå]", name)
    if not has_letter:
        return False
    return _HAS_LOWER_RE.search(name) is None


def titlecase_token(tok: str) -> str:
    """Capitalize first letter, lowercase the rest (Norwegian-safe)."""
    if not tok:
        return tok
    return tok[0].upper() + tok[1:].lower()


def _load_dotenv() -> None:
    """Populate os.environ from a .env file (simple KEY=VALUE lines) without
    overriding variables that are already set. Dependency-free; looks next to
    this module first, then in the current working directory. Silently no-ops
    if no .env is found."""
    here = os.path.dirname(os.path.abspath(__file__))
    for path in (os.path.join(here, ".env"), os.path.join(os.getcwd(), ".env")):
        if not os.path.isfile(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, _, val = line.partition("=")
                    key = key.strip()
                    val = val.strip().strip('"').strip("'")
                    # Treat a missing OR empty/whitespace env var as unset, so a
                    # real value in .env wins over an exported but blank var.
                    if key and not os.environ.get(key, "").strip():
                        os.environ[key] = val
        except OSError:
            continue


@dataclass
class NameNormalizer:
    use_ai: bool = False
    api_key: str = ""
    whitelist: set = field(default_factory=lambda: set(DEFAULT_WHITELIST))
    acronym_cache: dict = field(default_factory=dict)   # TOKEN(upper) -> bool is_acronym
    review_log: list = field(default_factory=list)
    model: str = "claude-sonnet-4-5"

    def __post_init__(self):
        if self.use_ai and not self.api_key:
            _load_dotenv()
            self.api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
            if not self.api_key:
                print(
                    "[NameNormalizer] use_ai=True but no ANTHROPIC_API_KEY found "
                    "in the environment or a .env file; AI classification will be "
                    "skipped and unknown all-caps tokens will be title-cased.",
                    file=sys.stderr,
                )

    # ------------------------------------------------------------------ #
    # Step 1: scan all names, find unknown all-caps tokens, classify once #
    # ------------------------------------------------------------------ #
    def prepare(self, names) -> None:
        """Collect unknown all-caps tokens across all names and classify them
        in a single batched AI call (if use_ai). Populates acronym_cache."""
        unknown = set()
        for name in names:
            if not isinstance(name, str) or not name_is_all_caps(name):
                continue
            for tok in _TOKEN_RE.findall(name):
                core = tok.strip()
                if not _IS_ALPHA_UPPER_RE.match(core):
                    continue
                # Connector words (og, av, for, ...) are handled deterministically
                # in normalize(). Never send them to the AI: it classifies them as
                # ordinary words, which would title-case them ("Og") and defeat the
                # lowercase rule.
                if core.lower() in SMALL_WORDS:
                    continue
                up = core.upper()
                if up in ORG_SUFFIXES or up in self.whitelist or up in self.acronym_cache:
                    continue
                unknown.add(up)

        if not unknown:
            return

        if not (self.use_ai and self.api_key):
            # No AI available: leave them out of the cache. normalize() will
            # title-case them and log each as "unresolved" for manual review.
            if self.use_ai and not self.api_key:
                self.review_log.append({
                    "token": "(AI batch)",
                    "decision": "ai_skipped",
                    "note": "no ANTHROPIC_API_KEY; unknown tokens title-cased",
                })
            return

        classified = self._ai_classify(sorted(unknown))
        for tok, is_acro in classified.items():
            self.acronym_cache[tok.upper()] = is_acro

    def _ai_classify(self, tokens) -> dict:
        """One batched Anthropic call. Returns {TOKEN: is_acronym(bool)}."""
        prompt = (
            "You are classifying tokens extracted from Norwegian company / office "
            "names that were written in ALL CAPS. For each token decide whether it "
            "is an ACRONYM/initialism that must stay uppercase (e.g. IBM, DNB, NRK) "
            "or an ORDINARY WORD that should be title-cased (e.g. SHIPPING -> "
            "Shipping, INDUSTRI -> Industri).\n"
            "Treat brand names that are conventionally written uppercase as acronyms.\n"
            "Respond with ONLY a JSON object mapping each token to true (acronym, "
            "keep uppercase) or false (ordinary word). No prose, no code fences.\n\n"
            f"Tokens: {json.dumps(tokens, ensure_ascii=False)}"
        )
        try:
            r = requests.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": self.api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": self.model,
                    "max_tokens": 1024,
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=30,
            )
            r.raise_for_status()
            data = r.json()
            text = "".join(
                b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"
            ).strip()
            text = re.sub(r"^```(?:json)?|```$", "", text.strip()).strip()
            result = json.loads(text)
            return {str(k): bool(v) for k, v in result.items()}
        except Exception as e:
            self.review_log.append({
                "token": "(AI batch)",
                "decision": "ai_error",
                "note": str(e),
            })
            return {}

    # ------------------------------------------------------------------ #
    # Step 2: normalize a single name                                    #
    # ------------------------------------------------------------------ #
    def normalize(self, name: str):
        """Return (normalized_name, status). status in
        {'changed', 'unchanged', 'skipped_mixed_case', 'empty'}."""
        if not isinstance(name, str) or not name.strip():
            return name, "empty"

        if not name_is_all_caps(name):
            return name, "skipped_mixed_case"

        out_parts = []
        word_index = 0
        for tok in _TOKEN_RE.findall(name):
            if not re.match(r"[A-Za-zÆØÅæøå0-9'''']+", tok):
                out_parts.append(tok)         # separator: keep as-is
                continue

            up = tok.upper()
            is_first = (word_index == 0)
            word_index += 1

            # 1. org-form suffix -> uppercase
            if up in ORG_SUFFIXES:
                out_parts.append(up)
                continue
            # 2. whitelist -> uppercase
            if up in self.whitelist:
                out_parts.append(up)
                continue
            # 3. AI-cached acronym -> uppercase ; cached word -> titlecase
            if up in self.acronym_cache:
                if self.acronym_cache[up]:
                    out_parts.append(up)
                else:
                    out_parts.append(titlecase_token(tok))
                continue
            # 4. small connector word (not first) -> lowercase
            if (not is_first) and tok.lower() in SMALL_WORDS:
                out_parts.append(tok.lower())
                continue
            # 5. pure digits -> leave
            if tok.isdigit():
                out_parts.append(tok)
                continue
            # 6. unresolved all-caps alpha token with no AI verdict -> titlecase + log
            if _IS_ALPHA_UPPER_RE.match(up) and up not in self.acronym_cache:
                self.review_log.append({
                    "token": up,
                    "decision": "titlecased_unresolved",
                    "note": "no whitelist/AI verdict; assumed ordinary word",
                    "in_name": name,
                })
            out_parts.append(titlecase_token(tok))

        result = "".join(out_parts)
        # collapse accidental double spaces
        result = re.sub(r"[ \t]{2,}", " ", result).strip()
        status = "changed" if result != name else "unchanged"
        if status == "changed":
            self.review_log.append({
                "token": "(whole name)",
                "decision": "changed",
                "from": name,
                "to": result,
            })
        return result, status
