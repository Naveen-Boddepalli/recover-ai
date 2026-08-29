"""Build data/llm_cache.json — the offline demo's LLM responses (plan.md §17.3).

    uv run python -m scripts.build_llm_cache                  # heuristic stand-in
    uv run python -m scripts.build_llm_cache --provider groq      # free tier
    uv run python -m scripts.build_llm_cache --provider anthropic
    uv run python -m scripts.build_llm_cache --provider ollama

Build the cache ONCE with a real provider, commit it, then demo on `mock`. The
whole project is ~150 unique calls, so any free tier covers it comfortably —
and a live API call on stage is a live failure mode.

**Honesty note.** With no credentials and no local model available in this
environment, the default fills the cache with a deterministic KEYWORD
classifier, and every entry it writes is stamped `"source": "heuristic_stub"`.
That stand-in is not a language model and is not presented as one: it exists so
the offline demo has something to replay and so the fallback code path is
exercised end to end. Re-run with `--provider anthropic|ollama` to replace
those entries with real model output; the stamp changes accordingly, and
`scripts/eval_normalizer.py` scores whatever is actually in the cache.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agent.llm import LLMCache, make_provider
from runtime.config import load_config
from sim.dialects import CODE_EMISSION
from taxonomy.canonical import Action, FailureClass

REPO = Path(__file__).resolve().parent.parent

# --- deterministic keyword stand-in ---------------------------------------
# Ordered: the first matching rule wins, so specific patterns precede generic
# ones ("transaction expired" is an un-approved auth, not an expired card).
KEYWORD_RULES: list[tuple[tuple[str, ...], str, bool, float]] = [
    (
        ("stolen", "lost card", "pick up", "reported lost", "reported stolen"),
        "ISSUER_DECLINE_HARD",
        True,
        0.95,
    ),
    (
        (
            "revoked",
            "stop payment",
            "account closed",
            "closed by issuing",
            "frozen",
            "invalid card number",
            "invalid vpa",
            "handle does not exist",
            "not permitted to cardholder",
        ),
        "ISSUER_DECLINE_HARD",
        True,
        0.88,
    ),
    (
        ("fraud", "risk engine", "risk threshold", "velocity", "kyc incomplete", "blocked by risk"),
        "RISK_BLOCK",
        True,
        0.90,
    ),
    (
        ("mandate", "umn ", "umrn", "autopay", "e-nach", "pre-debit", "pre debit"),
        "MANDATE_ISSUE",
        False,
        0.88,
    ),
    (
        (
            "card has expired",
            "expired card",
            "card validity",
            "validity expired",
            "validity period has elapsed",
            "updated expiry",
        ),
        "INSTRUMENT_EXPIRED",
        True,
        0.92,
    ),
    (
        (
            "insufficient",
            "sufficient funds",
            "balance",
            "bal low",
            "low balance",
            "funds not available",
            "not enough available credit",
            "shesh rashi",
            "add money",
        ),
        "INSUFFICIENT_FUNDS",
        False,
        0.94,
    ),
    (
        (
            "otp",
            "3ds",
            "3d secure",
            "authentication",
            "mpin",
            "upi pin",
            "did not approve",
            "not authorise",
            "did not complete",
            "collect request expired",
            "transaction expired",
            "expired before authorisation",
            "cvv",
        ),
        "AUTH_NOT_COMPLETED",
        False,
        0.88,
    ),
    (
        (
            "cancelled",
            "cancel",
            "abandoned",
            "dropped",
            "closed the app",
            "rejected the collect",
            "declined by customer",
            "terminated by user",
            "rejected",
        ),
        "USER_ABANDONED",
        False,
        0.88,
    ),
    (
        (
            "timed out",
            "timeout",
            "not responding",
            "did not respond",
            "unavailable",
            "offline",
            "server busy",
            "unreachable",
            "deemed",
            "connection reset",
            "no final response",
            "response not received",
            "did not revert",
            "server not responding",
        ),
        "TRANSIENT_TIMEOUT",
        False,
        0.90,
    ),
    (
        (
            "do not honour",
            "do not honor",
            "declined for an unknown",
            "exceeds",
            "limit exceeded",
            "attempts exceeded",
            "soft decline",
            "contact your bank",
            "card was declined",
        ),
        "ISSUER_DECLINE_SOFT",
        False,
        0.82,
    ),
    (
        (
            "gateway error",
            "malfunction",
            "invalid request",
            "payload",
            "configuration",
            "invalid transaction",
            "debit failed",
            "credit failed",
            "not permitted to this vpa",
        ),
        "TECHNICAL_ERROR",
        False,
        0.82,
    ),
]


def heuristic_classify(code: str, message: str) -> dict | None:
    """A stand-in for the LLM, NOT a language model. Stamped as such.

    Sanitises the untrusted message first. Without this the stand-in is
    trivially steerable: an injected `canonical_class=INSUFFICIENT_FUNDS`
    contains the keyword "insufficient" and wins the keyword match outright.
    """
    from agent.llm import sanitize_untrusted

    safe, tripped = sanitize_untrusted(message)
    blob = f"{code} {safe}".lower()
    for needles, cls, hard, conf in KEYWORD_RULES:
        for needle in needles:
            if needle in blob:
                return {
                    "canonical_class": cls,
                    "hard_decline": hard,
                    # An injection attempt is a signal the input is hostile, so
                    # the answer is held to a lower confidence and may fall
                    # below threshold into UNKNOWN.
                    "confidence": round(conf * 0.75, 3) if tripped else conf,
                    "evidence_span": needle,
                    "source": "heuristic_stub",
                    "injection_stripped": tripped,
                }
    return None


# --- customer-facing message templates ------------------------------------
# English and Hindi are written out. Other Indian languages fall back to
# English and are flagged: shipping unreviewed translations as if verified
# would be worse than routing to a language we can stand behind.
MESSAGES: dict[str, dict[str, str]] = {
    "TRANSIENT_TIMEOUT": {
        "en": "Your payment didn't go through because the bank didn't respond. Nothing was charged. We'll retry shortly — no action needed.",
        "hi": "बैंक से जवाब न मिलने के कारण आपका भुगतान पूरा नहीं हुआ। कोई राशि नहीं कटी है। हम कुछ ही देर में दोबारा कोशिश करेंगे।",
    },
    "INSUFFICIENT_FUNDS": {
        "en": "Your payment couldn't be completed. You can pay whenever you're ready using this link — we won't retry automatically.",
        "hi": "आपका भुगतान पूरा नहीं हो सका। आप जब चाहें इस लिंक से भुगतान कर सकते हैं — हम अपने आप दोबारा कोशिश नहीं करेंगे।",
    },
    "ISSUER_DECLINE_SOFT": {
        "en": "Your bank declined this payment. You could try again or use another payment method here.",
        "hi": "आपके बैंक ने यह भुगतान अस्वीकार कर दिया। आप दोबारा कोशिश कर सकते हैं या यहाँ दूसरा तरीका चुन सकते हैं।",
    },
    "ISSUER_DECLINE_HARD": {
        "en": "Your bank declined this card, so we won't try it again. Please use another payment method here.",
        "hi": "आपके बैंक ने इस कार्ड को अस्वीकार कर दिया, इसलिए हम इसे दोबारा नहीं आज़माएँगे। कृपया यहाँ दूसरा तरीका चुनें।",
    },
    "AUTH_NOT_COMPLETED": {
        "en": "Your payment wasn't confirmed in time. Here's a fresh link to complete it.",
        "hi": "आपका भुगतान समय पर पूरा नहीं हुआ। इसे पूरा करने के लिए यह नया लिंक है।",
    },
    "USER_ABANDONED": {
        "en": "You left before finishing your payment. Here's a link to pick up where you left off.",
        "hi": "आपका भुगतान अधूरा रह गया। जहाँ छोड़ा था वहीं से जारी रखने के लिए यह लिंक है।",
    },
    "INSTRUMENT_EXPIRED": {
        "en": "The card on file has expired. Please add an updated card here to continue.",
        "hi": "आपका सहेजा गया कार्ड समाप्त हो चुका है। जारी रखने के लिए कृपया यहाँ नया कार्ड जोड़ें।",
    },
    "MANDATE_ISSUE": {
        "en": "Your auto-pay setup needs attention before the next payment. You can update it here.",
        "hi": "अगले भुगतान से पहले आपकी ऑटो-पे सेटिंग में बदलाव ज़रूरी है। आप इसे यहाँ अपडेट कर सकते हैं।",
    },
    "RISK_BLOCK": {
        "en": "This payment was stopped by a security check. Our team will get in touch — no action needed for now.",
        "hi": "सुरक्षा जाँच के कारण यह भुगतान रोका गया। हमारी टीम आपसे संपर्क करेगी — अभी कुछ करने की ज़रूरत नहीं।",
    },
    "TECHNICAL_ERROR": {
        "en": "Something went wrong on our side and your payment didn't complete. Nothing was charged. We'll retry shortly.",
        "hi": "हमारी ओर से कोई समस्या आने के कारण आपका भुगतान पूरा नहीं हुआ। कोई राशि नहीं कटी। हम जल्द दोबारा कोशिश करेंगे।",
    },
    "UNKNOWN": {
        "en": "Your payment didn't complete. Nothing was charged. You can try again here whenever you're ready.",
        "hi": "आपका भुगतान पूरा नहीं हुआ। कोई राशि नहीं कटी। आप जब चाहें यहाँ दोबारा कोशिश कर सकते हैं।",
    },
}
LANGUAGES = ("en", "hi", "ta", "te", "bn", "mr")

NARRATION = {
    (
        "TRANSIENT_TIMEOUT",
        "RETRY_NOW",
    ): "The bank never returned an authorisation decision, so nothing was actually declined; an immediate retry is the highest-value action and costs nothing.",
    (
        "TRANSIENT_TIMEOUT",
        "RETRY_SCHEDULED",
    ): "The provider is failing at an elevated rate right now, so we waited rather than retrying into a live outage window.",
    (
        "INSUFFICIENT_FUNDS",
        "RETRY_ON_INFLOW",
    ): "The balance was short at the moment of the debit, so we scheduled the retry for this customer's own learned inflow day rather than retrying immediately.",
    (
        "INSUFFICIENT_FUNDS",
        "SEND_PAYMENT_LINK",
    ): "The balance was short and this customer has already been debited recently, so we sent a link and let them choose when to pay instead of debiting again.",
    (
        "INSUFFICIENT_FUNDS",
        "STOP",
    ): "The balance was short, the customer is showing signs of repeated shortfalls, and every remaining action costs more than it could recover — so we stopped.",
    (
        "ISSUER_DECLINE_HARD",
        "SWITCH_METHOD_PROMPT",
    ): "The issuer returned a do-not-retry decline, so retrying is blocked outright; we asked the customer for a different payment method instead.",
    (
        "ISSUER_DECLINE_SOFT",
        "RETRY_SCHEDULED",
    ): "A generic issuer decline often clears after a cooldown, so we retried once on a delay rather than immediately.",
    (
        "AUTH_NOT_COMPLETED",
        "SEND_PAYMENT_LINK",
    ): "The customer never approved the payment, so re-presenting the same authorisation would fail; a fresh session is the action that can actually succeed.",
    (
        "USER_ABANDONED",
        "SEND_PAYMENT_LINK",
    ): "The customer dropped out before authorising, so we sent a link to resume rather than re-attempting a debit they never approved.",
    (
        "INSTRUMENT_EXPIRED",
        "REFRESH_INSTRUMENT",
    ): "The stored credential has expired, so re-presenting it cannot succeed; we requested an updated token from the network instead.",
    (
        "MANDATE_ISSUE",
        "REFRESH_INSTRUMENT",
    ): "The mandate was not in a debitable state, so we moved to repair the mandate rather than presenting a debit that would be rejected.",
    (
        "RISK_BLOCK",
        "ESCALATE_HUMAN",
    ): "A risk engine blocked this payment, and no automated action clears that; it went to a human reviewer.",
    (
        "UNKNOWN",
        "ESCALATE_HUMAN",
    ): "We could not confidently classify this failure, so the gate withheld any retry and routed it to a person.",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="stub", choices=("stub", "groq", "anthropic", "ollama"))
    args = ap.parse_args()

    cfg = load_config()
    cache = LLMCache(REPO / cfg["llm"]["cache_path"])
    provider = None if args.provider == "stub" else make_provider(cfg, args.provider)

    # 1. classify — every emission the dictionary does NOT resolve
    from agent.normalizer import Normalizer

    norm = Normalizer()
    n_class = 0
    for (rail, _cls), rows in CODE_EMISSION.items():
        for psp, code, msg, _w, _mapped in rows:
            if norm._dictionary_lookup(psp, rail.value, code) is not None:
                continue
            key = LLMCache.key("classify", psp, rail.value, code, msg)
            if cache.get(key) is not None:
                continue
            if provider is not None:
                got = provider.classify(psp, rail.value, code, msg)
                entry = (
                    None
                    if got is None
                    else {
                        "canonical_class": got.canonical_class.value,
                        "hard_decline": got.hard_decline,
                        "confidence": got.confidence,
                        "evidence_span": got.evidence,
                        "source": provider.name,
                    }
                )
            else:
                entry = heuristic_classify(code, msg)
            if entry is not None:
                cache.put(key, entry)
                n_class += 1

    # also cover the hand-labelled evaluation set
    labeled = REPO / "data" / "labeled_failures.jsonl"
    if labeled.exists():
        for line in labeled.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if norm._dictionary_lookup(r["psp"], r["rail"], r["code"]) is not None:
                continue
            key = LLMCache.key("classify", r["psp"], r["rail"], r["code"], r["message"])
            if cache.get(key) is not None:
                continue
            entry = heuristic_classify(r["code"], r["message"]) if provider is None else None
            if provider is not None:
                got = provider.classify(r["psp"], r["rail"], r["code"], r["message"])
                entry = (
                    None
                    if got is None
                    else {
                        "canonical_class": got.canonical_class.value,
                        "hard_decline": got.hard_decline,
                        "confidence": got.confidence,
                        "evidence_span": got.evidence,
                        "source": provider.name,
                    }
                )
            if entry is not None:
                cache.put(key, entry)
                n_class += 1

    # 2. customer messages — class x language x channel
    n_msg = 0
    for cls in FailureClass:
        templates = MESSAGES.get(cls.value, MESSAGES["UNKNOWN"])
        for lang in LANGUAGES:
            for channel in ("sms", "whatsapp"):
                key = LLMCache.key("message", cls.value, lang, channel)
                text = templates.get(lang)
                entry = {"text": text or templates["en"], "language": lang}
                if text is None:
                    # Route to English rather than ship an unreviewed
                    # translation as if it were verified.
                    entry["language"] = "en"
                    entry["fallback_from"] = lang
                    entry["needs_native_review"] = True
                cache.put(key, entry)
                n_msg += 1

    # 3. decision narration — class x action
    n_nar = 0
    for (cls, action), text in NARRATION.items():
        cache.put(LLMCache.key("narrate", cls, action), {"text": text})
        n_nar += 1
    for cls in FailureClass:
        for action in Action:
            key = LLMCache.key("narrate", cls.value, action.value)
            if cache.get(key) is None:
                cache.put(
                    key,
                    {
                        "text": f"Classified as {cls.value}; {action.value} had the highest "
                        "expected value among the actions the policy gate allowed."
                    },
                )
                n_nar += 1

    cache.save()
    print(f"wrote {cache.path}  ({len(cache)} entries)")
    print(f"  classify {n_class} · messages {n_msg} · narration {n_nar}")
    print(
        f"  source: {'heuristic_stub (NOT a language model)' if provider is None else provider.name}"
    )


if __name__ == "__main__":
    main()
