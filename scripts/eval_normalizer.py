"""Score the normalizer, dictionary and fallback separately (plan.md §12.3).

This is the one place precision / recall / F1 legitimately apply. It reports
the two paths separately because they are different claims: the dictionary is a
lookup and should be near-perfect, while the fallback is doing real work on
strings nothing has seen before.

    uv run python -m scripts.eval_normalizer
    uv run python -m scripts.eval_normalizer --provider stub
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agent.llm import make_provider
from agent.normalizer import Normalizer
from eval.metrics import accuracy, format_prf1_table, macro_f1, prf1
from runtime.config import load_config
from taxonomy.canonical import ClassSource

REPO = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default=None)
    args = ap.parse_args()

    cfg = load_config()
    rows = [
        json.loads(line)
        for line in (REPO / "data" / "labeled_failures.jsonl").read_text().splitlines()
        if line.strip()
    ]

    results = {}
    for label, use_llm in (("dictionary only", False), ("dictionary + fallback", True)):
        provider = make_provider(cfg, args.provider) if use_llm else None
        norm = Normalizer(
            llm=provider, confidence_threshold=float(cfg["llm"]["confidence_threshold"])
        )
        preds = []
        for r in rows:
            c = norm.classify(r["psp"], r["rail"], r["code"], r["message"])
            preds.append((r, c))
        results[label] = (norm, preds, provider)

    print("=" * 78)
    print("NORMALIZER EVALUATION — hand-labelled set")
    print("=" * 78)
    print(
        f"rows: {len(rows)}  (base strings "
        f"{sum(1 for r in rows if not r['variant'])}, "
        f"variants {sum(1 for r in rows if r['variant'])})"
    )
    print(f"outside the dictionary: {sum(1 for r in rows if not r['in_dictionary'])}")

    for label, (norm, preds, provider) in results.items():
        cov = norm.coverage()
        y_true = [r["label"] for r, _ in preds]
        y_pred = [c.canonical_class.value for _, c in preds]
        print(f"\n--- {label} ---")
        print(
            f"  coverage: dictionary {cov['dictionary_coverage']:.1%} · "
            f"llm {cov['llm_fallback_rate']:.1%} · unknown {cov['unknown_rate']:.1%}"
        )
        print(
            f"  overall accuracy {accuracy(y_true, y_pred):.3f} · "
            f"macro-F1 {macro_f1(prf1(y_true, y_pred)):.3f}"
        )

        # The number that actually matters for the fallback: rows the
        # dictionary cannot resolve.
        oo = [(r, c) for r, c in preds if not r["in_dictionary"]]
        if oo:
            yt = [r["label"] for r, _ in oo]
            yp = [c.canonical_class.value for _, c in oo]
            resolved = sum(1 for _, c in oo if c.source is not ClassSource.DEFAULT)
            print(f"  ON OUT-OF-DICTIONARY ROWS (n={len(oo)}):")
            print(f"    resolved at all      {resolved / len(oo):.1%}")
            print(f"    accuracy             {accuracy(yt, yp):.3f}")
            correct_when_resolved = sum(
                1
                for r, c in oo
                if c.source is not ClassSource.DEFAULT and c.canonical_class.value == r["label"]
            )
            if resolved:
                print(f"    precision when it answers  {correct_when_resolved / resolved:.3f}")
        if provider is not None:
            t = provider.totals()
            print(
                f"  provider {provider.name}: {t['calls']} calls, "
                f"{t['cache_hits']} cache hits, actual ₹{t['cost_paise'] / 100:.2f}, "
                f"notional ₹{t['notional_paise'] / 100:.2f} at {provider.model} rates"
            )

    norm, preds, _ = results["dictionary + fallback"]
    y_true = [r["label"] for r, _ in preds]
    y_pred = [c.canonical_class.value for _, c in preds]
    print("\nper-class (dictionary + fallback):")
    print(format_prf1_table(prf1(y_true, y_pred)))

    print("\nremaining errors:")
    seen = set()
    for r, c in preds:
        if c.canonical_class.value != r["label"]:
            k = (r["code"], r["label"], c.canonical_class.value)
            if k in seen:
                continue
            seen.add(k)
            print(
                f"  {r['psp']:<9}{(r['code'] or '(none)'):<24}"
                f"{r['label']:<22}-> {c.canonical_class.value:<22}"
                f"{r['message'][:46]}"
            )


if __name__ == "__main__":
    main()
