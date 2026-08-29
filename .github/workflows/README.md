# CI

`ci.yml` runs on every push and pull request. It is deliberately structured so
that a failure is unambiguous rather than buried in a long log:

1. **Lint** — `ruff check` and `ruff format --check`.
2. **Full test suite** — every test.
3. **Named safety assertions**, re-run on their own so the step name says what
   broke: the policy gate (including the exhaustive "a hard decline is never
   retried" property test), idempotency (including the concurrent
   double-execute race), the import lint proving `agent/` cannot read the
   simulator's ground truth, and the integer-paise guard.
4. **End-to-end smoke** — a real two-seed experiment whose safety counters must
   all be zero. This catches regressions that unit tests cannot: a rule that
   passes in isolation but is bypassed by the live scheduling path.

Step 4 is the one worth having. Every safety violation found during the build
was found by an end-to-end run, not by a unit test — including a
time-of-check/time-of-use gap where a frequency cap was enforced at decision
time and breached hours later at execution time.
