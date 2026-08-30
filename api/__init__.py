"""Read-only HTTP surface over the frozen demo run (plan.md §13).

`dashboard/` (Streamlit) remains the reference implementation and the thing the
numbers are checked against. This package serves the same five panels to the
Next.js frontend in `web/`, and it is read-only by construction: the SQLite
connection is opened `mode=ro` and no route writes anything, anywhere.

Money is formatted here rather than in TypeScript so that Indian digit grouping
has exactly one implementation (`runtime.money`) in the repo. Every money field
is returned as both integer paise and a display string.
"""
