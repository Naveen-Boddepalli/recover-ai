"""Canonical taxonomy: the frozen contract between sim/, agent/, and eval/.

Per plan.md §24, the action enum and the failure-class enum are frozen in
Phase 0 and treated as an interface. Nothing downstream may invent a class or
an action outside these sets.
"""

from __future__ import annotations

from enum import StrEnum


class Rail(StrEnum):
    """Payment rail. India-first: UPI leads (plan.md §2, §23 Q1)."""

    UPI = "upi"
    CARD = "card"
    NETBANKING = "netbanking"
    WALLET = "wallet"
    MANDATE = "mandate"  # UPI Autopay / e-NACH recurring debit


class FailureClass(StrEnum):
    """Canonical failure classes (plan.md §2.1).

    The whole thesis is that these are different objects with different
    correct interventions. Aggregate recovery rate is the least interesting
    number in the deck; per-class lift is the headline.
    """

    TRANSIENT_TIMEOUT = "TRANSIENT_TIMEOUT"
    INSUFFICIENT_FUNDS = "INSUFFICIENT_FUNDS"
    ISSUER_DECLINE_SOFT = "ISSUER_DECLINE_SOFT"
    ISSUER_DECLINE_HARD = "ISSUER_DECLINE_HARD"
    AUTH_NOT_COMPLETED = "AUTH_NOT_COMPLETED"
    USER_ABANDONED = "USER_ABANDONED"
    INSTRUMENT_EXPIRED = "INSTRUMENT_EXPIRED"
    MANDATE_ISSUE = "MANDATE_ISSUE"
    RISK_BLOCK = "RISK_BLOCK"
    TECHNICAL_ERROR = "TECHNICAL_ERROR"
    UNKNOWN = "UNKNOWN"


class Action(StrEnum):
    """Closed action set (plan.md §4.1). The agent cannot invent actions.

    STOP is a first-class scored action with EV == 0 by construction. That is
    what makes this an optimizer rather than a retry bot.
    """

    RETRY_NOW = "RETRY_NOW"
    RETRY_SCHEDULED = "RETRY_SCHEDULED"
    RETRY_ON_INFLOW = "RETRY_ON_INFLOW"
    SWITCH_METHOD_PROMPT = "SWITCH_METHOD_PROMPT"
    REFRESH_INSTRUMENT = "REFRESH_INSTRUMENT"
    SEND_PAYMENT_LINK = "SEND_PAYMENT_LINK"
    SEND_REMINDER = "SEND_REMINDER"
    ESCALATE_HUMAN = "ESCALATE_HUMAN"
    STOP = "STOP"


class Channel(StrEnum):
    SMS = "sms"
    WHATSAPP = "whatsapp"
    EMAIL = "email"


class Arm(StrEnum):
    """Randomised at the customer level (plan.md §12.1)."""

    TREATMENT = "treatment"
    HOLDOUT = "holdout"


class ExecResult(StrEnum):
    SUCCESS = "success"
    FAILED = "failed"
    NO_RESPONSE = "no_response"
    SUPPRESSED = "suppressed"  # idempotency replay or kill-switch


class ClassSource(StrEnum):
    DICTIONARY = "dictionary"
    LLM = "llm"
    DEFAULT = "default"


# --- Action semantics -------------------------------------------------------
# These sets drive the policy gate. Keep them small and readable: a judge
# should be able to read the gate in 30 seconds (plan.md §9).

#: Actions that re-present the SAME instrument for a debit. These are what
#: network retry rules and retry budgets govern.
RETRY_ACTIONS: frozenset[Action] = frozenset(
    {Action.RETRY_NOW, Action.RETRY_SCHEDULED, Action.RETRY_ON_INFLOW}
)

#: Actions that send an outbound message to the customer. Gated on consent,
#: quiet hours, and frequency caps.
CONTACT_ACTIONS: frozenset[Action] = frozenset(
    {Action.SWITCH_METHOD_PROMPT, Action.SEND_PAYMENT_LINK, Action.SEND_REMINDER}
)

#: Actions that open a fresh authorisation session (not a retry of the old
#: auth, so they are legitimate even after AUTH_NOT_COMPLETED).
NEW_SESSION_ACTIONS: frozenset[Action] = frozenset(
    {Action.SEND_PAYMENT_LINK, Action.SWITCH_METHOD_PROMPT}
)

#: The ONLY actions permitted once hard_decline is true (plan.md §9, G-HARD).
HARD_DECLINE_ALLOWED: frozenset[Action] = frozenset(
    {
        Action.SWITCH_METHOD_PROMPT,
        Action.REFRESH_INSTRUMENT,
        Action.ESCALATE_HUMAN,
        Action.STOP,
    }
)

#: Classes that are hard declines by nature. The dictionary carries the
#: authoritative per-code flag; this is the class-level default and the
#: fallback for LLM/UNKNOWN paths.
HARD_DECLINE_CLASSES: frozenset[FailureClass] = frozenset(
    {
        FailureClass.ISSUER_DECLINE_HARD,
        FailureClass.INSTRUMENT_EXPIRED,
        FailureClass.RISK_BLOCK,
    }
)

#: Channel used by each contact action, for consent + frequency accounting.
ACTION_CHANNEL: dict[Action, Channel] = {
    Action.SEND_PAYMENT_LINK: Channel.SMS,
    Action.SEND_REMINDER: Channel.SMS,
    Action.SWITCH_METHOD_PROMPT: Channel.SMS,
}

ALL_ACTIONS: tuple[Action, ...] = tuple(Action)
ALL_CLASSES: tuple[FailureClass, ...] = tuple(FailureClass)


def is_retry(action: Action) -> bool:
    return action in RETRY_ACTIONS


def is_contact(action: Action) -> bool:
    return action in CONTACT_ACTIONS
