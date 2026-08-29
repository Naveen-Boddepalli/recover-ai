# Attribution-window sensitivity

The attribution window is a modelling choice (plan.md §21.7). It is load
bearing here because `RETRY_ON_INFLOW` waits for the customer's own
payday: shorten the window and that action stops being *available* to a
value-maximising policy, because value it cannot be credited for is not
value. Lengthening the window raises measured recovery but muddies
attribution — more of what it counts would have happened anyway.

Seeds per window: 3. Headline results use **7 days**.

| window | incremental lift | NSF lift | organic (holdout) | RETRY_ON_INFLOW share | incremental ₹ |
|---|---|---|---|---|---|
| **3d** | +49.0% [+47.3%, +50.7%] | +26.2% | 13.5% | 0.6% | ₹51.88L |
| **7d**  ← headline | +50.3% [+48.0%, +52.7%] | +32.1% | 19.2% | 1.6% | ₹53.55L |
| **14d** | +52.4% [+50.6%, +54.1%] | +37.7% | 20.9% | 4.3% | ₹55.65L |
| **21d** | +52.4% [+51.2%, +53.5%] | +35.7% | 22.9% | 4.6% | ₹55.60L |

## Reading this

- **Organic recovery rises with the window**, which is the attribution
  problem in one line: a longer window credits the policy with more
  customers who were always going to pay. The holdout column is the
  measure of exactly that, and it is why the headline is a difference.
- **`RETRY_ON_INFLOW` usage tracks the window**, because a payday
  outside the window is worth nothing to a policy that maximises
  credited value. Its low share at 7 days is a property of the
  measurement choice, not a defect in the policy.
- We report **7 days** as the headline because it is the more
  conservative attribution claim, and publish this table so the choice
  is visible rather than buried.

