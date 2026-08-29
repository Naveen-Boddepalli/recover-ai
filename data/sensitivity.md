# Attribution-window sensitivity

The attribution window is a modelling choice (plan.md §21.7). It is load
bearing here because `RETRY_ON_INFLOW` waits for the customer's own
payday: shorten the window and that action stops being *available* to a
value-maximising policy, because value it cannot be credited for is not
value. Lengthening the window raises measured recovery but muddies
attribution — more of what it counts would have happened anyway.

Seeds per window: 5. Headline results use **7 days**.

| window | incremental lift | NSF lift | organic (holdout) | RETRY_ON_INFLOW share | incremental ₹ |
|---|---|---|---|---|---|
| **3d** | +48.0% [+43.9%, +52.2%] | +22.6% | 14.2% | 1.1% | ₹50.77L |
| **7d**  ← headline | +49.3% [+45.7%, +53.0%] | +32.7% | 20.6% | 1.8% | ₹52.30L |
| **14d** | +51.2% [+48.4%, +54.0%] | +37.8% | 22.6% | 2.9% | ₹54.28L |
| **21d** | +51.8% [+49.4%, +54.3%] | +38.2% | 23.9% | 4.6% | ₹54.85L |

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

