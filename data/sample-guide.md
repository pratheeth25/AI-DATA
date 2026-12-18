# Example order quality policy

Duplicate orders with identical rows may be deduplicated. If the same order ID has different totals, keep both rows and send them to the Order Review queue. Never guess which total is correct.

Missing customer ratings mean no feedback was received. Leave them blank. Never fill ratings with the median. Flag unusual shipping costs for review before making changes.
