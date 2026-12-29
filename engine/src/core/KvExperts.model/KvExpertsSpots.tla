---- MODULE KvExpertsSpots ----
EXTENDS KvExperts
VARIABLE step
SpotInit == Init /\ step = 0

\* The first queued writer owes a private copy. A later growth request
\* cannot take the same spare. Both drains precede the partial return.
Scenario ==
    CASE step = 0 -> Acquire(FALSE)
      [] step = 1 -> ChangeRef(0) /\ refs'[0] = 2
      [] step = 2 -> Refill /\ Len(host') = 3
      [] step \in 3..5 -> Land
      [] step \in {6,14} -> Publish
      [] step \in {7,15} -> Commit
      [] step = 8 -> Reserve(0,{0})
      [] step \in {9,11,16} -> Toggle("decode")
      [] step \in {10,12} -> Toggle("prompt")
      [] step = 13 -> Reserve(1,{})
      [] step = 17 -> Acquire(FALSE)
      [] step = 18 -> Acquire(TRUE)
      [] OTHER -> FALSE
SpotNext == (step' = step+1 /\ Scenario) \/ (step = 19 /\ UNCHANGED <<vars,step>>)

\* A pending detach keeps the spare even after decode drains first.
Wait == step \in 9..13 => (ENABLED Reserve(1,{})) = (busy = {})
\* The device pointer disappears before the id becomes available.
Return == step = 15 => device = <<4>> /\ lent = 3 /\ Available = 1
\* Both writes succeed under unrelated decode. The top expert survives.
Result == step = 19 =>
    /\ device = <<4>> /\ free = <<4,3>> /\ lent = 1 /\ Due = 0
    /\ refs[0] = 1 /\ refs[1] = 1 /\ refs[2] = 1
====
