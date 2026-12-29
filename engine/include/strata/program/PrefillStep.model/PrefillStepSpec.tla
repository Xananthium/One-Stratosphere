------------------------- MODULE PrefillStepSpec -------------------------
EXTENDS PrefillStep

\* Decode and prefill share a single budget, and a grant never exceeds the unread suffix.
WithinBudget ==
    LET g == Grant(w)
        b == w.budget - w.decode
        live == {i \in DOMAIN g : w.q[i] > 0}
        done == {i \in live : w.q[i] = g[i]}
        rest == live \ done
        spent == Total([i \in DOMAIN g |-> IF i \in done THEN g[i] ELSE 0])
    IN
    /\ Total(g) + w.decode <= w.budget
    /\ \A i \in DOMAIN g : g[i] \in 0..w.q[i]
    /\ (b >= Cardinality(live) => \A i \in live : g[i] > 0)
    \* The shortest reader can still finish within the minimum number of
    \* grants with the same budget and a row reserved for each peer.
    /\ IF live = {} \/ b < Cardinality(live) THEN TRUE ELSE
         LET first == MinIndex(w.q,live)
             room == b - Cardinality(live) + 1
         IN Ceil(w.q[first] - g[first],room) < Ceil(w.q[first],room)
    \* When no reader fits its equal share, maximize completions subject
    \* to a row per reader. Even the smallest unfinished one cannot fit.
    /\ IF live = {} \/ b < Cardinality(live) THEN TRUE ELSE
         (\A i \in live : w.q[i] > b \div Cardinality(live)) =>
           /\ Total(g) = b
           /\ \A j \in rest :
                /\ \A i \in done : w.q[i] <= w.q[j]
                /\ spent + w.q[j] + Cardinality(rest) - 1 > b

\* Every physical piece fits the smallest stage and respects each checkpoint.
\* Each unfinished reader advances when one row per reader fits.
Fitted ==
    \A j \in DOMAIN ps :
      LET a == Prefix(ps,Zero(w.q),j-1)
          g == Grant(w)
          live == {i \in DOMAIN w.q : a[i] < g[i]}
      IN
      /\ Total(ps[j]) \in 1..w.room
      /\ \A i \in DOMAIN w.q :
           /\ ps[j][i] >= 0
           /\ (i \in live /\ Cardinality(live) <= w.room => ps[j][i] > 0)
           /\ \A t \in w.cuts[i] : t <= a[i] \/ a[i] + ps[j][i] <= t

\* The full plan covers every granted token once in order.
Coverage == Prefix(ps,Zero(w.q),Len(ps)) = Grant(w)

\* An interrupted step publishes exactly the drained prefix, and a failed step publishes nothing.
VisiblePrefix ==
    /\ sent <= limit /\ limit <= Len(ps)
    /\ IF phase = "done" THEN
         /\ sent = limit /\ (sent > 0 \/ ps = <<>>)
         /\ \A d \in DOMAIN retired : retired[d] = sent
         /\ visible = Prefix(ps,Zero(w.q),limit)
       ELSE visible = Zero(w.q)
=========================================================================
