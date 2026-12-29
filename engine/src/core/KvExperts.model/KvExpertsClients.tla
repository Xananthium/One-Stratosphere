---- MODULE KvExpertsClients ----
EXTENDS KvExpertsSpec

\* Every outstanding growth or detach has physical space before writers resume.
Reserved ==
    /\ \A i \in cow : refs[i] = 2
    /\ mode = "open" => missing + Cardinality(cow) + lent <= Len(free)
====
