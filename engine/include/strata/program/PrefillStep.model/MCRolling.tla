--------------------------- MODULE MCRolling ---------------------------
EXTENDS RollingSpec

\* One initial piece reaches a busy tail immediately. Three allow suffix replacement.
Init == \E n \in 1..3 : Start(n)
\* Progress assumes the host keeps executing and outstanding workers eventually return.
\* Neither the number of timeout cycles nor the timing of arrivals is constrained.
Spec == Init /\ [][Next]_vars /\ WF_vars(Host) /\ WF_vars(Finish)
=========================================================================
