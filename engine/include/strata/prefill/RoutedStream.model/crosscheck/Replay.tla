---- MODULE Replay ----
EXTENDS RoutedStream, Traces, TLC
VARIABLES id, i
steps == traces[id][4]

ReplayInit ==
    /\ id \in DOMAIN traces /\ i = 0
    /\ kind = traces[id][1] /\ ring = traces[id][2] /\ depth = traces[id][3]
    /\ Init

ReplayNext ==
    /\ i < Len(steps) /\ id' = id /\ i' = i+1
    /\ Next
    /\ state' = steps[i+1]

\* A trace is accepted only if TLC reaches its last observation with the same id.
ReachedEnd == i < Len(steps) \/ PrintT(<<"accepted", id>>)
====
