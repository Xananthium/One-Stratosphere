---- MODULE RoutedStreamClients ----
EXTENDS RoutedStreamSpec

\* Each batch waits on its last physical copy and skips the wait if it has none.
BatchWait ==
    /\ batch[1] <= batch[2] /\ batch[2] <= Len(prefix)
    /\ Latest(Copies \cap ((batch[1]+1)..batch[2]), batch[3])
====
