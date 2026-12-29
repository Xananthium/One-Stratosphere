---- MODULE RoutedStreamSpec ----
EXTENDS Naturals, Sequences, FiniteSets
VARIABLES kind, ring, depth, known, phase, sent, slots, released, refill, landed, prefix, batch

Copies == {sent[i] : i \in DOMAIN sent}
Latest(S, pos) ==
    IF S = {} THEN pos = 0 ELSE pos \in S /\ \A p \in S : p <= pos

\* Only direct entries known to be unused may be skipped.
SafeDrops ==
    \A p \in DOMAIN prefix : p \in Copies \/ (known /\ kind[p] = 0)

\* Each published prefix names its last physical copy or zero.
ExactPrefix ==
    /\ Len(prefix) <= Len(kind)
    /\ \A p \in DOMAIN prefix : Latest(Copies \cap (1..p), prefix[p])

\* No more than the configured depth of copies may be in flight.
BoundedCopies ==
    /\ Cardinality({p \in Copies : p > landed}) <= depth
    /\ \A i \in 1..(Len(sent)-1) : sent[i] < sent[i+1]

\* A queued copy owns its ring slot until the consumer releases it.
RingOwnership ==
    \A p \in Copies :
        /\ p <= batch[2] + ring
        /\ p > batch[2] => slots[1 + ((p-1) % ring)] = p

\* A record covers every earlier consumer on the compute stream. A wait
\* may see a later re-record, but never a copy that still depends on it.
Covers(S, event, upto) ==
    IF S = {} THEN event = 0
    ELSE event \in Copies /\ event <= upto /\ \A p \in S : p <= event
ReleaseOwnership ==
    /\ \A s \in 1..ring :
         Covers({p \in Copies : p <= batch[2] /\ 1 + ((p-1) % ring) = s}, released[s], batch[2])
    /\ IF sent = <<>> THEN refill = 0
       ELSE LET last == sent[Len(sent)]
            IN Covers({p \in Copies : p < last /\ p % ring = last % ring}, refill, last-1)
====
