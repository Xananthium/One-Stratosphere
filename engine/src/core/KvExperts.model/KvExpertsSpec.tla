---- MODULE KvExpertsSpec ----
EXTENDS Naturals, Sequences, FiniteSets
CONSTANT Blocks
VARIABLES refs, free, lent, missing, cow, busy, mode, host, device, copied

\* Each id has one home, with a descending borrowed prefix in the free vector.
Ownership ==
    LET unused == {i \in 0..(Blocks-1) : refs[i] = 0} IN
    /\ Len(free) = Cardinality(unused)
    /\ {free[i] : i \in DOMAIN free} = unused
    /\ lent <= Len(free)
    /\ \A p \in 1..lent : free[p] = Blocks-p

\* Copies, advertised rows and borrowed blocks avoid padding and all live KV.
Exclusive ==
    \A d \in {lent, copied, Len(host), Len(device)} :
        /\ d < Blocks
        /\ \A p \in 1..d : refs[Blocks-p] = 0

\* Published rows always have data, even while returning blocks.
Backing ==
    /\ Len(device) <= copied
    /\ mode \in {"published", "open"} => device = host
    /\ mode = "open" => lent >= Len(device)
    /\ mode = "open" /\ lent > Len(device) => "prompt" \in busy
    /\ mode = "pending" => lent = Len(device)

\* Surviving rows keep their original physical destination in the captured table.
Placement ==
    \A p \in DOMAIN device : device[p] = Blocks-p

\* No resize runs under a reader or prompt writer.
Drained ==
    busy # {} => mode = "open"

\* No KV ownership changes while expert copies or pointer changes take effect.
Preserve ==
    [][mode # "open" \/ mode' # "open" => refs' = refs]_<<refs,mode>>
====
