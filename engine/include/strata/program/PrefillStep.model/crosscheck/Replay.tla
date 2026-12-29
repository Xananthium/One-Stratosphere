----------------------------- MODULE Replay -----------------------------
EXTENDS PrefillStepSpec, Traces, TLC
VARIABLE id
r == traces[id]
ReplayInit == /\ id \in DOMAIN traces /\ Start({r.input})
\* Follow the host's observed issue order, then retire downstream work in order.
LaunchFailure == r.fail = sent+1 /\ sent < limit
ReplayNext ==
    /\ id' = id
    /\ CASE phase # "open" -> UNCHANGED vars
         [] sent > 0 /\ sent = r.stop /\ sent < limit -> Interrupt
         [] OTHER -> IF LaunchFailure THEN Discard
                ELSE IF sent < limit THEN Issue
                ELSE IF retired[w.stages] < sent THEN
                    LET d == CHOOSE i \in DOMAIN retired : retired[i] < sent /\
                              (\A j \in 1..(i-1) : retired[j] = sent)
                    IN Retire(d)
                ELSE IF r.fail = -1 THEN Discard ELSE Commit
Heights == {Total(ps[i]) : i \in DOMAIN ps} \cup {0}
Peak == CHOOSE v \in Heights : \A h \in Heights : h <= v
Match == phase # "open" =>
    /\ r.seen = <<Grant(w),ps,Peak,IF LaunchFailure THEN sent+1 ELSE sent,
                  IF LaunchFailure THEN 0 ELSE 1,IF phase = "done" THEN sent ELSE 0>>
    /\ PrintT(<<"accepted",id>>)
=============================================================================
