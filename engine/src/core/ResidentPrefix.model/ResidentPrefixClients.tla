---- MODULE ResidentPrefixClients ----
EXTENDS ResidentPrefixSpec

\* One host owns the pool. Each active stage has exclusive plan and scratch storage.
Exclusive ==
    \A g,h \in DOMAIN win :
        LET a == win[g] b == win[h] IN (g # h /\ Active(a) /\ Active(b)) =>
            /\ a.stage # b.stage
            /\ ~(a.flag \in 1..3 /\ b.flag \in 1..3)

\* The mapped path joins staging and resident work. Both paths wait for C before row copy.
Consumers ==
    \A g \in DOMAIN win :
        LET w == win[g] IN Active(w) =>
          /\ IF w.stage \in Gather
             THEN /\ w.pc \in {"route","built"} => w.flag = 0 /\ w.b = 0
                  /\ w.pc \in {"pcie","done"} => w.b = 2 /\ w.hits \in 0..2
             ELSE /\ w.pc \in {"full", "pcie", "done"} =>
                       w.flag >= 1 /\ w.plan.full /\ w.plan = w.mapped
                  /\ w.pc \in {"pcie", "done"} => w.b >= 1
          /\ w.pc = "done" => w.flag >= 3

\* No ring reuse until combine. Keep the GPU plan and published assignment through retirement.
Retired ==
    [][\A g \in DOMAIN win :
          LET w == win[g] n == win'[g] IN Active(w) =>
            IF ~Active(n) THEN w.pc = "done" /\ w.flag = 4 /\ w.b = 2
            ELSE w.stage \in Gather =>
               /\ w.pc # "route" => n.pc # "route" /\ n.plan = w.plan
               /\ w.pc \notin {"route","built"} => n.pc # "built" /\ n.mapped = w.mapped
               /\ w.pc \notin {"route","built","ring"} => n.pc # "ring"]_win
====
