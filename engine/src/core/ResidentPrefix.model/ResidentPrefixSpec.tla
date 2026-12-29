---- MODULE ResidentPrefixSpec ----
EXTENDS Naturals
CONSTANT Gather
VARIABLES mode, host, mirror, bytes, pending, win

\* Every visible assignment has its slot data. Publication waits for all copies.
Backing ==
    /\ \A s \in DOMAIN host : host[s] # 0 => host[s] = bytes[s]
    /\ mode \in {"publish", "run"} => pending = {}

\* From admission through the last verdict, including handoffs, both maps match the launch view.
Stable ==
    \A g \in DOMAIN win : win[g].pc # "idle" =>
        /\ mode \in {"run", "prompt", "refill", "drain"}
        /\ win[g].view = host /\ mirror = host

Active(w) == w.pc \notin {"idle", "queued"}

\* Each GPU decision assigns a resident hit or one miss to exactly one consumer.
Assigned(g,w,hit) ==
    /\ w.pc # "route" =>
         /\ w.plan.row = hit
         /\ w.plan.pcie \in (IF hit = 0 THEN {0,g} ELSE {0})
    /\ w.pc \notin {"route","built"} =>
         /\ w.mapped.id = g
         /\ w.mapped.kind = (IF hit = g THEN "gpu" ELSE IF w.plan.pcie = g THEN "pcie" ELSE "cpu")
    /\ w.b = 2 => w.staged = w.plan.pcie
    /\ w.flag >= 2 => w.cpu = (IF hit = 0 /\ w.plan.pcie = 0 THEN g ELSE 0)

\* The resident row and every later plan agree with the launch view.
Plans ==
    \A g \in DOMAIN win :
        LET w == win[g] IN Active(w) =>
          LET wanted == IF w.view[w.stage] = g THEN g ELSE 0 IN
          /\ IF w.stage \in Gather THEN Assigned(g,w,wanted)
             ELSE /\ w.flag > 0 => w.mapped.full /\ w.mapped.row = wanted
                  /\ w.pc \in {"prefix", "resident"} => ~w.plan.full /\ w.plan.row = wanted
          /\ w.pc \in {"resident", "full", "pcie", "done"} => w.hits = wanted
====
