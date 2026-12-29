---- MODULE ResidentPrefixSpots ----
EXTENDS ResidentPrefix

\* Lend both slots, let the first card refill, and fail the second upload.
SpotInit == Init /\ host = <<1,2>>
SpotNext ==
    CASE mode = "run"     -> Take(Stages, TRUE)
      [] mode = "hide"    -> Refresh
      [] mode = "prompt"  -> IF bytes # host THEN Scratch ELSE Refill
      [] mode = "refill"  -> IF pending = Stages THEN Land(1)
                             ELSE Window(1) \/ Window(2) \/ Land(2) \/ Join
      [] mode = "drain"   -> Window(1) \/ Window(2) \/ Restore
      [] mode = "publish" -> IF cursor = 1 THEN Refresh ELSE Fail
      [] OTHER            -> Next

\* Even after the copy lands, a group that runs before A must still miss.
EarlyMiss ==
    []((mode = "refill" /\ pending = {2} /\ win[1].pc = "resident" /\
        win[1].stage = 1 /\ win[1].flag = 0) => win[1].hits = 0 /\ bytes = <<1,0>>)

\* The first mirror can be current and the second stale only with decode stopped.
PartialUpload ==
    [](mode = "failed" => mirror = <<1,0>> /\ host = <<1,2>> /\ Drained)
====
