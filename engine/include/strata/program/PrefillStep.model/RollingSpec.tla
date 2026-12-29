-------------------------- MODULE RollingSpec --------------------------
EXTENDS Rolling

\* Replanning preserves the identity and order of every previously launched piece.
StablePrefix ==
    /\ sent = Len(issued) /\ sent <= Len(pieces)
    /\ issued = SubSeq(pieces,1,sent)
    /\ \A i \in DOMAIN pieces : pieces[i] \in 1..last
    /\ \A i \in DOMAIN pieces : \A j \in 1..(i-1) : pieces[j] # pieces[i]

\* Early work can pass older pieces. The retained pieces stay in order.
RetainsOrder == [][SelectSeq(pieces', LAMBDA id : id <= last) =
                     SubSeq(pieces, 1, Len(pieces') - (last' - last))]_vars

\* Every handoff and timeout reopens the offer. Ready work goes before waiting.
OfferPriority ==
    /\ event[1] \in {"launch","busy"} => phase = "offer"
    /\ event[1] = "offer" => phase = (IF sent < Len(pieces) THEN "launch" ELSE "poll")
    /\ phase = "poll" => sent = Len(pieces)
    /\ cut > 0 => sent = cut /\ phase \in {"closing","joining","failed","done"}

\* Only a successful drain publishes progress. No terminal state retains borrowers.
Published ==
    /\ Terminal => ~pending
    /\ IF phase = "done" THEN
          /\ event[1] = "drain" /\ visible = issued
          /\ sent > 0 /\ (cut > 0 \/ sent = Len(pieces))
       ELSE visible = <<>>

\* A finite supply of arrivals cannot keep a completing pipeline open forever.
Settles == <>Terminal
=========================================================================
