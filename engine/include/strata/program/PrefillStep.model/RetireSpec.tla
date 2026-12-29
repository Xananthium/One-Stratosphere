--------------------------- MODULE RetireSpec ----------------------------
EXTENDS Retire

\* Only issued, completely checked segments may wake the pump or publish.
AllStages ==
    (wake # "none" \/ delivered \/ owner = "joined") =>
        issued /\ returned = Stages /\ passed = Stages

\* The queued request must still be eligible at the ownership transfer.
Eligible == delivered => ticket /\ wake = "spent" /\ backed /\ ~stopped

\* Storage borrowed by the workers survives until join.
Lifetime ==
    IF Terminal THEN node = "released"
    ELSE node = (IF delivered THEN "retired" ELSE "queue")

\* The old join may never reclaim a decoder or overwrite the next generation.
Ownership ==
    /\ (delivered => owner \in {"decode", "free", "next"})
    /\ (reused <=> owner = "next")

\* Undelivered work follows the ordinary success, failure or unsent path.
Ordinary ==
    ~delivered => owner = (IF phase = "failed" THEN "reset"
                           ELSE IF phase = "done" /\ issued THEN "joined"
                           ELSE "queued")
=============================================================================
