------------------------------ MODULE Retire ------------------------------
EXTENDS Naturals, FiniteSets
\* synth: One terminal segment, one later owner of its numeric slot, one drain.
\* synth: Peer work is abstracted by a successful or failing join at any legal time.
\* synth: Each stage returns once, independently. A successful return includes
\* synth: all final writes and copy checks. No CUDA or memory-order semantics.
\* synth: A distinct old node survives until join even if its decoder finishes.
\* synth: Backing and cancellation describe only the old queued generation.
CONSTANT Stages
VARIABLES phase, issued, returned, passed, remaining, ticket, wake, backed, stopped,
          delivered, node, owner, reused
vars == <<phase, issued, returned, passed, remaining, ticket, wake, backed, stopped,
          delivered, node, owner, reused>>

Init ==
    /\ phase = "planned" /\ issued = FALSE                   \* synth: Unsent suffix can be cut.
    /\ returned = {} /\ passed = {}                          \* synth: No stage checks yet.
    /\ ticket \in BOOLEAN /\ wake = "none"                   \* synth: Include ordinary work without a ticket.
    /\ remaining = IF ticket THEN Cardinality(Stages) ELSE 0 \* synth: One arrival per successful worker.
    /\ backed \in BOOLEAN /\ stopped = FALSE                 \* synth: Initial eligibility.
    /\ delivered = FALSE /\ node = "queue"                   \* synth: Stable list node, referenced by the plan.
    /\ owner = "queued" /\ reused = FALSE                    \* synth: First generation owns this slot.

Issue ==
    /\ phase = "planned"                                     \* synth: Start this particular terminal segment.
    /\ phase' = "running" /\ issued' = TRUE                  \* synth: Immutable once issued.
    /\ UNCHANGED <<returned, passed, remaining, ticket, wake, backed, stopped, delivered, node, owner, reused>>

Return(k, ok) ==
    /\ phase = "running" /\ k \notin returned                \* synth: Check and signal once in any worker order.
    /\ returned' = returned \cup {k}                         \* synth: A failure also finishes this worker.
    /\ remaining' = IF ticket /\ ok THEN remaining - 1 ELSE remaining \* synth: acq_rel countdown.
    /\ passed' = IF ok THEN passed \cup {k} ELSE passed      \* src: if (auto* done = slice.seg->completion) done->arrive();
    /\ UNCHANGED <<phase, issued, ticket, wake, backed, stopped, delivered, node, owner, reused>>

Notify ==
    /\ phase = "running" /\ ticket /\ wake = "none"          \* synth: Last arriver enters the input mutex.
    /\ remaining = 0                                         \* src: if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) publish();
    /\ wake' = "ready"                                       \* synth: Publish and wake under in_mu.
    /\ UNCHANGED <<phase, issued, returned, passed, remaining, ticket, backed, stopped, delivered, node, owner, reused>>

Take ==
    /\ phase = "running" /\ wake = "ready"                   \* synth: Pump observes under slot_owner then in_mu.
    /\ wake' = "taken"                                       \* synth: Retain slot_owner after releasing in_mu.
    /\ UNCHANGED <<phase, issued, returned, passed, remaining, ticket, backed, stopped, delivered, node, owner, reused>>

Control ==
    /\ node = "queue" /\ wake # "taken"                      \* synth: STOP and KV changes serialize with activation.
    /\ \/ /\ ~stopped /\ stopped' = TRUE /\ UNCHANGED backed \* synth: BSTOP reaches the old queued request.
       \/ /\ backed' = ~backed /\ UNCHANGED stopped          \* synth: Eligibility may change after wakeup.
    /\ UNCHANGED <<phase, issued, returned, passed, remaining, ticket, wake, delivered, node, owner, reused>>

Activate ==
    /\ phase = "running" /\ wake = "taken"                   \* synth: Under slot_owner, recheck the old generation.
    /\ delivered' = (backed /\ ~stopped)                     \* synth: Otherwise defer to ordinary join.
    /\ owner' = IF delivered' THEN "decode" ELSE owner       \* synth: Commit and activate atomically.
    /\ node' = IF delivered' THEN "retired" ELSE node        \* synth: Splice retains borrowed storage.
    /\ wake' = "spent"                                       \* synth: Consume at most once.
    /\ UNCHANGED <<phase, issued, returned, passed, remaining, ticket, backed, stopped, reused>>

Release ==
    /\ phase = "running" /\ owner = "decode"                 \* synth: Completion or cancellation after activation.
    /\ owner' = "free"                                       \* synth: Decoder releases the slot.
    /\ UNCHANGED <<phase, issued, returned, passed, remaining, ticket, wake, backed, stopped, delivered, node, reused>>

Reuse ==
    /\ phase = "running" /\ owner = "free"                   \* synth: A new owner arrives before the old join.
    /\ owner' = "next" /\ reused' = TRUE                     \* synth: Same slot number, different queue node.
    /\ UNCHANGED <<phase, issued, returned, passed, remaining, ticket, wake, backed, stopped, delivered, node>>

Terminal == phase \in {"done", "failed"}
Drain(ok) ==
    /\ ~Terminal /\ wake # "taken"                           \* synth: Drain after any pump critical section.
    /\ issued => returned = Stages                           \* synth: All workers returned, including failures.
    /\ ok => ~(issued /\ ticket /\ remaining = 0 /\ wake = "none") \* synth: Final successful worker must notify.
    /\ ok => (~issued \/ passed = Stages)                    \* synth: A peer can fail even after all local checks.
    /\ phase' = IF ok THEN "done" ELSE "failed"              \* synth: Only the remaining prefix uses ordinary publication.
    /\ owner' = IF delivered THEN owner                      \* synth: Old batch has no rights on a retired slot.
                 ELSE IF ~ok THEN "reset"                    \* synth: Failed, undelivered work is discarded.
                 ELSE IF issued THEN "joined" ELSE owner     \* synth: No new progress for an unsent segment.
    /\ node' = "released"                                    \* synth: End the old plan's borrow.
    /\ UNCHANGED <<issued, returned, passed, remaining, ticket, wake, backed, stopped, delivered, reused>>

Next == Issue \/ (\E k \in Stages, ok \in BOOLEAN : Return(k, ok))
        \/ Notify \/ Take \/ Control \/ Activate \/ Release \/ Reuse
        \/ (\E ok \in BOOLEAN : Drain(ok)) \/ (Terminal /\ UNCHANGED vars)
=============================================================================
