---------------------------- MODULE Rolling ----------------------------
EXTENDS Naturals, Sequences
\* synth: One nonempty run_pieces call with a scheduler. IDs denote immutable
\* synth: packed pieces in creation order. PrefillStep checks their row counts.
\* synth: An offer can put one or two new pieces before, after or in place of the unsent suffix.
\* synth: It may also retain one more original piece to finish a reader.
\* synth: One pending bit covers all outstanding futures and stream users.
\* synth: A successful launch includes any joins needed to reuse a stage.
\* synth: Worker completion, observation of its result and cleanup are separate.
\* synth: No model of CUDA execution, wall time or allocator behavior.

CONSTANT LastId                                  \* synth: Finite workload, no bound on busy retries.
VARIABLES pieces, sent, issued, phase, pending, cut, visible, event, last
vars == <<pieces,sent,issued,phase,pending,cut,visible,event,last>>
Start(n) ==
    /\ pieces = [i \in 1..n |-> i]               \* synth: Initial schedule.
    /\ last = n                                  \* synth: IDs are fresh even after shortening a plan.
    /\ sent = 0                                  \* src: size_t sent = 0;
    /\ issued = <<>> /\ visible = <<>>           \* synth: Launch history and published IDs.
    /\ phase = "launch" /\ pending = FALSE       \* synth: The first launch precedes any offer.
    /\ cut = 0 /\ event = <<"start",0>>          \* synth: Save stop point and callback arguments.

Launch ==
    /\ phase = "launch" /\ sent < Len(pieces)    \* src: if (!closing && sent < pieces.size()) {
    /\ issued' = Append(issued,pieces[sent+1])   \* src: const auto& piece = pieces[i];
    /\ event' = <<"launch",sent+1>>              \* synth: One-based launch index.
    /\ sent' = sent+1                            \* src: ++sent;
    /\ phase' = "offer" /\ pending' = TRUE       \* synth: Return to the top of the controller loop.
    /\ UNCHANGED <<pieces,cut,visible,last>>     \* synth: Downstream users can still borrow the prefix.

Offer(k) ==
    /\ phase = "offer" /\ sent > 0               \* src: if (sent && !closing && reschedule) closing = reschedule(sent);
    /\ last+k <= LastId /\ last' = last+k         \* synth: Bound the supply of new pieces.
    /\ IF k = 0
       THEN \/ pieces' = pieces
            \/ \E stop \in (sent+1)..Len(pieces) :
                  pieces' = SubSeq(pieces,1,stop) \* src: discard_after(stop);
       ELSE LET fresh == [i \in 1..k |-> last+i]
                head == SubSeq(pieces,1,sent)
            IN \/ pieces' = head \o fresh
               \/ \E at \in sent..Len(pieces) :
                     pieces' = SubSeq(pieces,1,at) \o fresh \o SubSeq(pieces,at+1,Len(pieces))
    /\ phase' = IF sent < Len(pieces') THEN "launch" ELSE "poll" \* src: if (!closing && sent < pieces.size()) {
    /\ event' = <<"offer",sent>>                 \* synth: Record the same prefix on repeated calls.
    /\ UNCHANGED <<sent,issued,pending,cut,visible>>

Close ==
    /\ phase = "offer"                           \* src: if (sent && !closing && reschedule) closing = reschedule(sent);
    /\ phase' = "closing" /\ cut' = sent         \* synth: Stop issuing even if more work is queued.
    /\ event' = <<"close",sent>>                 \* synth: Caller requested an orderly stop.
    /\ UNCHANGED <<pieces,sent,issued,pending,visible,last>>

WaitFlag == IF phase = "closing" THEN 1 ELSE 0   \* synth: Numeric trace encoding of wait(closing).

Busy ==
    /\ phase = "poll" /\ pending                 \* src: if (!closing && worker.wait_until(until) == std::future_status::timeout) return Tail::busy;
    /\ phase' = "offer"                          \* src: if (tail != Tail::busy) return tail == Tail::drained ? sent : 0;
    /\ event' = <<"busy",WaitFlag>>              \* synth: wait(false) timed out.
    /\ UNCHANGED <<pieces,sent,issued,pending,cut,visible,last>>

Finish ==
    /\ pending /\ pending' = FALSE               \* synth: All downstream users released their references.
    /\ UNCHANGED <<pieces,sent,issued,phase,cut,visible,event,last>>

Drain ==
    /\ phase \in {"poll","closing"} /\ ~pending  \* src: return Tail::drained;
    /\ event' = <<"drain",WaitFlag>>             \* src: const auto tail = wait(closing || !reschedule);
    /\ visible' = SubSeq(pieces,1,sent)          \* src: if (tail != Tail::busy) return tail == Tail::drained ? sent : 0;
    /\ phase' = "done"                           \* synth: Successful return.
    /\ UNCHANGED <<pieces,sent,issued,pending,cut,last>>

Abort ==
    /\ \/ /\ phase = "launch" /\ sent < Len(pieces)
          /\ event' = <<"reject",sent+1>>        \* src: if (!launch(sent)) return 0;
       \/ /\ phase = "offer"
          /\ event' = <<"throw",sent>>           \* synth: Scheduler exception while borrowing a prefix.
       \/ /\ phase \in {"poll","closing"}
          /\ event' = <<"failed",WaitFlag>>      \* src: return Tail::failed;
    /\ phase' = "joining"                        \* src: if (!committed) p->join_chain();
    /\ UNCHANGED <<pieces,sent,issued,pending,cut,visible,last>>

Join ==
    /\ phase = "joining" /\ ~pending             \* synth: Caller finishes joining before storage goes away.
    /\ phase' = "failed"                         \* synth: No return count on any failure.
    /\ UNCHANGED <<pieces,sent,issued,pending,cut,visible,event,last>>

Callback == Launch \/ (\E k \in 0..2 : Offer(k)) \/ Close \/ Busy \/ Drain \/ Abort
Host == Callback \/ Join
Terminal == phase \in {"done","failed"}
Next == Host \/ Finish \/ (Terminal /\ UNCHANGED vars)
=========================================================================
