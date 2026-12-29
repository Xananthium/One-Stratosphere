---- MODULE RoutedStream ----                                    \* synth: routed_stream.hpp and prefill.cpp
\* synth: One layer, one issuer and one fused consumer. Positions and slots are one-based, zero means no copy.
\* synth: The route row may become visible once, at any time. Entries are unused direct (0), routed direct (1)
\* synth: or staged (2, either route). A row read can precede publication even if the copy is queued afterwards.
\* synth: Observe successful submissions and release/acquire publication. Copy completions are FIFO. CUDA honors
\* synth: queued waits and release events. No kernel execution, weak memory, other layers or retry after a stop.
\* synth: Stage preparation and CUDA submission delays are gaps between actions. A stop ends observation.
EXTENDS Naturals, Sequences                                      \* synth: finite sequences and position arithmetic
CONSTANTS Entries, Rings, Depths                                  \* synth: small positive bounds after clamping
VARIABLES kind, ring, depth, known, phase, sent, slots, released, refill, landed, prefix, batch  \* synth: host and stream observations
inputs == <<kind, ring, depth>>                                  \* synth: constant over the walk
state == <<known, phase, sent, slots, released, refill, landed, prefix, batch>>     \* synth: replay projection
vars == <<inputs, state>>                                        \* synth: all variables
k == Len(prefix)                                                 \* src: for (size_t k = 0; k < seq.size(); ++k) {
n == Len(sent)                                                   \* src: size_t n_out = 0, copied_through = 0;
consumed == batch[2]                                             \* src: consumed = k;
Slot(pos) == 1 + ((pos - 1) % ring)                             \* src: const int sl = (int) (k % ring);
Init ==                                                          \* synth: choose one input per walk
    /\ kind \in [1..Entries -> 0..2] /\ ring \in Rings /\ depth \in Depths   \* synth: all combinations
    /\ known = FALSE /\ phase = "poll"                           \* synth: not yet published
    /\ sent = <<>> /\ slots = [s \in 1..ring |-> 0] /\ landed = 0 \* synth: empty FIFO and no recorded events
    /\ released = slots /\ refill = 0                           \* synth: no prior releases in this walk
    /\ prefix = <<>> /\ batch = <<0, 0, 0>>                      \* src: std::atomic<size_t> a_issued{0}, a_consumed{0};
Reveal ==                                                        \* synth: route visibility to the issuer
    /\ ~known /\ known' = TRUE                                   \* src: pub_[(size_t) l].store(1, std::memory_order_release);
    /\ UNCHANGED <<phase, sent, slots, released, refill, landed, prefix, batch>>    \* synth: no other changes
Poll ==                                                          \* src: const bool may_drop = ops.droppable(en);
    /\ k < Entries /\ phase = "poll"                             \* src: for (size_t k = 0; k < seq.size(); ++k) {
    /\ phase' = IF known /\ kind[k+1] = 0 THEN "drop" ELSE "check" \* src: if (may_drop && unrouted(en.l, en.e)) { drop = true; break; }
    /\ UNCHANGED <<known, sent, slots, released, refill, landed, prefix, batch>>    \* synth: no other changes
Room ==                                                          \* synth: query the current event in the slot of the depth-th previous copy
    /\ k < consumed + ring                                       \* src: if (k < ops.consumed() + ring && (n_out < q || ops.landed(win[n_out % q]))) break;
    /\ (n < depth \/ slots[Slot(sent[n-depth+1])] <= landed)     \* src: if (k < ops.consumed() + ring && (n_out < q || ops.landed(win[n_out % q]))) break;
TryCopy ==                                                       \* synth: failed query retries from the route check
    /\ phase = "check"                                           \* synth: the last poll did not drop
    /\ IF Room THEN                                              \* synth: successful copy and event submission
          /\ refill' = IF slots[Slot(k+1)] = 0 THEN 0            \* synth: no prior copy here
                       ELSE released[Slot(k+1)]                  \* src: if (m.stage_live[sl] && !check(cudaStreamWaitEvent(m.copy, m.used[m.used_of[sl]], 0))) return false;
          /\ sent' = Append(sent, k+1)                           \* src: ops.issue(k, sl);
          /\ slots' = [slots EXCEPT ![Slot(k+1)] = k+1]          \* src: return check(cudaEventRecord(m.copied[sl], m.copy));
          /\ phase' = "queued"                                   \* synth: not yet visible to the consumer
       ELSE phase' = "poll" /\ UNCHANGED <<sent, slots, refill>>         \* src: ops.idle();
    /\ UNCHANGED <<known, released, landed, prefix, batch>>                 \* synth: no other changes
Publish ==                                                       \* src: publish(k, copied_through, drop);
    /\ phase \in {"drop", "queued"}                              \* src: if (drop) {
    /\ prefix' = Append(prefix, IF phase = "queued" THEN k+1      \* src: copied_through = k + 1;
                               ELSE IF k = 0 THEN 0 ELSE prefix[k]) \* src: copied_through[idx] = last;
    /\ phase' = "poll"                                           \* src: a_issued.store(k + 1, std::memory_order_release);
    /\ UNCHANGED <<known, sent, slots, released, refill, landed, batch>>            \* synth: no other changes
Land ==                                                          \* synth: next FIFO copy completes
    /\ \E i \in 1..n : sent[i] > landed /\ (IF i = 1 THEN landed = 0 ELSE sent[i-1] = landed) /\ landed' = sent[i] \* synth: position of last completion
    /\ UNCHANGED <<known, phase, sent, slots, released, refill, prefix, batch>>     \* synth: no other changes
Release(s, upto) ==                                             \* synth: effective record seen by a future wait on slot s
    LET anchor == prefix[upto]                                  \* src: if (rs_on) through = copied_through[k - 1];
        wrote == \E p \in (consumed+1)..upto : Slot(p) = s /\ prefix[p] = p
    IN IF anchor <= consumed THEN released[s]                   \* src: if (!batch_has_copy(first, through)) return 0;
       ELSE IF wrote \/ (released[s] > 0 /\ Slot(released[s]) = Slot(anchor))
            THEN anchor ELSE released[s]                        \* synth: a re-record on the same stream also updates aliases
Consume ==                                                       \* synth: wait submission through give_back is one observation
    /\ \E endPos \in (consumed+1)..k :                           \* src: if (!wait_issued(k - 1)) return false;
        /\ endPos - consumed <= IF ring < 3 THEN 1 ELSE ring \div 3 \* src: const size_t per = (size_t) std::max(1, m.ring / 3);
        /\ released' = [s \in 1..ring |-> Release(s, endPos)]   \* src: used_of[k % ring] = event;
        /\ LET through == prefix[endPos]                         \* src: if (rs_on) through = copied_through[k - 1];
               wait == IF through > consumed                     \* src: inline bool batch_has_copy(size_t first, size_t copied_through) { return copied_through > first; }
                       THEN slots[Slot(through)] ELSE 0          \* src: if (!wait_copied((through - 1) % (size_t) m.ring)) return false;
           IN batch' = <<consumed, endPos, wait>>                \* src: give_back(consumed);
    /\ UNCHANGED <<known, phase, sent, slots, refill, landed, prefix>>    \* synth: no other changes
Stop ==                                                          \* src: if (ops.stop()) { r.stopped = true; return r; }
    /\ k < Entries /\ phase' = "stop"                            \* synth: at a stop poll, including after issue
    /\ UNCHANGED <<known, sent, slots, released, refill, landed, prefix, batch>>    \* synth: no further publication
Next ==                                                          \* synth: all host and FIFO interleavings
    IF phase = "stop" \/ (consumed = Entries /\ (n = 0 \/ landed = sent[n]))  \* synth: aborted or drained
    THEN UNCHANGED vars                                          \* synth: terminal stutter
    ELSE UNCHANGED inputs /\ (Reveal \/ Poll \/ TryCopy \/ Publish \/ Land \/ Consume \/ Stop) \* synth: no fairness
====                                                             \* synth: end
