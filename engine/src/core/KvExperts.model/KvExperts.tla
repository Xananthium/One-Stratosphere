---- MODULE KvExperts ----                                           \* synth: one SlotBlockPool and one verifier
\* synth: One scheduler. A bit covers any outstanding work of that kind
\* synth: until the last reader or prompt writer drains. Fenced destinations
\* synth: may grow and detach during unrelated work. Trim only at a drain.
\* synth: Track physical refs up to two, independent of slot and token order.
\* synth: missing counts promised growth, including the moving spare. cow
\* synth: charges one new page per queued shared id (last owner keeps it).
\* synth: Assume the caller supplies all claims and correctly fences KV writes.
\* synth: One fixed copy per depth, highest id first, in a single graph table.
\* synth: Model successful stream order and stop on a detected update failure.
\* synth: Excludes byte packing, adaptive content swaps, other cards, routing and progress.
EXTENDS Naturals, Sequences, FiniteSets                              \* synth: bounded blocks and ordered free list
CONSTANTS Blocks, Margin                                              \* synth: physical capacity and extra extension headroom
Ids == 0..(Blocks-1)                                                   \* synth: includes padding id
Kinds == {"decode","prompt"}                                         \* synth: independent drains
VARIABLES refs, free, lent, missing, cow, busy, mode, host, device, copied \* synth: scheduler and stream
pool == <<refs, free, lent>>                                          \* synth: block ownership
maps == <<mode, host, device, copied>>                                \* synth: resize transaction
vars == <<pool, missing, cow, busy, maps>>                            \* synth: complete state
Top(n) == [i \in 1..n |-> Blocks-i]                                   \* synth: physical destinations by depth
Available == Len(free) - lent                                         \* src: int available() const { return int(free.size()) - lent; }
Due == missing + Cardinality(cow)                                     \* synth: reservations and queued detach
Limit(slack) == IF slack > Margin THEN slack-Margin ELSE 0            \* src: // Leave another block per slot for ordinary extensions.
Init ==                                                               \* synth: empty pool before first bindings
    /\ refs = [i \in Ids |-> 0] /\ free = Top(Blocks) /\ lent = 0     \* src: std::iota(free.rbegin(), free.rend(), 0);
    /\ missing = 0 /\ cow = {} /\ busy = {}                           \* synth: no writes yet
    /\ mode = "open" /\ host = <<>> /\ device = <<>> /\ copied = 0   \* synth: table allocated and zeroed before capture

Prepare(n) ==                                                         \* synth: host edits the prefix, issues any H2D copies
    /\ busy = {}                                                      \* synth: no readers or prompt writes
    /\ mode' = "pending" /\ host' = Top(n)                            \* src: while (live && blocks() > limit) pointers[ordered[--live].index] = nullptr;
    /\ UNCHANGED <<pool, busy, device, copied>>                       \* synth: pool frozen through publication
Refill ==                                                             \* synth: boot or idle, cached blocks may remain
    /\ mode = "open" /\ Due = 0                                       \* synth: no outstanding admission
    /\ LET cap == Limit(Len(free)) IN                                 \* src: const int slack = need.empty() ? int(pool.free.size()) : int(-need[k]);
       \/ cap < lent /\ Prepare(cap)                                  \* synth: restore headroom after ordinary growth
       \/ \E n \in (lent+1)..(Blocks-1) :                             \* src: // Page zero also backs padding. Never lend it, even in an empty pool.
             /\ n <= cap                                              \* synth: any eligible placement cap
             /\ \A i \in (Blocks-n)..(Blocks-1) : refs[i] = 0         \* src: while (n < limit && n < int(refs.size()) && !refs[refs.size() - n - 1]) ++n;
             /\ Prepare(n)                                            \* synth: grow only into free space
    /\ UNCHANGED <<missing, cow>>                                     \* synth: no KV admission
Reserve(add, writes) ==                                               \* synth: skv_short including pending_write
    LET need == missing + add + Cardinality(cow \cup writes) IN        \* synth: include earlier reservations
    /\ mode = "open" /\ need > Due /\ need <= Len(free)              \* synth: only requests fitting physical capacity
    /\ missing' = missing + add /\ cow' = cow \cup writes             \* synth: authorize writes when open again
    /\ IF need > Available THEN Prepare(Limit(Len(free)-need))         \* synth: return enough pages before admission
       ELSE UNCHANGED <<pool, busy, maps>>                             \* synth: ordinary fast path
Shortage ==                                                           \* synth: oversized request, recall before ordinary reclamation
    /\ mode = "open" /\ lent > 0 /\ Prepare(0)                        \* src: if (recall && !skv_resize_experts(need, why)) return KvFit::failed;
    /\ UNCHANGED <<missing, cow>>                                     \* synth: demand not yet approved
Land ==                                                               \* synth: next expert payload reaches the device
    /\ mode = "pending" /\ copied < Len(host) /\ copied' = copied+1  \* src: return cudaMemcpyAsync(c.dst, c.src, c.bytes, cudaMemcpyHostToDevice, cs_) == cudaSuccess;
    /\ UNCHANGED <<pool, missing, cow, busy, mode, host, device>>     \* synth: pointers still hidden
Publish ==                                                            \* synth: stream-ordered upload and fence
    /\ mode = "pending" /\ copied >= Len(host)                        \* src: cudaStreamSynchronize(cs_) == cudaSuccess;
    /\ device' = host /\ mode' = "published"                          \* src: if (!publish()) return false;
    /\ UNCHANGED <<pool, missing, cow, busy, host, copied>>           \* synth: retired ids still withheld
Commit ==                                                             \* src: pool.lend(blocks());
    LET n == Len(host) IN                                             \* synth: last live depth
    /\ mode = "published" /\ mode' = "open" /\ lent' = n             \* src: lent = n;
    /\ free' = IF n > lent THEN Top(n) \o SelectSeq(free, LAMBDA i : i < Blocks-n) \* synth: erase suffix ids and prepend in descending order
               ELSE free                                              \* synth: on shrink only the count changes
    /\ copied' = n                                                    \* synth: forget retired bytes
    /\ UNCHANGED <<refs, missing, cow, busy, host, device>>           \* synth: no KV writes
Fail ==                                                               \* synth: stop before allocator reopens
    /\ mode = "pending" /\ mode' = "failed"                          \* src: if (!upload(c)) return false;
    /\ UNCHANGED <<pool, missing, cow, busy, host, device, copied>>   \* synth: no recovery in scope

Acquire(detach) ==                                                    \* synth: grow or copy one shared page
    LET id == free[Len(free)] IN                                      \* src: int id = free.back();
    /\ mode = "open" /\ Available > 0                                 \* src: if (!pool.available()) return false;
    /\ free' = SubSeq(free,1,Len(free)-1)                             \* src: free.pop_back();
    /\ IF detach THEN                                                 \* synth: queued or direct detach
          \E old \in Ids :                                            \* synth: one shared source
             /\ refs[old] = 2 /\ (old \in cow \/ Due = 0)            \* synth: direct attempt only without promises
             /\ refs' = [refs EXCEPT ![id] = 1, ![old] = 1]           \* src: pool.release(old);
             /\ cow' = cow \ {old} /\ missing' = missing              \* synth: pay the queued copy
       ELSE /\ missing > 0 \/ Due = 0                                 \* synth: reserved growth or direct attempt
            /\ refs' = [refs EXCEPT ![id] = 1]                        \* src: refs[id] = 1;
            /\ missing' = IF missing > 0 THEN missing-1 ELSE 0        \* synth: consume one promised page
            /\ UNCHANGED cow                                          \* synth: preserve queued detaches
    /\ UNCHANGED <<lent, busy, maps>>                                 \* synth: allocations cannot resize
ChangeRef(i) ==                                                       \* synth: link a sealed block or trim a slot
    /\ mode = "open" /\ busy = {} /\ refs[i] > 0 /\ i \notin cow     \* synth: unaffected by pending writes
    /\ \E n \in (IF refs[i] = 1 THEN {0,2} ELSE {1}) :               \* synth: one retain or release
          refs' = [refs EXCEPT ![i] = n]                              \* synth: update one count
    /\ free' = IF refs'[i] = 0 THEN Append(free,i) ELSE free          \* src: if (--refs[id] == 0) free.push_back(id);
    /\ UNCHANGED <<lent, missing, cow, busy, maps>>                   \* synth: no resize
Ring(n) ==                                                            \* synth: one merged grant below supplemental copies
    /\ mode = "open" /\ busy = {}                                    \* synth: settle prior readers first
    /\ n > lent /\ n < Blocks /\ n <= Limit(Len(free)-Due)           \* synth: no padding, reservations or growth margin
    /\ \A i \in (Blocks-n)..(Blocks-lent-1) : refs[i] = 0             \* synth: contiguous free extent
    /\ lent' = n /\ busy' = {"prompt"}                               \* src: void reserve() { pool->lend(depth); }
    /\ free' = Top(n) \o SelectSeq(free, LAMBDA i : i < Blocks-n)     \* synth: same free-list ordering as Commit
    /\ UNCHANGED <<refs, missing, cow, maps>>                         \* synth: graph table remains at expert depth
ReturnRing ==                                                         \* synth: completion or failed grant
    /\ mode = "open" /\ busy = {"prompt"} /\ lent > Len(device)      \* synth: reader and overlap drained
    /\ busy' = {} /\ lent' = Len(device)                              \* src: if (pool) pool->lend(previous);
    /\ UNCHANGED <<refs, free, missing, cow, maps>>                   \* synth: no copying
Toggle(k) ==                                                          \* synth: launch or drain the last work of a kind
    /\ mode = "open"                                                 \* synth: resize excludes dispatch
    /\ k # "prompt" \/ lent = Len(device)                            \* synth: a ring grant must use ReturnRing
    /\ busy' = IF k \in busy THEN busy \ {k} ELSE busy \cup {k}       \* synth: arbitrary overlap
    /\ UNCHANGED <<pool, missing, cow, maps>>                         \* synth: use current graph table
Next ==                                                               \* synth: scheduler interleavings
    \/ Refill \/ Land \/ Publish \/ Commit \/ Fail \/ Shortage        \* synth: resize
    \/ \E add \in 0..Len(free), writes \in SUBSET {i \in Ids : refs[i] = 2} : Reserve(add, writes) \* synth: new demand
    \/ Acquire(FALSE) \/ Acquire(TRUE)                                \* synth: ordinary growth and detach
    \/ \E i \in Ids : ChangeRef(i)                                    \* synth: trim or share
    \/ (\E n \in 1..Blocks : Ring(n)) \/ ReturnRing                   \* synth: short-lived staging
    \/ \E k \in Kinds : Toggle(k)                                     \* synth: decode and prompt activity
    \/ mode = "failed" /\ UNCHANGED vars                              \* synth: terminal failure
====                                                                  \* synth: end
