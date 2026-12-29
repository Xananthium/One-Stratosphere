------------------------------ MODULE PrefillStep ------------------------------
EXTENDS Integers, Sequences, FiniteSets
\* synth: Inputs are uncached lengths, total budget, verifier rows, devices,
\* synth: stage room for the final packing pass and relative checkpoint offsets per slot.
\* synth: The selected slots have writable KV. CUDA math, physical buffers and
\* synth: callback execution are outside this model. Each device retires in order.
Lo(a,b) == IF a < b THEN a ELSE b
Hi(a,b) == IF a > b THEN a ELSE b
Ceil(a,b) == (a+b-1) \div b
Tile(n) == 256 * Ceil(n,256)                  \* src: constexpr int64_t tile = 256;
RECURSIVE Total(_)
Total(v) == IF v = <<>> THEN 0 ELSE Head(v) + Total(Tail(v))
Zero(v) == [i \in DOMAIN v |-> 0]
MinIndex(q,S) == CHOOSE i \in S : \A j \in S : q[i] < q[j] \/ (q[i] = q[j] /\ i <= j)
RECURSIVE Fill(_,_,_,_,_)
Fill(q,S,b,pack,lead) == IF S = {} THEN Zero(q) ELSE
    LET i == MinIndex(q,S)                   \* src: return remaining[a] < remaining[b];
        room == b - (Cardinality(S) - 1)    \* src: const auto room = budget - (left - 1);
        n == IF pack /\ q[i] <= room THEN q[i]
             ELSE IF lead /\ Cardinality(S) > 1 /\ q[i] > room /\ room > 0
                  THEN Ceil(q[i],Ceil(q[i],room)) \* src: take[i] = 1 + (shortest - 1) / turns;
                  ELSE Lo(q[i],Ceil(b,Cardinality(S)))
    IN [Fill(q,S \ {i},b-n,pack,FALSE) EXCEPT ![i] = n]
Grant(w) ==
    LET q == w.q
        S == {i \in DOMAIN q : q[i] > 0}
        b == Hi(0,w.budget-w.decode)         \* src: int64_t budget = capacity - decoding;
    IN IF S = {} THEN Zero(q) ELSE
        LET fair == b \div Cardinality(S)
            first == q[MinIndex(q,S)]
            early == Total([i \in DOMAIN q |-> IF q[i] <= fair THEN q[i] ELSE Tile(first)])
        IN Fill(q,S,IF first < fair THEN Lo(b,early) ELSE b,first > fair,TRUE)
Cap(w,n) == Lo(w.room,Hi(4096,Tile(Ceil(n,w.stages)))) \* src: return std::min(capacity, std::max<int64_t>(4096, (share + 255) / 256 * 256));
Share(w,pos,g,parts,i) ==                  \* synth: One slot's target and checkpoint obligation.
    LET cuts == {t \in w.cuts[i] : pos[i] < t /\ t < g[i]}  \* src: const auto last = std::lower_bound(next, r.cuts.end(), r.end);
        ends == cuts \cup {g[i]}            \* synth: A grant can end before the next checkpoint.
        stop == CHOOSE t \in ends : \A u \in ends : t <= u
        fair == Lo(stop-pos[i],Ceil(g[i]-pos[i],parts))    \* src: s.fair = std::min(s.fair, distance);
        head == Hi(1,parts-Cardinality(cuts))  \* src: const int64_t parts = std::max<int64_t>(1, count - (last - next));
        fixed == IF cuts = {} THEN 0 ELSE Hi(fair,Ceil(stop-pos[i],head))  \* src: s.fixed = std::max(s.fair, divide(distance, parts));
    IN [fair |-> fair, fixed |-> fixed]
RECURSIVE Slice(_,_,_,_,_,_)
Slice(s,i,room,readers,spare,flex) ==       \* synth: Spare room after fixed slices and one row per flexible slot.
    IF i > Len(s) THEN <<>> ELSE
    LET v == s[i]
        later == readers - (IF v.fair > 0 THEN 1 ELSE 0)  \* src: --readers;
        scale == v.fair > 0 /\ v.fixed = 0 /\ spare >= 0 /\ flex > spare
        n == IF room = 0 \/ v.fair = 0 THEN 0 ELSE
             IF spare < 0 THEN Lo(v.fair,Hi(1,room-later))  \* src: n = std::min(s.fair, std::max<int64_t>(1, capacity - rows - readers));
             ELSE IF scale THEN 1 + ((spare * (v.fair-1)) \div flex)  \* src: n = 1 + room * (s.fair - 1) / flexible;
             ELSE Hi(v.fixed,v.fair)       \* src: int64_t n = s.fixed ? s.fixed : s.fair;
        free == IF scale THEN spare-(n-1) ELSE spare   \* src: room -= n - 1;
        rest == IF scale THEN flex-(v.fair-1) ELSE flex  \* src: flexible -= s.fair - 1;
    IN <<n>> \o Slice(s,i+1,room-n,later,free,rest)   \* src: rows += n;
Plus(a,b) == [i \in DOMAIN a |-> a[i]+b[i]]
RECURSIVE Pieces(_,_,_,_)
Pieces(w,g,pos,parts) == IF pos = g THEN <<>> ELSE
    LET s == [i \in DOMAIN g |-> Share(w,pos,g,parts,i)]  \* src: std::vector<Share> shares(ranges.size());
        live == {i \in DOMAIN g : g[i] > pos[i]}    \* src: ++readers;
        pinned == Total([i \in DOMAIN g |-> IF i \in live THEN Hi(1,s[i].fixed) ELSE 0])  \* src: reserved += s.fixed;
        flex == Total([i \in DOMAIN g |-> IF i \in live /\ s[i].fixed = 0 THEN s[i].fair-1 ELSE 0])  \* src: flexible += s.fair - 1;
        part == Slice(s,1,w.room,Cardinality(live),w.room-pinned,flex)
        after == Plus(pos,part)             \* src: r.pos += n;
        more == Hi(parts-1,Ceil(Total(g)-Total(after),w.room))  \* src: count = std::max(count - 1, divide(left, capacity));
    IN <<part>> \o Pieces(w,g,after,more)
Plan(w) == LET g == Grant(w) IN Pieces(w,g,Zero(g),Ceil(Total(g),Cap(w,Total(g))))
RECURSIVE Prefix(_,_,_)
Prefix(ps,init,n) == IF n = 0 THEN init ELSE Plus(ps[n],Prefix(ps,init,n-1))

VARIABLES w, ps, sent, retired, limit, phase, visible
vars == <<w,ps,sent,retired,limit,phase,visible>>
Start(inputs) ==
    /\ w \in inputs /\ ps = Plan(w)          \* synth: Fixed-plan case. Rolling.tla handles suffix replacement.
    /\ sent = 0 /\ limit = Len(ps) /\ phase = "open"
    /\ retired = [d \in 1..w.stages |-> 0] /\ visible = Zero(w.q)
Issue ==                                    \* src: if (!launch(sent)) return 0;
    /\ phase = "open" /\ sent < limit /\ sent' = sent+1
    /\ UNCHANGED <<w,ps,limit,retired,visible,phase>>
Interrupt ==                                \* src: if (sent && !closing && reschedule) closing = reschedule(sent);
    /\ phase = "open" /\ sent > 0 /\ sent < limit /\ limit' = sent
    /\ UNCHANGED <<w,ps,sent,retired,visible,phase>>
Retire(d) ==                                \* synth: Each piece must cross all devices before publication.
    /\ phase = "open" /\ retired[d] < (IF d = 1 THEN sent ELSE retired[d-1])
    /\ retired' = [retired EXCEPT ![d] = @+1]
    /\ UNCHANGED <<w,ps,sent,limit,visible,phase>>
Commit ==                                    \* src: if (tail != Tail::busy) return tail == Tail::drained ? sent : 0;
    /\ phase = "open" /\ sent = limit /\ retired[w.stages] = sent
    /\ visible' = Prefix(ps,Zero(w.q),sent)  \* src: for (size_t i = 0; i < issued; ++i) {
    /\ phase' = "done" /\ UNCHANGED <<w,ps,sent,limit,retired>>
Discard ==                                   \* synth: Failed launch or drain publishes no progress.
    /\ phase = "open" /\ phase' = "failed"
    /\ UNCHANGED <<w,ps,sent,limit,retired,visible>>
Next == Issue \/ Interrupt \/ (\E d \in 1..w.stages : Retire(d)) \/ Commit \/ Discard
        \/ (phase # "open" /\ UNCHANGED vars)
=============================================================================
