---- MODULE ResidentPrefix ----                                   \* synth: generate.cpp and core/verify.cpp
\* synth: Deferred replay with a synchronous adaptive tier. Model the ordered B callback
\* synth: with arbitrary delay. Direct B is the zero-delay case. Model one host dispatcher.
\* synth: One mutable slot per card. The owner is expert 1 or 2, zero denotes a miss
\* synth: in a table or prompt scratch in a slot. Each card reads its own table slice.
\* synth: pending tracks cards with outstanding slots for either a loan or an adaptive swap.
\* synth: Reusable groups route one tracked row to their own number on every card.
\* synth: Gather selects GPU planning per stage. For each miss choose a CPU or
\* synth: eligible mapped expert. Abstract share arithmetic and assume immutable
\* synth: registered source bytes until Close. Ring publication includes the ID,
\* synth: activation and assignment. Both streams may complete in either order.
\* synth: One ring per stage. Any waiting group may take a free stage. Ignore dispatch priority.
\* synth: Other rows, routing arithmetic, graph capture, commits,
\* synth: CPU work and kernel execution are abstract. Gaps allow arbitrary delay.
\* synth: Assume successful stream ordering and fences. Model detected copy/upload
\* synth: errors through failure return only. No fairness, retry or fault recovery.
EXTENDS Naturals                                                  \* synth: finite counters
CONSTANTS Cards, Gather                                           \* synth: pipeline depth and mapped stages
Stages == 1..Cards                                                \* synth: one verifier per card
Groups == {1,2}                                                   \* synth: overlapping windows
VARIABLES mode, host, mirror, bytes, target, pending, cursor, win \* synth: residency and window state
maps == <<mode, host, mirror, bytes, target, pending, cursor>>    \* synth: residency state
vars == <<maps, win>>                                             \* synth: all variables
Idle == [pc |-> "idle"]                                           \* synth: group free for reuse
Empty == [g \in Groups |-> Idle]                                  \* synth: no outstanding verdict
Drained == \A g \in Groups : win[g].pc = "idle"                   \* src: auto pipe_inflight = [&] { for (const PGroup& x : pg) if (x.inflight) return true; return false; };
Init ==                                                           \* synth: after initial uploads
    /\ host \in [Stages -> {1,2}] /\ mirror = host /\ bytes = host \* synth: all initial placements
    /\ mode = "run" /\ target = host /\ pending = {} /\ cursor = 1 \* synth: no mutation
    /\ win = Empty                                                \* synth: pipeline idle

Take(changed, loan) ==                                            \* synth: lend workspace or begin a swap round
    /\ mode = "run" /\ Drained                                    \* src: if (!pipe_drain()) return 1;
    /\ host' = [s \in Stages |-> IF s \in changed THEN 0 ELSE host[s]] \* src: host_res[i] = strata::core::kNotResident;
    /\ target' = [s \in Stages |-> IF loan \/ s \notin changed    \* src: p.lent.emplace_back((int32_t) i, host_res[i]);
                                   THEN host[s] ELSE 3-host[s]]   \* synth: the other expert replaces the victim
    /\ mode' = IF loan THEN "hide" ELSE "swap"                    \* synth: loans upload misses first, swaps first wait for events
    /\ pending' = changed                                         \* synth: slots to refill or swap
    /\ UNCHANGED <<cursor, mirror, bytes, win>>                   \* synth: copies have not landed
Refresh ==                                                        \* src: const cudaError_t e = res_put(st->d_res);
    /\ mode \in {"hide", "publish"}                               \* synth: sequential synchronous table uploads
    /\ mirror' = [mirror EXCEPT ![cursor] = host[cursor]]         \* src: return e != cudaSuccess ? e : cudaStreamSynchronize(nullptr);
    /\ cursor' = IF cursor = Cards THEN 1 ELSE cursor+1           \* synth: visit all cards
    /\ mode' = IF cursor < Cards THEN mode                        \* synth: admission still closed
               ELSE IF mode = "hide" THEN "prompt" ELSE "run"     \* src: if (!publish()) return false;
    /\ UNCHANGED <<host, bytes, target, pending, win>>            \* synth: no slot write
Scratch ==                                                        \* synth: prompt can overwrite all borrowed slots
    /\ mode = "prompt" /\ bytes # host                            \* synth: rolling reuse makes no further visible change
    /\ bytes' = host                                              \* synth: zero marks scratch, untouched slots keep their expert
    /\ UNCHANGED <<mode, host, mirror, target, pending, cursor, win>> \* synth: concurrent decode continues
Refill ==                                                         \* synth: join the prompt reader before starting refill
    /\ mode = "prompt" /\ Drained /\ mode' = "refill"             \* src: const bool drained = pump_ok && pipe_drain();
    /\ UNCHANGED <<host, mirror, bytes, target, pending, cursor, win>> \* synth: copies in flight, entries still missing
Land(s) ==                                                        \* synth: any card can finish first
    /\ mode \in {"refill", "swap"} /\ s \in pending               \* synth: submitted refill or adaptive copy
    /\ bytes' = [bytes EXCEPT ![s] = target[s]]                   \* src: if (!p.cache->fill_slot(slot, blob, stream, why, (int64_t)bytes)) return false;
    /\ pending' = pending \ {s}                                   \* synth: whole card completed
    /\ UNCHANGED <<mode, host, mirror, target, cursor, win>>      \* synth: no table publication
Join ==                                                           \* synth: reader completion can lag the last card
    /\ mode = "refill" /\ pending = {} /\ mode' = "drain"         \* src: done.store(true, std::memory_order_release);
    /\ UNCHANGED <<host, mirror, bytes, target, pending, cursor, win>> \* synth: only handoffs from here until publication
Restore ==                                                        \* synth: apply_pending(true) or return_workspace
    /\ mode \in {"drain", "swap"} /\ pending = {}                 \* src: if (copy == cudaSuccess && st->adapt_live) copy = landed(st->adapt_ev);
    /\ Drained                                                    \* src: const bool drained = pump_ok && pipe_drain();
    /\ host' = target /\ mode' = "publish"                        \* src: for (const auto& [i, slot] : p.lent) table[i] = slot;
    /\ UNCHANGED <<mirror, bytes, target, cursor, pending, win>>  \* synth: mirrors still need updating
Fail ==                                                           \* synth: stop on detected copy or upload error
    /\ mode \in {"refill", "drain", "swap", "hide", "publish"} /\ Drained \* synth: observe failure when the caller checks completion
    /\ mode' = "failed"                                           \* src: if (!apply_pending(true)) return false;
    /\ UNCHANGED <<host, mirror, bytes, target, cursor, pending, win>> \* synth: leave any partial uploads in place

Busy(g) == win[g].pc \notin {"idle", "queued"}                    \* synth: a stage owns the window
Free(s) == \A g \in Groups : Busy(g) => win[g].stage # s          \* src: if (stage_group[(size_t) k] >= 0) continue;
Plan(row, complete) == [row |-> row, full |-> complete]           \* synth: distinguish a prefix from the host plan
Ring(s, view) ==                                                  \* synth: reset stage storage before replay
    [stage |-> s, view |-> view, flag |-> 0, b |-> 0,             \* synth: b tracks B retirement or mapped staging completion
     pc |-> IF s \in Gather THEN "route" ELSE "ring",             \* synth: host-plan path starts at publication
     mapped |-> Plan(0,FALSE), plan |-> Plan(0,FALSE),            \* synth: no assignment or plan
     hits |-> 3, staged |-> 3, cpu |-> 3]                         \* synth: 3 unwritten, 0 no row, 1 or 2 expert ID
Launch(g) ==                                                      \* synth: new group on the first stage
    /\ win[g].pc = "idle" /\ Free(1)                              \* synth: group and stage available
    /\ mode \in {"run", "prompt", "refill"}                       \* src: if (resident_first && !pending.empty()) {
    /\ win' = [win EXCEPT ![g] = Ring(1, host)]                   \* synth: record launch view across all handoffs
Handoff(g, w) ==                                                  \* synth: later stages can start during a drain
    /\ w.pc = "queued" /\ Free(w.stage)                           \* src: if (stage_group[(size_t) k] >= 0) continue;
    /\ win' = [win EXCEPT ![g] = Ring(w.stage, w.view)]           \* src: stage_group[(size_t) k] = pick;
Poll(g, w) ==                                                     \* synth: compute and copy streams retired
    /\ w.pc = "done" /\ w.flag = 4 /\ w.b = 2                     \* src: if (qc == cudaErrorNotReady) return 0;
    /\ win' = [win EXCEPT ![g] = IF w.stage = Cards THEN Idle     \* src: G.inflight = false;
               ELSE [pc |-> "queued", stage |-> w.stage+1, view |-> w.view]] \* src: if (k + 1 < n_pipe) { G.stage = k + 1; G.since = pipe_tick; continue; }

Hit(g, owner) == IF owner = g THEN g ELSE 0                       \* synth: projection of the resident entries
Serve(g, w) ==                                                    \* synth: single pool owner from claim through release
    \/ /\ w.flag = 0 /\ w.pc \notin {"route", "built"}            \* synth: wait for the fenced sequence
       /\ \A j \in Groups : Busy(j) => win[j].flag \notin 1..3    \* synth: another stage may already own the pool
       /\ IF w.stage \in Gather                                   \* synth: consume the GPU assignment, no A
          THEN win' = [win EXCEPT ![g].flag = 1]                  \* synth: claim this ring
          ELSE win' = [win EXCEPT ![g].mapped = Plan(Hit(g, host[w.stage]),TRUE), \* synth: host plan
                                  ![g].flag = 1]                  \* src: if (P.publish) P.publish(P.ctx);
    \/ /\ w.flag = 1                                              \* synth: continue serving this ring
       /\ IF w.stage \in Gather                                   \* synth: CPU rows and accounting complete, no B
          THEN win' = [win EXCEPT ![g].flag = 2,                  \* synth: includes all-hit rings
                     ![g].cpu = IF w.mapped.kind = "cpu" THEN w.mapped.id ELSE 0] \* synth: only CPU misses
          ELSE win' = [win EXCEPT ![g].flag = 2]                  \* src: v->raise_flag_b_ordered(want);   // copy_used_ is set: the host function runs after this group's uploads
    \/ /\ w.flag = 2                                              \* synth: CPU rows finished
       /\ win' = [win EXCEPT ![g].flag = 3]                       \* src: *(volatile uint32_t*) h_flag_ = want;
    \/ /\ w.flag = 3                                              \* synth: release the host dispatcher
       /\ win' = [win EXCEPT ![g].flag = 4]                       \* src: b_k_.fetch_add(1, std::memory_order_release);
CopyStream(g, w) ==                                               \* synth: ordered completion independent of CPU rows
    /\ w.flag >= 2 /\ w.b < 2                                     \* synth: 0 pending, 1 flag B visible, 2 stream retired
    /\ win' = [win EXCEPT ![g].b = @+1]                           \* src: flag_raise_max(s->flag, s->value);
GatherPlan(g, w) ==                                               \* synth: proposed deferred graph
    \/ /\ w.pc = "route"                                          \* synth: full plan on the GPU
       /\ LET hit == Hit(g, mirror[w.stage]) IN                   \* synth: stage-local table
          \E fetch \in (IF hit = 0 THEN {0,g} ELSE {0}) :         \* synth: arbitrary eligible PCIe subset
              win' = [win EXCEPT ![g].pc = "built",               \* synth: resident and PCIe groups
                  ![g].plan = [row |-> hit, pcie |-> fetch]]      \* synth: pointer identities before rebase
    \/ /\ w.pc = "built"                                          \* synth: publish payload then fork staging and resident work
       /\ win' = [win EXCEPT ![g].pc = "ring",                    \* synth: system-fenced sequence
          ![g].mapped = [id |-> g, kind |-> IF w.plan.row = g THEN "gpu" \* synth: distinct host assignment
                    ELSE IF w.plan.pcie = g THEN "pcie" ELSE "cpu"]] \* synth: CPU receives the miss decision
    \/ /\ w.pc \in {"ring", "resident"} /\ w.b = 0                \* synth: independent gather into dedicated staging
       /\ win' = [win EXCEPT ![g].staged = w.plan.pcie, ![g].b = 2] \* synth: copy and rebase complete
    \/ /\ w.pc = "resident" /\ w.b = 2                            \* synth: join both streams before shared scratch reuse
       /\ win' = [win EXCEPT ![g].pc = "pcie"]                    \* synth: PCIe grouped compute
HostPlan(g, w) ==                                                 \* synth: same compute stream, independent of Serve
    \/ /\ w.pc = "ring"                                           \* synth: scan without waiting on flag A
       /\ win' = [win EXCEPT ![g].pc = "prefix",                  \* src: if (early_hits)
                             ![g].plan = Plan(Hit(g, mirror[w.stage]),FALSE)] \* src: const bool emit = Prefix ? slot >= 0 : tid < n;
    \/ /\ w.pc = "resident" /\ w.flag >= 1                        \* src: wait_flag_ge(m_flagA_, ring, cs);              // the pool published this group's GPU plan
       /\ win' = [win EXCEPT ![g].pc = "full", ![g].plan = w.mapped] \* src: copy_i32_from_mapped(pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, cs);
    \/ /\ w.pc = "full" /\ w.b >= 1                               \* src: else wait_flag_ge(m_flagB_, ring, cs);                 // the PCIe share is in staging (DMA) or mapped
       /\ win' = [win EXCEPT ![g].pc = "pcie"]                    \* src: grouped(p_ptr2, p_start2, p_counts + 2, kPcieGroupRows, hit_out, false);
Compute(g, w) ==                                                  \* synth: both paths use the same grouped scratch and final C
    \/ /\ w.pc = (IF w.stage \in Gather THEN "ring" ELSE "prefix") \* synth: resident computation completes
       /\ win' = [win EXCEPT ![g].pc = "resident",                \* synth: record the expert actually read
                             ![g].hits = IF w.plan.row = 0 THEN 0 ELSE bytes[w.stage]] \* synth: slot dereference
    \/ /\ w.pc = "pcie" /\ w.flag >= 3                            \* src: wait_flag_ge(m_flag_, ring, cs);           // the CPU's share is in the mapped rows
       /\ win' = [win EXCEPT ![g].pc = "done"]                    \* synth: copy CPU rows, mask and combine
Window(g) ==                                                      \* synth: one step of any actor
    LET w == win[g] IN                                            \* synth: local window before step
    /\ UNCHANGED maps                                             \* synth: no in-window admission
    /\ (Launch(g) \/ Handoff(g,w) \/ Poll(g,w)                    \* synth: scheduler
        \/ (Busy(g) /\ (Serve(g,w) \/ Compute(g,w)                \* synth: host and device proceed independently
            \/ IF w.stage \in Gather THEN GatherPlan(g,w)         \* synth: no A/B dependency
               ELSE HostPlan(g,w) \/ CopyStream(g,w))))           \* synth: ordered B callback
Close ==                                                          \* synth: release the registered arena and plan storage
    /\ Gather # {} /\ mode = "run" /\ Drained                     \* synth: only after all users retire
    /\ mode' = "closed"                                           \* synth: no new admission
    /\ UNCHANGED <<host, mirror, bytes, target, cursor, pending, win>> \* synth: no in-flight references
Next ==                                                           \* synth: all interleavings
    IF mode \in {"failed", "closed"} THEN UNCHANGED vars          \* synth: terminal
    ELSE \/ \E g \in Groups : Window(g)                           \* synth: decode
         \/ \E affected \in (SUBSET Stages) \ {{}} :              \* synth: one or several cards affected
                \E loan \in BOOLEAN : Take(affected, loan)        \* synth: swap also covers pending copies inherited before launch
         \/ Refresh \/ Scratch \/ Refill \/ Join \/ Restore \/ Fail \/ Close \* synth: residency management
         \/ \E s \in Stages : Land(s)                             \* synth: independent completion
====                                                              \* synth: end
