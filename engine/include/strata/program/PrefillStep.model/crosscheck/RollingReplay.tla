------------------------- MODULE RollingReplay -------------------------
EXTENDS RollingSpec, Traces, TLC

VARIABLES id, pos
trace == traces[id]
ReplayInit == /\ id \in DOMAIN traces /\ pos = 0 /\ Start(trace.initial)

\* Downstream completion and caller cleanup do not generate controller callbacks.
ReplayNext ==
    /\ id' = id
    /\ \/ /\ (Finish \/ Join)
          /\ pos' = pos
       \/ /\ pos < Len(trace.steps)
          /\ Callback
          /\ pos' = pos+1
          /\ <<event',pieces',issued'>> = trace.steps[pos+1]

\* Accept only after matching the whole callback history and the return value.
ReachedEnd == (Terminal /\ pos = Len(trace.steps) /\ Len(visible) = trace.committed)
              => PrintT(<<"accepted",id>>)
=========================================================================
