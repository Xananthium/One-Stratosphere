---- MODULE MCKvExperts ----
EXTENDS KvExperts
Intent == INSTANCE KvExpertsClients
Ownership == Intent!Ownership
Exclusive == Intent!Exclusive
Backing == Intent!Backing
Placement == Intent!Placement
Drained == Intent!Drained
Reserved == Intent!Reserved
Preserve == Intent!Preserve
====
