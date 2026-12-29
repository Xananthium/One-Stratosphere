---- MODULE MCResidentPrefix ----
EXTENDS ResidentPrefix
Intent == INSTANCE ResidentPrefixClients
Exclusive == Intent!Exclusive
Backing == Intent!Backing
Stable == Intent!Stable
Plans == Intent!Plans
Consumers == Intent!Consumers
Retired == Intent!Retired
====
