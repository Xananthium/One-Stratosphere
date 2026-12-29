---- MODULE MCRoutedStream ----
EXTENDS RoutedStream

Intent == INSTANCE RoutedStreamClients
SafeDrops == Intent!SafeDrops
ExactPrefix == Intent!ExactPrefix
BoundedCopies == Intent!BoundedCopies
RingOwnership == Intent!RingOwnership
ReleaseOwnership == Intent!ReleaseOwnership
BatchWait == Intent!BatchWait
====
