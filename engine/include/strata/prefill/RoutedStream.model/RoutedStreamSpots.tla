---- MODULE RoutedStreamSpots ----
EXTENDS RoutedStream

\* One staged entry followed by three unused direct entries. Reveal before the first poll.
SpotInit == Init /\ kind = <<2, 0, 0, 0>>
SpotNext == IF known THEN Next ELSE UNCHANGED inputs /\ Reveal

\* With a dropped suffix the first pair waits on position one. The second has no event.
DroppedSuffix == []((k = 4 => prefix = <<1, 1, 1, 1>>) /\
                    (batch[2] = 2 /\ batch[1] = 0 => batch[3] = 1) /\
                    (batch[2] = 4 /\ batch[1] = 2 => batch[3] = 0))

\* Cancellation after the first enqueue can leave work in flight and no visible prefix.
UnpublishedCopy == []((phase = "stop" /\ sent = <<1>> /\ k = 0) => batch = <<0, 0, 0>>)
====
