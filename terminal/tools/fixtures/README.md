# History benchmark fixture

`history.json.gz` contains eight UTF-8 strings from the public documentation
and C++ sources of `Xananthium/Strata-Concurrent` on the `slot-elastic-havok`
branch at commit `c79856aae4b34d85a2fee0164d0e04ed226066d7`. Each string
wraps a 32,640-token excerpt in a synthetic writing prompt. The client joins
three consecutive excerpts per request, wrapping at the end of the list.
The gzip header omits the filename and timestamp.

Copyright (c) 2026 Niko1221 and the Strata contributors.
Distributed under the [MIT license](../../../LICENSE).
