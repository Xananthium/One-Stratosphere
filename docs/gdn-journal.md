# Deferred GDN updates during decode

The optional journal runs on the packed CUDA path for multi-stage piped MTP
serving with 16 key heads, 48 value heads and head width 128. It needs CUDA
12.4 or later. Set `STRATA_GDN_EXPIRY=1` to enable it. Leave it unset to
keep the dense verifier. The on-disk conversation format stays dense.

## How it works

Each slot and GDN layer has one journal per value head. The first accepted
group uses the dense recurrence and records its squared Frobenius norm.
Subsequent groups log accepted keys, values, gates and beta. Proposed rows
can see earlier proposals from the same group. Rejected writes and their
feedback never enter the journal. Audit scheduling counts proposals.

For a write with decay a, key k, value v and strength b, the query q can read
the updated state directly. The write contributes `c v`, where `c = b dot(q,k)`.
Replace q with `a (q - c k)` and continue backwards. When the remaining query
is small enough we can skip the whole older state. Otherwise we multiply
the remaining query by the frozen matrix. Either path can omit a value from
one read while keeping the key and the value available to all future reads.

If E bounds the squared norm before the write, then
`a² E + b ||v||² / (2 - b ||k||²)` bounds it afterwards for nonnegative b
and positive denominator. This follows by maximizing the energy change over
the previous key projection. At a read boundary the remaining contribution
has norm at most `||q|| sqrt(E)`. Charge an omitted value `|c| ||v||`.
Their sum must fit `tolerance * 128 * sqrt(eps)`. This uses the query
scaling and the Lipschitz bound for RMS normalization in real arithmetic.
Floating-point error is measured separately against the dense recurrence
in the CUDA test. This local limit says nothing about later layers or tokens.

An accepted group that would overflow 48 rows folds the entire history
and the accepted group into the frozen matrix in the original arithmetic
order. The same replay runs before a dense consumer, including prefill
and checkpoint export. Once all writes are folded, the journal can be
cleared. Replacing a slot with a saved state discards its old journal.

## Learning and memory

Every head starts eligible. A cycle with no avoided checkpoint reads returns
that head to dense updates for 48 accepted rows. Repeated unsuccessful trials
increase that interval up to 192 rows. A productive trial resets the backoff.
This tunes computation. The reserved memory stays allocated for retrials.

| Environment setting | Default | Effect |
| --- | --- | --- |
| STRATA_GDN_TOLERANCE | 0.01 | Maximum local pre-gain RMS distance, in (0, 2] |
| STRATA_GDN_CAPACITY | 48 | Maximum depth for a new omission decision, 1 through 48 |
| STRATA_GDN_AUDIT | 64 | Period in proposed reads per head for full comparisons |
| STRATA_GDN_PROFILE | unset | Private model-specific filename prefix for feedback |

Sampled reads also evaluate the complete reverse calculation including
the checkpoint. Errors above half the current threshold tighten it. Eight
productive low-error samples undo one halving. The minimum is one eighth
of the configured threshold. Counters and controller state are saved every
30 seconds and on clean shutdown, partitioned by device and layer range.
Use a separate prefix for each model and serving process. No token IDs,
activations or request data enter the profile.

The journal costs 2,396,928 bytes per slot per GDN layer, plus temporary
measurements per proposal. It is allocated before automatic expert-cache
sizing so it competes with resident experts. A smaller expert cache can
increase host transfers. Compare total accepted tokens per second and
client latency at equal stream counts before drawing conclusions.

## Checks

Run `./tools/check` and build the CUDA test targets `gdn_journal_test`,
`indexed_gdn_test` and `replay_prefix_test`. The journal regression uses
mixed slot boundaries, rejected and partial runs, zero decay, dense
cooldown and retry, captured graphs and a byte comparison after flush.
