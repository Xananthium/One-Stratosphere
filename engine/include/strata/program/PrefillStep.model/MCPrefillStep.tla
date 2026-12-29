---------------------------- MODULE MCPrefillStep ----------------------------
EXTENDS PrefillStepSpec
\* Every pair of suffix lengths from zero to four, with or without a decode row.
Small == [q : [1..2 -> 0..4], budget : {3,6}, decode : 0..1, stages : {3},
          room : 1..3, cuts : {<<{},{}>>,<<{1,3},{2}>>}]
Case(q,decode,cuts) == [q |-> q, budget |-> 32768, decode |-> decode, stages |-> 3,
                         room |-> 11008, cuts |-> cuts]
Long == {[Case(<<32757>>,28,<<{}>>) EXCEPT !.budget = 3 * 11008],
         Case(<<90866,90714>>,16,<<{4000,14336},{8193}>>),
         Case(<<8192,8192,8192,8192,8192,8192,8192,8192>>,0,<<{},{},{},{},{},{},{},{}>>),
         Case(<<90000,36,90000>>,4,<<{},{},{ }>>), Case(<<24576>>,0,<<{}>>),
         Case(<<90000>>,0,<<{111,22222}>>),
         Case(<<4448>>,0,<<{4444}>>), Case(<<90000,90000>>,16,<<{16372},{32768}>>)}
Init == Start(Small \cup Long)
=============================================================================
