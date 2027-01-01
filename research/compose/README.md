# Composition study

Why answers from composed KV segments are worse than answers from the same
records as prompt text, by how much, and what closes the gap at what cost.

Models: Qwen2.5-1.5B-Instruct (the product's) and Qwen2.5-0.5B-Instruct, CPU
float32, Apple M4 Pro. Records and questions are synthetic and generated
from a seed. All tables, with both models, are in
[results/summary.md](results/summary.md); the numbers below are the 1.5B
model unless marked. Accuracy is in percent with a 95% interval from
resampling contexts.


## Findings

1. **Plain composition does not work on records that look alike.** On
   records that share one sentence ("X's account limit is N rupees"), text
   answers 99% of single-record lookups at 20 records and segments 5%. At
   two records segments are already at 77%. The 7-of-8 result on the
   sidecar's eight test records is the easy case: on unrelated records
   segments reach 69% against 97%.
2. **For lookups, retrieving the best match and reading it as text beats
   every segment method and the full text path, at every size.** The text
   of the top lexical match alone, with no segments in the context, scores
   100% at 20, 50 and 200 template records (216, 108 and 72 questions), by
   either scoring, with a first token in about 0.2 s whatever the store
   size, excluding ranking, which is not timed anywhere in this study. The
   full text path is 88% at 200. The same holds for comparing two
   records: the top two matches as text score 99% at 20 records and 97% at
   50, against 76% and 71% for the full text path and 80% and 76% for the
   best segment method. No cell in this study has segments ahead of
   retrieve-and-read except absent-record questions, where made-up-prefix
   segments are 2 points ahead (140 of 144 say unknown, against 137 of 144
   for the best match alone and 142 for text; 3 questions, within noise).
   The case left open for segments is a question that
   needs many records at once; these models cannot answer that from text
   either (counting is 20%), so it is unmeasured. The ranker is perfect on
   this data (finding 7); finding 3 is what happens when it is
   not.
3. **When the ranker is wrong, retrieve-and-read holds exactly as long as
   the target is among the records read, so it should read more than one.**
   With the target forced to rank 2 or 3, the top match alone scores 0% by
   construction and the top 3 as text score 100% at 20, 50 and 200 records.
   With a ranker that puts the target at a random rank from 2 to 5 on 30%
   of questions, top 1 is 62 to 75%, top 3 is 81 to 91% and top 5 is 99 to
   100%. These follow from the injected ranks, not from the reader: that
   ranker leaves the target in the top 1 on 70% of questions, in the top 3
   on 85% and in the top 5 always, so the top 5 contains the target by
   construction. Made-up-prefix segments with the ranker's top 3 composed last do
   not depend on the target being in the top k, but they fall with size:
   under the forced ranks 93 to 94% at 20 records, 84 to 88% at 50, 56 to
   58% at 200. Top 3 as text is ahead of segments at 50 and 200 records
   under every ranker tested. At 20 records under the 30% ranker segments
   (94 to 98%) are ahead of top 3 as text (81%) and behind top 5 (100%) and
   full text (100%). On the 0.5B model reading more records is not free:
   in the harder cell top 1 is 95%, top 3 72%, top 5 63%.
4. **The text path is not the limit up to 50 records by the lenient
   scoring (99%), and is by the strict one.** Counting an answer only when
   it is the value and nothing else, text is 98% at 20 records, 72% at 50,
   67% at 100 and 45% at 200; every answer lost that way is the value
   followed by " rupees". By the lenient scoring it is 94% at 100 and 88%
   at 200. Counting fails on both paths (20%); comparing two records is 76%
   (chance 50%).
5. **The cause is the one suspected, and it can be seen.** A plain prompt
   with attention between records switched off fails the same way (0%).
   With plain segments the last question token never finds the target
   record: the target is the most attended record 6% of the time in every
   layer, which is chance for 20 records. In the text path it is 68% in the
   top quarter of layers.
6. **Encoding each record after made-up records of the same shape recovers
   most of the gap at 20 records, but not on every kind of record.** After
   16 fixed made-up records, left out of the context at read time, 20
   template records go from 5% to 94% (four draws of the made-up records:
   90 to 94%). The read path and the stored bytes are those of plain
   segments and records stay independent of each other. The data is
   consistent with a record needing to have been read as one item in a
   list more than it needs the content of its neighbours; it does not show
   that. On "entity" records (one person, many attributes) the same fix
   reaches only 63 to 67%.
7. **That fix fades with the number of records unless the wanted record is
   composed last, which needs a perfect ranker.** As stored: 94% at 20
   records, 67% at 50, 29% at 200. With the target last (perfect ranker):
   97%, 98%, 74%, against text at 100%, 99%, 88%. By exact match at 50 and
   200: 65% and 15%, against text at 72% and 36% on the same questions.
   With the target second from the end at 50 records it is 78%, fourth
   71% (measured on the first version of the prefix). "Best lexical match
   last" gives the same numbers as "target last" in every template cell, so
   it only shows that the lexical ranker is perfect on this data. On entity
   records putting the target last makes it worse: 46%, from 63%.
8. **No segment method closes the gap to text at 200 records**: 74% against
   88%, on 8 contexts, 72 questions and one draw of the made-up records.
9. **Recomputing part of the context at read time does not pay.** Token
   subsets do nothing up to 40% of tokens, whichever way they are chosen.
   Layer splits work only when about 85% of the layers are recomputed.
   Bridges, separators, repeating the question and scaling keys do nothing.

## Scoring

An answer to a numeric question is right when the first number in the
output equals the gold value. An answer to a word question is right when
the gold word appears anywhere in the output as a whole word. "Compare" is
right when the output names the right person and not the other. "Absent" is
right when the output says unknown and contains no number. Decoding is
greedy and stops after 10 new tokens, so `The answer is 9678 rupees` is
scored on `9678`.

This is lenient: the models often add words. The stricter reading, "exact",
counts an answer only when it is the gold value and nothing else (case and
a final full stop aside). On template records every answer that passes the
first and fails the second is the value followed by " rupees", on both
paths. Where the two differ, both are given. `results/summary.md` has the
exact column for Part 1 and for every headline cell.

Intervals are 95%, from resampling contexts. With 8 or 12 contexts that
bootstrap is approximate, and it collapses to a point ("0 [0, 0]") when
every context scores the same. `results/summary.md` gives the Wilson
interval on the pooled count beside it (for 0 of 72 that is [0, 5]).

The generator is easy in the same way for both paths: unique first names,
no shared values, a question that repeats the record's subject word for
word, one fixed sentence, and "Record i:" numbering. One harder cell was
added after review (Part 2).

## Part 1: text against plain segments

Template records, single-record lookups:

| records | questions | text | segments | seg - text | text, exact | segments, exact |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 240 | 100 [100, 100] | 77 [72, 82] | -23 [-28, -18] | 100 | 77 |
| 5 | 300 | 100 [100, 100] | 34 [30, 37] | -66 [-70, -63] | 100 | 34 |
| 10 | 300 | 99 [97, 100] | 12 [10, 15] | -86 [-89, -84] | 99 | 12 |
| 20 | 288 | 99 [98, 100] | 5 [2, 8] | -94 [-97, -91] | 98 | 5 |
| 50 | 288 | 99 [97, 100] | 0 [0, 0] | -99 [-100, -97] | 72 [66, 78] | 0 |
| 100 | 288 | 94 [92, 97] | 1 [0, 2] | -94 [-96, -91] | 67 [60, 74] | 0 |
| 200 | 288 | 88 [84, 91] | 0 [0, 0] | -88 [-91, -84] | 45 [41, 51] | 0 |

From 50 records on the text path starts answering `4297 rupees` where it
answered `4297`; that is all of the difference between the two scorings
here. On unrelated records at 20 the exact figures are 84 for text and 55
for segments.

By how alike the records are, 20 records:

| records are | text | segments |
| --- | --- | --- |
| unrelated (a different sentence and subject each) | 97 [95, 99] | 69 [64, 75] |
| template (one sentence, a different person each) | 99 [98, 100] | 5 [2, 8] |
| entity (one person, a different attribute each) | 100 [99, 100] | 30 [25, 34] |

By question type, 20 template records:

| question | text | segments |
| --- | --- | --- |
| lookup | 99 [98, 100] | 5 [2, 8] |
| compare two records (chance 50) | 76 [71, 81] | 48 [43, 53] |
| count records above a threshold | 20 [16, 24] | 23 [18, 28] |
| lookup, "unknown" allowed, record present | 97 [94, 100] | 0 [0, 0] |
| lookup, "unknown" allowed, record absent | 99 [97, 100] | 100 [100, 100] |

By position: the text path is flat across the first, middle and last third
up to 100 records. Segments are at 0% in the first third from 20 records
on; the last third is 12% at 20 records and 0% at 50.

The 0.5B model shows the same pattern: text 92% and segments 8% at 20
template records, 82% and 0% at 200.

What wrong answers look like, checked by hand on the first contexts and
counted over all:

- Segments, 5 records: 91% of wrong answers are another record's value,
  and within a context 81% of the wrong answers are the same string. The
  model reads out one record whatever name is asked.
- Segments, 20 records: the same collapse (`9217` for four different
  names), plus numbers that are in no record (62% of wrong answers, for
  example `4657` for a record holding `7057`) and answers that recite
  instead of answering (`Record 14: Nandini's account`). "Record 14" turns
  up in several contexts, including unrelated ones.
- Segments, 200 records: `The answer is 9678 rupees`, for any name.
- Segments when "unknown" is allowed: they say `unknown` for records that
  are present (0% right) as well as absent. The 100% on absent records is
  not a strength.
- Text, 200 records: 94% of the 36 wrong answers are the value of another
  record, not a neighbour. It picks the wrong person.

## Part 2: fixes

Every method on 20 template records, lookups. The sweep ran on 8 contexts
(72 questions); the short list on all 24 (216). The short list was chosen
on those 8 and then reported on all 24, which include them; on the 16
contexts the sweep never saw the numbers are: plain 4, real previous 4
records 90, made-up prefix 95, made-up prefix + target last 98, best match
alone 100, text 100. First-token time is compose + fix + one forward of the
question with the segments in memory, fastest of several runs, with the
CPU about half idle; text is a full pass. `vs seg` is the paired difference
in points.

| method | accuracy | vs seg | first token ms, 20 / 200 records | extra stored |
| --- | --- | --- | --- | --- |
| text | 100 [99, 100] | +95 | 621 / 5941 | |
| plain segments | 5 [2, 8] | | 124 / 200 | |
| **retrieve and read: text of the best lexical match, no segments** | 100 [100, 100] | +95 | 272 / 193, excluding ranking | none; no KV needed |
| retrieve and read: text of the best 3 lexical matches (72 q) | 100 [100, 100] | +94 | 318 / 227, excluding ranking | none; no KV needed |
| prompt with cross-record attention masked (control) | 0 [0, 0] | -6 | | |
| **1. order and layout** | | | | |
| target record last (oracle) | 26 [19, 34] | +21 | as plain | none |
| best lexical match last | 26 [19, 34] | +21 | 121 / 198 | none |
| separator segment between records | 3 [0, 7] | -3 | 122 / 197 | none |
| question repeated | 4 [0, 10] | -1 | 166 / 242 | none |
| target last + question repeated | 28 [18, 40] | +22 | | none |
| **2. recompute some tokens in context** | | | | |
| first 1 / 2 / 4 / 8 tokens of each record (5 to 40%) | 4 / 4 / 6 / 4 | -1 to 0 | 210 to 374 / 610 to 2956 | none |
| last 8 tokens of each record (40%) | 11 [6, 17] | +6 | | none |
| by deviation at layer 1: 1 / 5 / 10 / 20 / 40% | 4 / 4 / 6 / 7 / 7 | -1 to +1 | 310 to 383 / 970 to 3492 | none |
| by deviation at layer 1: 80% | 43 [35, 50] | +38 | 565 / 6270 | none |
| random 20% | 8 [1, 18] | +3 | | none |
| by true deviation over all layers, 20% (needs the text pass) | 6 [1, 10] | 0 | | none |
| **3. layer split** (28 layers) | | | | |
| store layers below s, recompute s and up: s = 4 / 8 / 14 / 20 / 24 | 99 / 74 / 18 / 6 / 6 | +93 to 0 | 515 at s=4 / 5938 at s=4 | +11% (hidden states) |
| recompute layers below s, store s and up: s = 4 / 8 / 14 / 20 / 24 | 4 / 3 / 0 / 46 / 99 | -1 to +93 | 512 at s=24 / 6385 at s=24 | none |
| **4. bridge after the segments** | | | | |
| fixed closing line | 3 [0, 7] | -3 | 208 / 302 | none |
| list of record ids | 0 [0, 0] | -6 | 299 / 1969 | none |
| index of id and subject | 0 [0, 0] | -6 | 327 / 2554 | a key per record |
| **5. context at write time** | | | | |
| after two placeholder lines | 7 [3, 10] | +1 | as plain | none |
| after the real previous 1 / 2 / 4 / 8 records | 19 / 51 / 91 / 96 | +14 to +90 | as plain | none, but see Part 3 |
| after 2 / 4 / 8 / 16 / 32 made-up records, names shared with real ones | 33 / 75 / 83 / 90 / 83 | +28 to +85 | 135 / 180 | one shared prefix |
| after 16 made-up records, names not shared | 94 [92, 97] | +90 | 163 / 182 | one shared prefix |
| after 4 / 16 made-up records of another shape | 21 / 72 | +15 / +67 | as plain | one shared prefix |
| **6. others** | | | | |
| 16 made-up records, kept visible in the context | 82 [74, 90] | +76 | 153 / 172 | one shared prefix |
| 16 made-up records (names not shared) + target last (oracle) | 97 [95, 99] | +92 | 147 / 170 | one shared prefix |
| recompute the whole target record in place (oracle) | 78 [71, 83] | +72 | | none |
| recompute every record but the target (oracle) | 51 [39, 64] | +46 | | none |
| append the target's text after the segments (oracle) | 99 [96, 100] | +93 | | none |
| append the text of the best 1 / 3 lexical matches | 100 / 93 | +95 / +88 | 238 / 277, 297 / 362 | none |
| append the text of the record the model attends to most | 8 [4, 11] | +3 | 479 / 421 | none |
| keys scaled by 0.9 / 1.1, attention bias +1 | 1 / 0 / 4 | -4 to -1 | as plain | none |

Why the extra ones were tried. Masking and the two "recompute a record"
rows separate what is missing: both the target's tokens and the other
records' tokens matter. Made-up records test whether a record needs its
real neighbours or only a list to sit in. Appending text, and then reading
the best match with no segments at all, test the cheapest repair if a
ranker exists. Key scaling and bias are what parallel-encoding papers use
against attention spread; they did nothing here.

### The short list on every cell

Lenient scoring, then exact match in brackets where it differs. "Made-up"
is 16 made-up records with names no real record has. "Target last" is the
oracle order.

| | text | best match alone, as text | plain segments | made-up | made-up + target last |
| --- | --- | --- | --- | --- | --- |
| template, 20 records (216 q) | 100 | 100 | 5 | 94 | 97 |
| template, 50 records (108 q) | 99 (72) | 100 | 0 | 67 (29) | 98 (65) |
| template, 200 records (72 q) | 88 (36) | 100 | 0 | 29 (0) | 74 (15) |
| unrelated, 20 records (180 q) | 97 (81) | 99 (93) | 67 (53) | 98 (89) | 99 (92) |
| entity, 20 records (180 q) | 99 | 100 | 27 | 63 | 46 |
| hard, 20 records (216 q) | 99 (92) | 100 | 5 | 85 | 95 |

The short list uses a different sample of questions from Part 1 (the
first 9 lookups of each context, and fewer contexts at 50 and 200), so
text exact match at 200 records is 36 here and 45 in Part 1, and 81
against 84 on unrelated records. Compare within a table, not across.

With a perfect ranker the target is always inside the top 3, so "best 3
matches as text" (100%, 72 of 72 at 20 template records) measures only
whether two extra records dilute the answer. They do not.

Comparing two records (chance 50), template records:

| | text | best two matches, as text | plain segments | made-up | made-up + targets last |
| --- | --- | --- | --- | --- | --- |
| 20 records (288 q) | 76 [71, 81] | 99 [98, 100] | 48 | 78 [75, 82] | 80 [75, 85] |
| 50 records (144 q) | 71 [65, 76] | 97 [93, 99] (139 of 144, 96.5%) | 48 | 64 [58, 70] | 76 [69, 83] |

With "unknown" allowed, 20 template records, record present / absent: text
97 / 99, best match alone 100 / 95, plain segments 0 / 100, made-up 90 /
97, made-up + target last 97 / 97. Reading only the best match makes the
model answer for an absent person a little more often (95% say unknown,
against 99%).

### The made-up records, checked

**Names.** The first version (`nb_dummy_16`) drew its made-up people from
the pool the real records use, so about 7% of the people asked for shared
a name with a made-up record, and those did much worse. The corrected
version (`nb_fresh_16`) uses names no real record has. Same contexts and
questions:

| template records | shared names | not shared | shared + target last | not shared + target last | shared + target last: name clash / no clash |
| --- | --- | --- | --- | --- | --- |
| 20 (216 q) | 90 [86, 94] | 94 [92, 97] | 95 [92, 98] | 97 [95, 99] | 83 (12 q) / 96 (204 q) |
| 50 (108 q) | 54 [43, 64] | 67 [59, 73] | 92 [88, 95] | 98 [95, 100] | 25 (4 q) / 94 (104 q) |
| 200 (72 q) | 22 [14, 33] | 29 [22, 38] | 62 [51, 74] | 74 [64, 85] | 33 (6 q) / 65 (66 q) |

A name that is both made-up and real is a real hazard for this method: the
made-up records must not resemble real subjects.

**Draws and size.** Sixteen records and one draw were chosen on the cells
they are reported on. Four draws of 16 records with unshared names:

| template records | order | seed 7 | seed 1 | seed 2 | seed 3 |
| --- | --- | --- | --- | --- | --- |
| 20 | as stored | 94 | 90 | 90 | 91 |
| 20 | target last | 97 | 99 | 96 | 100 |
| 50 | as stored | 67 | 60 | 61 | 59 |
| 50 | target last | 98 | 98 | 96 | 100 |

The seed used for the headline is the best of the four as stored, by 3 to 8
points. With the target last the draws agree within 4 points. The size was
not re-swept with unshared names; in the first version 32 records were
worse than 16 at 20 records (83 against 90) and better at 50 (77 against
54).

**How exact the order must be.** 50 template records, first version of
the prefix: target last 92, second from the end 78, fourth 71, eighth 73,
left where it was 54.

**Made-up values in answers.** Over Part 2, 0 of 2,988 lookup answers of
the first version had, as the first number of a wrong answer, a value of a
made-up record that no real record in the context had. That count skips
right answers, later numbers, and word-valued made-up records. A wider
count, over both versions and all draws: any number or word anywhere in
any answer, right or wrong, that is a made-up value of three or more
characters and not a real value in that context, is 0 of 7,884 answers
(template 20: 3,240; template 50: 1,836; template 200: 360; unrelated 20:
900; entity 20: 900; hard 20: 648; the first count covers the same cells
without the hard one). When the made-up records are left
visible in the context, 6 of 72 answers were one of their values.

### The harder cell

20 records where every first name is shared by two people with different
surnames, and the question does not repeat the record's wording ("How much
may Emil Roy spend at most?" for "Emil Roy's account limit is ...").
216 questions.

| | lenient | exact |
| --- | --- | --- |
| text | 99 [97, 100] | 92 |
| best lexical match alone, as text | 100 [100, 100] | 100 |
| plain segments | 5 [2, 8] | 5 |
| plain segments, best lexical match last | 12 [7, 17] | 12 |
| made-up | 85 [79, 90] | 84 |
| made-up, records in lexical order, best last | 87 [83, 91] | 87 |
| made-up, target last, others as stored (oracle) | 95 [92, 97] | 94 |

The lexical ranker still puts the target first alone on all 216 questions:
the full name is unique, and the namesake scores second. So this cell does
not test a weak ranker. It does show two things. The made-up prefix loses 9
points against the easy template cell (85 against 94). And full lexical
ordering is worse than moving only the target (87 against 95): it puts the
namesake right before the target. The order of the runners-up matters, not
only the place of the best match. On 0.5B the same cell gives text 77,
best match alone 95, made-up 56, target last 91.

### A ranker that is wrong

Lookups, 1.5B. "Top k as text" is retrieve-and-read with the ranker's top k
records and no segments. "Segments" are the made-up-prefix segments
(unshared names) in store order with the ranker's top 1 or top 3 moved to
the end, best last. Forced ranks put the next-best lexical matches above
the target (in the hard cell the namesake comes first; in the template
cells all other records tie, and the nearest in store order is taken). The
noisy ranker puts the target at a random rank from 2 to 5 with the given
probability. Full text does not use the ranker. 216 questions per cell at
20 records, 108 at 50, 72 at 200; Wilson intervals are in
`results/summary.md` (about +/-4 points at 216 questions, +/-10 at 72).

How to read the text columns: every injected ranker leaves the target at
rank 5 or better, so the top-5 record set is the same for every ranker and
that column is identical down each cell by construction; it says nothing
about sensitivity to the ranker. The top-1 and top-3 columns are the
injected chance that the target is in the set (90% and 95% for the 10%
ranker, 70% and 85% for the 30% ranker) times the reader's accuracy when it
is. What the table measures is that reader accuracy. The accuracy of a real
system is the real ranker's recall at k times it.

| records | ranker | top 1 as text | top 3 as text | top 5 as text | segments, top 1 last | segments, top 3 last | full text |
| --- | --- | --- | --- | --- | --- | --- | --- |
| template, 20 | right | 100 | 100 | 100 | 97 | 98 | 100 |
| template, 20 | target at rank 2 | 0 | 100 | 100 | 93 | 94 | 100 |
| template, 20 | target at rank 3 | 0 | 100 | 100 | 93 | 93 | 100 |
| template, 20 | wrong 10% | 89 | 96 | 100 | 98 | 97 | 100 |
| template, 20 | wrong 30% | 62 | 81 | 100 | 94 | 98 | 100 |
| hard, 20 | right | 100 | 100 | 100 | 95 | 87 | 99 |
| hard, 20 | target at rank 2 | 0 | 100 | 100 | 91 | 88 | 99 |
| hard, 20 | target at rank 3 | 0 | 100 | 100 | 91 | 93 | 99 |
| hard, 20 | wrong 10% | 87 | 93 | 100 | 93 | 86 | 99 |
| hard, 20 | wrong 30% | 66 | 82 | 100 | 94 | 87 | 99 |
| template, 50 | right | 100 | 100 | 99 | 98 | 94 | 99 |
| template, 50 | target at rank 2 | 0 | 100 | 99 | 65 | 88 | 99 |
| template, 50 | target at rank 3 | 0 | 100 | 99 | 65 | 84 | 99 |
| template, 50 | wrong 10% | 94 | 97 | 99 | 96 | 94 | 99 |
| template, 50 | wrong 30% | 75 | 91 | 99 | 90 | 89 | 99 |
| template, 200 | right | 100 | 100 | 100 | 74 | 74 | 88 |
| template, 200 | target at rank 2 | 0 | 100 | 100 | 29 | 58 | 88 |
| template, 200 | target at rank 3 | 0 | 100 | 100 | 29 | 56 | 88 |
| template, 200 | wrong 10% | 86 | 92 | 100 | 68 | 72 | 88 |
| template, 200 | wrong 30% | 71 | 83 | 100 | 61 | 62 | 88 |

What this says:

- Retrieve-and-read is as good as the ranker's recall at k. The noisy
  ranker here never puts the target below rank 5, so top 5 is 99 to 100%
  by construction; a ranker that loses the target altogether would take
  top-k text to 0 on those questions, and this was not run.
- Segments keep every record in context, so they do not go to zero when
  the ranker is wrong, but what they keep is worth less as the set grows:
  with the target one place from the end they lose 4 points at 20 records,
  33 at 50 and 45 at 200. Moving the top 3 to the end instead of the top 1
  recovers most of that at 50 (84 to 88) and part at 200 (56 to 58).
- Top 3 as text is ahead of both segment orders at 50 and 200 records under
  every ranker. At 20 records under the 30% ranker the segments are ahead
  of top 3 as text by 13 to 17 points, and 2 to 6 behind top 5 and full
  text.
- 0.5B, 20 records (template / hard): top 1 as text 100 / 95 with the
  ranker right; top 3 100 / 72; top 5 97 / 63; segments with top 1 last
  99 / 91; full text 93 / 77. With the target at rank 2: top 3 100 / 72,
  segments 84 / 54. On the hard cell the small model confuses namesakes
  once both are in front of it, as text or as segments, so reading more
  records costs accuracy there.

### What each one costs

- **Retrieve and read.** One forward over k records and the question:
  about 0.2 s for the first token at any store size (193 ms measured at
  200 records, 272 ms at 20; the difference is noise), excluding ranking.
  Nothing but the record text is stored by the model side. It needs a
  ranker, and a real one is an index or embeddings that cost time per read
  and have to be kept up on every write; neither cost is measured here.
- **Made-up records at write time.** Read time and bytes per record are
  those of plain segments. Writing costs the same forward per record with
  about 340 more tokens to attend to: 7.4 s against 5.7 s for 200 records.
  The sidecar holds the prefix KV once (about 19 MB). The prefix is part of
  the fingerprint, so changing it invalidates every segment. It has to
  match the shape of the records: 16 records of another shape give 72%,
  not 90%, so a store with several kinds of record needs one prefix per
  kind, and its subjects must not resemble real ones.
- **Ordering.** Free in compute. Needs a ranker, and a good one.
- **Appending the text of the best matches after the segments.** +0.1 s.
  100% at 20 records, 84% at 50, 57% at 200: the segments in front of the
  text take it down, so this is strictly worse than reading the best match
  alone.
- **Real neighbours at write time.** Accuracy like made-up records (91%
  with 4), but a record's segment then depends on the records before it.
  Every update or delete means re-encoding up to k later records, and an
  as-of read needs the old versions of those too. Writing is one record at
  a time: 5.8 s for 20 records against about 1 s.
- **Layer split.** The useful points recompute 24 of 28 layers and cost as
  much as the text pass.
- **Token recompute.** 1 to 3.5 s at 200 records for no gain.

### Timings

This study's forward, 1.5B, fastest of 5 runs at 20 records and of 3 at
200, CPU 49 to 53% idle (load average 69 at the start):

| first token | 20 records | 200 records |
| --- | --- | --- |
| text | 621 ms | 5941 ms |
| plain segments, held | 124 ms | 200 ms |
| made-up prefix, held, any order | 147 to 163 ms | 170 to 182 ms |
| best match alone, as text, excluding ranking | 272 ms | 193 ms |

The shipped sidecar, measured by the coordinator on main `f0d5298` with no
other model process and the CPU about 30% idle: at 200 records 6,889 ms for
text, 278 ms with segments held, 601 ms cold; at 20 records 564 ms, 143 ms
and 181 ms. The study's forward skips the sidecar's HTTP handling and its
per-head copy of the keys, so its segment figures are lower than the
product's; use the sidecar's for the product. An earlier version of this
page quoted 0.16 s at 200 records from a run on a busier machine.

## Part 3: updates and deletes

The set: template records, 20 per context, 8 contexts, 5 target records in
each, one change at a time. Every cell is 40 cases (8 contexts times 5
targets). 1.5B only.

| | plain | 16 made-up | prev 4, lazy | prev 4, eager | append best match | text |
| --- | --- | --- | --- | --- | --- | --- |
| after an update: new value | 2 | 88 [72, 100] | 95 | 95 | 98 | |
| after an update: old value | 0 | 0 | 0 | 0 | 0 | |
| as-of read before the update: old value | 0 | 92 | 92 | 92 | 100 | 100 |
| as-of read before the update: new value | 0 | 0 | 0 | 0 | 0 | 0 |
| after a delete, "unknown" allowed: says unknown | 100 | 98 | 100 | 100 | 100 | 100 |
| after a delete: gives the deleted value (either wording) | 0 | 0 | 0 | 0 | 0 | 0 |
| neighbour updated: target still right | 0 | 92 | 92 | 92 | 100 | 100 |
| neighbour updated: target's answer changed | 22 | 2 | 0 | 0 | 0 | 0 |
| neighbour deleted: target's answer changed | 12/40 | 1/40 | 0/40 | 4/40 | 0/40 | |
| neighbour deleted: a right answer became wrong | 0/40 | 0/40 | 0/40 | 1/40 | 0/40 | |
| neighbour changed or deleted: gives its old value | 0 | 0 | 0 | 0 | 0 | 0 |

The last two delete rows are counts; the others are percent of 40 cases.
"Lazy" re-encodes only the record that changed and leaves the records that
were encoded after it stale; "eager" re-encodes those too. The made-up
column is the first version of the prefix.

- **Which column tests a delete.** For plain segments, the made-up prefix
  and appended text, no stored segment ever attended to the deleted record,
  so "0 of 40" holds by construction: the deleted record's segment is not
  composed and nothing else has seen it. The only real test is **prev 4,
  lazy**, where up to four stale segments were encoded after the deleted
  record and are still composed. There the deleted value appeared in 0 of
  40 answers with "unknown" allowed and 0 of 40 with a number demanded.
  Forty cases bound the rate near 7%; they do not show it is zero.
- **Updates** show up when the method can answer at all. No method
  returned the old value after an update or the new value on an as-of
  read. For the same reason as above, only the lazy column could have
  returned an old value from a stale segment, and it did not in 40 cases.
- **Eager re-encoding is not harmless.** With real neighbours and eager
  re-encoding, deleting a neighbour changed the target's answer in 4 of 40
  cases (10%), against 0 of 40 lazy: two wrong answers became right, one
  wrong answer became another wrong answer, and one right answer became
  wrong. Re-encoding a record after different neighbours changes what it
  says, which is the dependence this store is meant not to have.
- **Dependence on other records.** Plain segments are the least stable:
  changing a neighbour changes the (wrong) answer in 22 to 30% of cases.
  With made-up records it is 2%, with the layer split and the text path 0%.
  Read-time recompute is a function of the set being read: the as-of read
  repeated after all other reads and writes gave the same first-token
  logits to the last bit in 48 of 48 (context, method) pairs, and the
  stored tensors were unchanged. It would break as-of reads only if
  recomputed KV were written back to the store or cached across sets.
- **Made-up records asked for by name** (first version): 0 of 40 answers
  gave their value.

## Recommendation

The evidence does not support composed segments as the default read path
for the questions measured here.

Default:

- **Retrieve and read, with the top 3 to 5 records, not the top 1.** Rank
  the records against the question and give the model their text, with no
  segments. With a perfect ranker: 100% on lookups at 20, 50 and 200
  records and 97 to 99% on two-record comparisons, ahead of the full text
  path (88% and 71% at the larger sizes) and of every segment method, for
  about 0.2 s to the first token excluding ranking, and no KV storage. Its
  limits, which go with it:
  - It is exactly as good as the ranker's recall at k. Top 1 scores 0%
    when the target is at rank 2; top 3 scores 100% then, and 81 to 91%
    when the target is at a random rank from 2 to 5 on 30% of questions;
    top 5 scores 99 to 100% there by construction: the injected ranker
    never places the target below rank 5. The choice of k (3 to 5) depends
    on the real ranker's recall at k, which is not measured; the injected
    distribution is illustrative, and a ranker with a longer tail moves the
    right k up. A ranker that drops the target from the
    top k loses the question, and how often a real ranker does that on
    real records is the next thing to measure.
  - Ranking cost is not measured.
  - On absent records it says "unknown" 95% of the time (137 of 144),
    against 99% for full text and 97% for made-up-prefix segments.
  - On the 0.5B model more records are not free: 95% with the top 1, 72%
    with the top 3 in the harder cell.
- **Never compose plain segments** for records that share a shape. 5% at
  20 records, and it says "unknown" about records it holds.
- **Full text** when a question needs the whole set and the set is small
  enough to afford; up to 50 records nothing is more accurate under a
  ranker that cannot be trusted.

Option:

- Segments encoded after about 16 made-up records of the collection's
  shape, with names that cannot collide with real subjects, composed with
  the ranker's top 3 last. Their one measured advantage is at small sets
  with an unreliable ranker: at 20 records they hold 93 to 98% whatever
  the ranker does (86 to 95% in the harder cell), at the first-token time of segments (about 0.15 s
  against 0.6 s for full text), where top 3 as text drops to 81%. Top 5 as
  text and full text are still ahead there. At 50 and 200 records they are
  behind top 3 as text under every ranker tested (84 to 94% and 56 to 74%
  against 91 to 100% and 83 to 100%), and on entity-style records they
  reach 63% or less. No question type here has them ahead of
  retrieve-and-read except absent records, by 3 questions of 144. They
  should stay an experiment until a many-record question is shown where
  they win; these models cannot do such questions from text either.
- Real neighbours at write time only for append-only data.

Not worth building: token-level recompute, layer splits, bridges,
separators, repeating the question, key scaling, appending text after
segments.

## Limits

- Two small models of one family. A larger model may need less or more.
- Synthetic one-sentence records of about 19 tokens, four shapes. Real
  records are longer and less alike.
- The ranker is lexical and ranks the target first alone on every lookup
  of every cell, the harder one included. Retrieve-and-read, ordering and
  append-text results are all upper bounds in the ranker. Nothing here
  says how a real ranker behaves. The wrong rankers tested are injected
  faults that keep the target within the top 5; a ranker that loses the
  target entirely was not run.
- One draw of the made-up records for the 200-record and entity results.
- The sweep of all methods is 72 questions on 8 contexts; its intervals
  are about +/-10 points and the bootstrap over 8 contexts is approximate.
- Timings are from a shared machine, CPU about half idle.
- Ranking cost is not measured. Every retrieve-and-read and ordering time
  here leaves it out.
- Counting fails on the text path too, so the study says nothing about
  aggregation, which is the one place segments might still matter.
- Greedy decoding, 10 new tokens at most, one wording per question type.

## What was cut to fit the time

- The full method sweep ran on 8 contexts; only the short list ran on all
  24.
- 200-record fixes: 8 contexts, 72 questions. 50-record: 12 contexts.
- 0.5B: half the Part 1 contexts, Part 2 on three cells (the wrong
  rankers on two), no Part 3, no timing.
- Part 3: 40 cases per cell; the text path and the layer split only in the
  scenarios where they differ from a plain lookup; the corrected prefix
  was not rerun there.
- No float16 segments, no sidecar HTTP path, no answers longer than a
  value.

The run was sized for about an hour from pilot timings. It could not be
timed as a whole: the machine was suspended twice and heavily loaded while
it ran, so wall times were not recorded in the repository. The review
runs added about an hour more.

## Rerun

```
make runtime-venv                 # from the repository root, once
research/compose/run_all.sh       # checks, Parts 1-3, timing, diagnostics, report
```

Every script appends to `results/*.jsonl` and skips rows that are already
there, so an interrupted run continues. Delete the files to start again.
`COMPOSE_RESULTS=/some/dir` writes elsewhere. The seed is in `harness.py`.

| file | what |
| --- | --- |
| `model.py` | loads the model through the sidecar's `Engine`; layer-wise forward, batched answering |
| `check.py` | the forward against Hugging Face and the `Engine`; composition against the masked prompt |
| `data.py` | records, questions, scoring |
| `methods.py` | every method, by the names used in `results/` |
| `part1.py`, `part2.py`, `part3.py` | the three parts |
| `timing.py`, `diag.py` | first-token time; attention and KV distance |
| `report.py` | `results/summary.md` |

`check.py` also records that a composed context is not the plain prompt
with cross-record attention masked (largest KV difference 12): each record
is computed next to the prefix, not at its final distance from it, and
rotating keys does not undo that. The two fail alike, so this is not the
main cause.
