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
2. **The text path is not the limit** up to 50 records (99%). It drops to
   94% at 100 and 88% at 200. It is the limit for counting (20% for text
   and for segments) and partly for comparing two records (76%, chance is
   50%), so those say little about composition.
3. **The cause is the one suspected, and it can be seen.** A plain prompt
   with attention between records switched off fails the same way (0%).
   With plain segments the last question token never finds the target
   record: the target is the most attended record 6% of the time in every
   layer, which is chance for 20 records. In the text path it is 68% in the
   top quarter of layers.
4. **Most of what a record needs from the others is not their content, it
   is having been read as one item in a list.** Encoding each record after
   16 fixed, made-up records of the same shape, and leaving those out of
   the context at read time, takes 20 template records from 5% to 90%
   (`nb_dummy_16`). The question token finds the target again (72%). The
   read path and the stored bytes are the same as plain segments, and
   records stay independent of each other.
5. **That fix fades with the number of records unless the wanted record is
   composed last.** 90% at 20 records, 54% at 50, 22% at 200. With the
   target last: 95%, 92%, 62%, against text at 99%, 99%, 88%. Reordering is
   free for segments, but it needs something to rank the records.
6. **Nothing tested closes the gap at 200 records.** The best segment
   result there is 62% against 88% for text.
7. **Recomputing part of the context at read time does not pay.** Token
   subsets do nothing up to 40% of tokens, whichever way they are chosen.
   Layer splits work only when about 85% of the layers are recomputed.
   Bridges, separators, repeating the question and scaling keys do nothing.

## Part 1: text against plain segments

Template records, single-record lookups:

| records | questions | text | segments | seg - text |
| --- | --- | --- | --- | --- |
| 2 | 240 | 100 [100, 100] | 77 [72, 82] | -23 [-28, -18] |
| 5 | 300 | 100 [100, 100] | 34 [30, 37] | -66 [-70, -63] |
| 10 | 300 | 99 [97, 100] | 12 [10, 15] | -86 [-89, -84] |
| 20 | 288 | 99 [98, 100] | 5 [2, 8] | -94 [-97, -91] |
| 50 | 288 | 99 [97, 100] | 0 [0, 0] | -99 [-100, -97] |
| 100 | 288 | 94 [92, 97] | 1 [0, 2] | -94 [-96, -91] |
| 200 | 288 | 88 [84, 91] | 0 [0, 0] | -88 [-91, -84] |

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

Every method on 20 template records (lookups; 72 questions, or 216 for the
short list). First-token time is compose + fix + one forward of the
question with the segments in memory, fastest of several runs; text is a
full pass. `vs seg` is the paired difference in points.

| method | accuracy | vs seg | first token ms, 20 / 200 records | extra stored |
| --- | --- | --- | --- | --- |
| text | 100 [99, 100] | +95 | 688 / 6097 | |
| plain segments | 5 [2, 8] | | 135 / 200 | |
| prompt with cross-record attention masked (control) | 0 [0, 0] | -6 | | |
| **1. order and layout** | | | | |
| target record last (oracle) | 26 [19, 34] | +21 | as plain | none |
| best lexical match last | 26 [19, 34] | +21 | 135 / 188 | none |
| separator segment between records | 3 [0, 7] | -3 | 142 / 201 | none |
| question repeated | 4 [0, 10] | -1 | 189 / 249 | none |
| target last + question repeated | 28 [18, 40] | +22 | | none |
| **2. recompute some tokens in context** | | | | |
| first 1 / 2 / 4 / 8 tokens of each record (5 to 40%) | 4 / 4 / 6 / 4 | -1 to 0 | 233 to 370 / 613 to 2944 | none |
| last 8 tokens of each record (40%) | 11 [6, 17] | +6 | | none |
| by deviation at layer 1: 1 / 5 / 10 / 20 / 40% | 4 / 4 / 6 / 7 / 7 | -1 to +1 | 279 to 546 / 1005 to 3262 | none |
| by deviation at layer 1: 80% | 43 [35, 50] | +38 | 614 / 6214 | none |
| random 20% | 8 [1, 18] | +3 | | none |
| by true deviation over all layers, 20% (needs the text pass) | 6 [1, 10] | 0 | | none |
| **3. layer split** (28 layers) | | | | |
| store layers below s, recompute s and up: s = 4 / 8 / 14 / 20 / 24 | 99 / 74 / 18 / 6 / 6 | +93 to 0 | 531 to 191 / 5406 to 1088 | +11% (hidden states) |
| recompute layers below s, store s and up: s = 4 / 8 / 14 / 20 / 24 | 4 / 3 / 0 / 46 / 99 | -1 to +93 | 205 to 546 / 1004 to 5341 | none |
| **4. bridge after the segments** | | | | |
| fixed closing line | 3 [0, 7] | -3 | 225 / 310 | none |
| list of record ids | 0 [0, 0] | -6 | 302 / 1758 | none |
| index of id and subject | 0 [0, 0] | -6 | 327 / 2444 | a key per record |
| **5. context at write time** | | | | |
| after two placeholder lines | 7 [3, 10] | +1 | as plain | none |
| after the real previous 1 / 2 / 4 / 8 records | 19 / 51 / 91 / 96 | +14 to +90 | as plain | none, but see Part 3 |
| after 2 / 4 / 8 / 16 / 32 made-up records of the same shape | 33 / 75 / 83 / 90 / 83 | +28 to +85 | 130 / 161 | one shared prefix |
| after 4 / 16 made-up records of another shape | 21 / 72 | +15 / +67 | as plain | one shared prefix |
| **6. others** | | | | |
| 16 made-up records, kept visible in the context | 82 [74, 90] | +76 | 141 / 184 | one shared prefix |
| 16 made-up records + target last (oracle) | 95 [92, 98] | +90 | as plain | one shared prefix |
| 16 made-up records + best lexical match last | 95 [92, 98] | +90 | 123 / 161 | one shared prefix |
| recompute the whole target record in place (oracle) | 78 [71, 83] | +72 | | none |
| recompute every record but the target (oracle) | 51 [39, 64] | +46 | | none |
| append the target's text after the segments (oracle) | 99 [96, 100] | +93 | | none |
| append the text of the best 1 / 3 lexical matches | 100 / 93 | +95 / +88 | 222 / 318, 261 / 387 | none |
| append the text of the record the model attends to most | 8 [4, 11] | +3 | 336 / 398 | none |
| only the target's text, no segments (oracle) | 100 [100, 100] | +94 | | |
| keys scaled by 0.9 / 1.1, attention bias +1 | 1 / 0 / 4 | -4 to -1 | as plain | none |

Why the extra ones were tried. Masking and the two "recompute a record"
rows separate what is missing: both the target's tokens and the other
records' tokens matter. Made-up records test whether a record needs its
real neighbours or only a list to sit in. Appending text tests the cheapest
repair if a ranker exists. Key scaling and bias are what parallel-encoding
papers use against attention spread; they did nothing here.

The short list on the other cells:

| | text | plain segments | 16 made-up | 16 made-up + target last | 16 made-up + lexical last | append best match's text |
| --- | --- | --- | --- | --- | --- | --- |
| unrelated, 20 records (180 q) | 97 [94, 99] | 67 [62, 73] | 96 [93, 98] | 97 [94, 99] | 97 [95, 99] | 97 [95, 99] |
| entity, 20 records (180 q) | 99 [98, 100] | 27 [21, 34] | 67 [60, 74] | 58 [49, 67] | 57 [49, 64] | 100 [100, 100] |
| template, 50 records (108 q) | 99 [97, 100] | 0 [0, 0] | 54 [43, 64] | 92 [88, 95] | 92 [88, 95] | 84 [81, 88] |
| template, 200 records (72 q) | 88 [82, 93] | 0 [0, 0] | 22 [14, 33] | 62 [51, 74] | 62 [51, 74] | 57 [43, 71] |

Other question types, 20 template records: comparing two records 76 (text)
/ 48 (plain) / 76 (16 made-up); present-with-unknown-allowed 97 / 0 / 83,
and 92 with lexical ordering; absent 99 / 100 / 99.

How exact the ordering must be, 50 template records with 16 made-up
records at write time: target last 92, second from the end 78, fourth 71,
eighth 73, left where it was 54.

The lexical ranker puts the target last on every question of this set,
because the question repeats the record's subject word for word. Treat the
"lexical last" rows as the result with a perfect ranker.

0.5B, 20 template records: text 93, plain 8, 16 made-up 81, with the
target last 96, previous 4 real records 84, token recompute at 40% 7,
recomputing the lower 17 of 24 layers 94.

### What each one costs

- **Made-up records at write time.** Read time and bytes per record are
  those of plain segments (161 ms against 200 ms at 200 records; the
  difference is noise). Writing costs the same forward per record with
  about 340 more tokens to attend to: 6.2 s against 5.5 s for 200 records.
  The sidecar holds the prefix KV once (about 19 MB). The prefix is part of
  the fingerprint, so changing it invalidates every segment. It has to
  match the shape of the records: 16 records of another shape give 72%,
  not 90%, so a store with several kinds of record needs one prefix per
  kind. On "entity" records, where the made-up records are about another
  person with other attributes, it reaches only 67%.
- **Ordering.** Free in compute. Needs a ranker, which the store does not
  have today.
- **Appending the text of the best matches.** One forward over k records
  at read time: +90 ms at 20 records and +120 ms at 200 for one record. It
  needs the same ranker and the record text. With a ranker this good the
  text of the best match alone, without any segment, also scores 100%, so
  on lookups the segments add nothing to it; at 200 records they take it
  down to 57%.
- **Real neighbours at write time.** Accuracy like made-up records (91%
  with 4), but a record's segment then depends on the records before it.
  Every update or delete means re-encoding up to k later records, and an
  as-of read needs the old versions of those too. Writing is one record at
  a time: 6.8 s for 20 records against 0.9 s.
- **Layer split.** The useful points recompute 24 of 28 layers and cost
  5.3 s at 200 records against 6.1 s for text.
- **Token recompute.** 1 to 3 s at 200 records for no gain.

## Part 3: updates and deletes

20 template records, 8 contexts, 5 target records each, 40 cases per cell.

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
| neighbour deleted: target's answer changed | 30 | 2 | 0 | 10 | 0 | |
| neighbour changed or deleted: gives its old value | 0 | 0 | 0 | 0 | 0 | 0 |

"Lazy" re-encodes only the record that changed and leaves the records that
were encoded after it stale; "eager" re-encodes those too.

- **Updates** show up when the method can answer at all; no method
  returned the old value after an update or the new value on an as-of
  read, in 40 cases each.
- **Deletes.** No answer contained a deleted value: 0 of 40 per method
  with "unknown" allowed and 0 of 40 with a number demanded. That includes
  segments that were encoded after the deleted record and not re-encoded.
  With 40 cases this bounds the rate at roughly 7%, it does not show it is
  zero. The hidden made-up records did not leak either: asked for by name,
  0 of 40 answers gave their value, and over Part 2, 0 of 2988 answers was
  a made-up value. When the made-up records are left visible in the
  context, 6 of 72 answers were one of their values, so they should stay
  hidden.
- **Dependence on other records.** Plain segments are the least stable:
  changing a neighbour changes the (wrong) answer in 22 to 30% of cases.
  With made-up records it is 2%, with the layer split and the text path 0%.
  Read-time recompute is a function of the set being read: the as-of read
  repeated after all other reads and writes gave the same first-token
  logits to the last bit in 48 of 48 (context, method) pairs, and the
  stored tensors were unchanged. It would break as-of reads only if
  recomputed KV were written back to the store or cached across sets.

## Recommendation

Default:

- Stop composing plain segments for records that share a shape. It is
  wrong 95% of the time at 20 records and it says "unknown" about records
  it holds.
- Encode every record after a fixed prefix of about 16 made-up records of
  the collection's shape, hidden at read time, and compose the records in
  relevance order with the best match last. 95% at 20 records, 92% at 50,
  62% at 200 against text at 99%, 99%, 88%, at the first-token time of
  plain segments (0.16 s against 6.1 s at 200). Those figures assume a
  perfect ranker; with the target second from the end the 50-record figure
  is 78%.
- Fall back to the text path when the context is small enough to afford
  it or the answer matters. Up to about 50 records nothing else matches it.

Options:

- Append the text of the top-k records after the segments. +0.1 s, 100% at
  20 records, 84% at 50, 57% at 200. If lookups are the workload, sending
  only the top-k text is simpler and as accurate.
- Real neighbours at write time, only for append-only data.

Not worth building: token-level recompute, layer splits, bridges,
separators, repeating the question, key scaling.

## Limits

- Two small models of one family. A larger model may need less or more.
- Synthetic one-sentence records of about 19 tokens, three shapes. Real
  records are longer and less alike; the "unrelated" row suggests the gap
  is smaller there, and the made-up prefix was only tested where the
  shape is known.
- The ranker is lexical and perfect on this data. The ordering and
  append-text results are upper bounds.
- CPU timings from a machine that was running other heavy jobs (load
  average in the hundreds). Times are the fastest of 3 to 5 runs; the
  text-to-segment ratio (6.1 s to 0.2 s) matches the sidecar's own
  measurement, single figures can be off.
- Counting and, partly, comparing fail on the text path too, so the study
  says nothing about aggregation.
- Greedy decoding, 10 new tokens at most, one wording per question type.

## What was cut to fit the time

- The full method sweep ran on 8 contexts (72 questions); only the short
  list ran on all 24 (216). Sweep intervals are about +/-10 points.
- 200-record fixes: 8 contexts, 72 questions. 50-record: 12 contexts.
- 0.5B: half the Part 1 contexts, Part 2 on two cells, no Part 3, no
  timing.
- Part 3: 40 cases per cell; the text path and the layer split only in the
  scenarios where they differ from a plain lookup.
- No float16 segments, no sidecar HTTP path, no answers longer than a
  value.

The run was sized for about an hour from pilot timings. It could not be
timed as a whole: the machine was suspended twice and heavily loaded while
it ran, so wall times were not recorded in the repository.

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
