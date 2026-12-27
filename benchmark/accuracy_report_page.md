# Reading accuracy on the hand-checked sample

Scored sheet: `real_ground_truth_sample_scored_page_v3.xlsx`  
565 handwritten fields across 23 participants, every one of them read by a person first.

**471 of 565 read correctly -- 83%** (95% CI 80-86%).

This is one read per field, which is also how the full run reads (--passes 1). With --passes 2 or more the reads are compared and disagreements go to a person.

## By field

| Field | Scored | Correct | Accuracy | 95% CI |
|---|---|---|---|---|
| injury diagnosis | 9 | 3 | 33% | 12-65% |
| cues used | 26 | 15 | 58% | 39-74% |
| injury location | 25 | 17 | 68% | 48-83% |
| tester | 25 | 17 | 68% | 48-83% |
| distance per week | 7 | 5 | 71% | 36-92% |
| other exercise | 26 | 19 | 73% | 54-86% |
| too difficult | 33 | 25 | 76% | 59-87% |
| confident form | 30 | 24 | 80% | 63-90% |
| mileage | 39 | 32 | 82% | 67-91% |
| exercises per session | 33 | 28 | 85% | 69-93% |
| running minutes | 7 | 6 | 86% | 49-97% |
| pain usual | 42 | 37 | 88% | 75-95% |
| pain worst | 42 | 37 | 88% | 75-95% |
| pain now | 57 | 51 | 89% | 79-95% |
| pain best | 42 | 38 | 90% | 78-96% |
| weekly visit | 39 | 37 | 95% | 83-99% |
| age | 24 | 23 | 96% | 80-99% |
| days ran | 26 | 25 | 96% | 81-99% |
| days exercised | 33 | 32 | 97% | 85-99% |

## By answer type

| Answer type | Scored | Correct | Accuracy | 95% CI |
|---|---|---|---|---|
| text | 59 | 37 | 63% | 50-74% |
| yesno | 115 | 83 | 72% | 63-80% |
| pain | 183 | 163 | 89% | 84-93% |
| number | 208 | 188 | 90% | 86-94% |

## Where the misreads go

_A declined read costs a minute of checking. A confident wrong read enters the study as data. They are counted apart._

| Failure | Fields | Share of all fields |
|---|---|---|
| Wrong text | 42 | 7.4% |
| Answered an empty field | 27 | 4.8% |
| Wrong number | 18 | 3.2% |
| Declined to read | 6 | 1.1% |
| Ran two lines together | 1 | 0.2% |

## Fields nobody filled in

32 of the 565 scored fields were left blank on the form. The reader put an answer in 27 of them. An unanswered question recorded as an answer is the one failure that cannot be caught downstream, because nothing about the value looks wrong.
