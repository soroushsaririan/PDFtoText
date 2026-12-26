# Reading accuracy on the hand-checked sample

Scored sheet: `real_ground_truth_sample_scored_mlx_answer_none.xlsx`  
565 handwritten fields across 23 participants, every one of them read by a person first.

**424 of 565 read correctly -- 75%** (95% CI 71-78%).

This is one read per field. The pipeline itself reads every field twice and flags the two reads against each other, so the number a person actually has to trust is the accuracy of the fields where both reads agreed -- measured separately.

## By field

| Field | Scored | Correct | Accuracy | 95% CI |
|---|---|---|---|---|
| injury diagnosis | 9 | 3 | 33% | 12-65% |
| distance per week | 7 | 3 | 43% | 16-75% |
| injury location | 25 | 15 | 60% | 41-77% |
| mileage | 39 | 25 | 64% | 48-77% |
| pain best | 42 | 27 | 64% | 49-77% |
| cues used | 26 | 17 | 65% | 46-81% |
| pain usual | 42 | 28 | 67% | 52-79% |
| pain now | 57 | 40 | 70% | 57-80% |
| running minutes | 7 | 5 | 71% | 36-92% |
| exercises per session | 33 | 24 | 73% | 56-85% |
| other exercise | 26 | 19 | 73% | 54-86% |
| pain worst | 42 | 32 | 76% | 61-87% |
| age | 24 | 19 | 79% | 60-91% |
| tester | 25 | 20 | 80% | 61-91% |
| days ran | 26 | 22 | 85% | 66-94% |
| too difficult | 33 | 29 | 88% | 73-95% |
| days exercised | 33 | 30 | 91% | 76-97% |
| confident form | 30 | 28 | 93% | 79-98% |
| weekly visit | 39 | 38 | 97% | 87-100% |

## By answer type

| Answer type | Scored | Correct | Accuracy | 95% CI |
|---|---|---|---|---|
| text | 59 | 38 | 64% | 52-75% |
| pain | 183 | 127 | 69% | 62-76% |
| number | 208 | 166 | 80% | 74-85% |
| yesno | 115 | 93 | 81% | 73-87% |

## Where the misreads go

_A declined read costs a minute of checking. A confident wrong read enters the study as data. They are counted apart._

| Failure | Fields | Share of all fields |
|---|---|---|
| Declined to read | 56 | 9.9% |
| Wrong number | 30 | 5.3% |
| Wrong text | 28 | 5.0% |
| Answered an empty field | 23 | 4.1% |
| Ran two lines together | 4 | 0.7% |

## Fields nobody filled in

32 of the 565 scored fields were left blank on the form. The reader put an answer in 23 of them. An unanswered question recorded as an answer is the one failure that cannot be caught downstream, because nothing about the value looks wrong.
