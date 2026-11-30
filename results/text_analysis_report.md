# NLP of participants' chat messages

Participants: P01, P02, P03, P04, P05, P06, P07, P08, P09, P10, P11, P12, P13, P14, P15, P16 (16); user messages: 400. Main score: text frustration (pretrained models, 0-1).

## 1. Does text frustration rise with each wrong reply?

| context | participants | messages | mean (of participant means) |
|---|---|---|---|
| no wrong reply pending | 16 | 83 | 0.27 |
| after 1 wrong | 16 | 91 | 0.43 |
| after 2 wrong | 16 | 83 | 0.42 |
| after 3+ wrong | 16 | 67 | 0.42 |
| after repair | 14 | 30 | 0.16 |
| after correct code (no repair) | 16 | 36 | 0.19 |

After 2+ wrong replies vs no wrong reply pending: higher in 14 of 16 participants, mean difference 0.15, Wilcoxon p = 0.009.
Wrong replies in a row (0-3) vs score, within each person: Spearman rho = 0.17, p = 0.003 (324 messages).

## 2. First message after repair vs after correct code without repair

After repair: 0.16 (30 messages); after correct code only: 0.19 (36 messages); Mann-Whitney p = 1.000.
Within participant (14 with both): mean difference -0.04, Wilcoxon p = 0.502.

## 3. Text vs the participant's own rating

Highest score typed during a failure vs frustration rating: Spearman rho = 0.00, p = 0.972 (61 rated failures with text).
Silent frustration: 4 of 30 failures rated 4-5 (13%) had no negative or complaining message; 25 had no text trigger.
Text coverage: median 3 messages per failure; only 18% of 10-s stretches of a failure contain a message, while the sensors record all of it.

## 4. Detecting frustration from text alone

Messages after 2+ wrong replies in a row (150) vs messages with no wrong reply pending (83), 16 participants. Learned models: leave one participant out.

| model | AUC (pooled) | 95% CI (participants resampled) | mean AUC per participant |
|---|---|---|---|
| keywords (no training) | 0.72 | 0.66-0.77 | 0.72 (16) |
| VADER (no training) | 0.57 | 0.51-0.64 | 0.58 (16) |
| pretrained emotion+sentiment (no training) | 0.64 | 0.53-0.74 | 0.66 (16) |
| simple features + LR | 0.79 | 0.72-0.86 | 0.84 (16) |
| MiniLM embeddings + LR | 0.68 | 0.61-0.75 | 0.71 (16) |
| embeddings + features + pretrained scores + LR | 0.69 | 0.62-0.78 | 0.72 (16) |

## Caveats

- Labels are the context (what the assistant had just done), not a frustration rating per message.
- 'No wrong reply pending' is not 'not frustrated': failing tests or normal answers can still annoy, which makes the comparison conservative.
- Messages with no failure pending come earlier in a task and often ask for explanations; messages after wrong replies ask for fixes. A learned model can partly learn this content difference (demand words, repeated asks), so compare it with the no-training scores.
- The pretrained models are English only: Hinglish complaints (nahi, phir se) are caught by the keyword list, not the models.
- Small sample: treat p-values as descriptive.

Figure: nlp_summary.png. Per message: messages.csv. Per failure: episodes.csv.