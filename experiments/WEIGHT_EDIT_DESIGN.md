# Weight-space programming for the Storm Test tagger: experiment design (version 2)

Status: experiment 1 is done (28 December). It did not pass its go rule. A fresh reviewer attacked version 1; this version has its changes.

## Question
Can Claude change a few weights of a small open ranker, with no gradient descent, so that it ranks testimony better on witnesses that it did not see?
"Better" = the testimony that the other side really cited ranks higher.

## Host: Instinct-Reranker 0.8B, not Kev
- Instinct gives 1 yes/no score through the ordinary output layer. "Yes minus no" is a clear target for an edit.
- Kev uses a separate decision head that compares 2 positions. An edit there is harder to aim.
- Both come from Qwen3.5-0.8B-Base, which most weight-editing papers use.
- We change to Kev only if its unedited AUC is better by more than 0.08.

## Data (no hand labels)
- Batten depositions only: 1,697 units, 5 witnesses. 3 witnesses have enough positives to test: Batten 23, Ellison 17, Meadows 16.
- Positive = cited in the other side's fact list (Doc. 44) or, new, in its opposition brief (Doc. 42). The brief adds 17 units.
- The 81 units next to a positive are left out of the negatives.
- We always test on a witness that was not used for the edit.
- A second case is needed for any claim about new cases. It needs a CourtListener API token.

## Measure
- Main: AUC inside each witness, pooled, with a paired 95% interval.
- Top 15% is only described. With 48 facts its error is about 7 points, so a 10-point gain would often be missed.

## Experiment 1: is there anything to unlock? (1 pass on the GPU; time the first 100 units)
Run unedited Instinct on the depositions with 2 fixed prompts. Save the input of the MLP `down_proj` at the last token, at layer 21 only (chosen now).
Then compare on the CPU, each time on an unseen witness:
| Row | Why |
|---|---|
| Instinct, best of 2 prompts | the real starting point |
| Word probe (TF-IDF) | shows if a "gain" is only the topic words of this case |
| Hidden probe at layer 21 | shows what the model knows but does not say |
| Jev on the same units | reference: AUC 0.777 (Jev reads the full brief, so it is not a like-for-like race) |

**Go** if the hidden probe beats the best prompt by 0.08 or more, beats the word probe, and is positive in all 3 witnesses.
0.05 to 0.08 = inconclusive. Below = stop, and keep Jev.

### Result of experiment 1
AUC on unseen witnesses. 62 cited units in the 3 test witnesses.
| Row | Batten | Ellison | Meadows | Pooled |
|---|---|---|---|---|
| Instinct, prompt "use" | 0.653 | 0.543 | 0.579 | 0.595 |
| Instinct, prompt "matter" (best) | 0.664 | 0.529 | 0.584 | 0.596 |
| Word probe | 0.634 | 0.761 | 0.716 | 0.699 |
| Hidden probe, layer 21 | 0.643 | 0.795 | 0.755 | 0.725 |
| Jev | 0.676 | 0.865 | 0.786 | 0.770 |

- Hidden probe against best prompt: +0.129 (95% +0.013 to +0.247). Passed.
- Hidden probe against word probe: +0.026 (95% -0.051 to +0.100). Higher, but not clear.
- Better in all 3 witnesses: no, it is 0.021 lower on Batten. **Failed.**
- The labels hold 6 extra units from the opposition brief, not the 17 that the reviewer counted; the difference is not explained yet.

## Experiment 2: the edit
- Claude gets the weights and 32 labelled units from the training witnesses. No gradients. At most 50 runs of the model.
- It may change at most 146 columns of `down_proj` (about 150,000 weights, 0.02% of the model) in the late MLP layers.
- It must not touch the embeddings: input and output share them.
- The edited layer stays in 32-bit, because 16-bit rounding destroys very small edits. Score the saved file after a reload.
| Row | Why |
|---|---|
| Best prompt, no edit | the edit must beat a better question |
| Edit by fixed formula | is the LLM needed? |
| **Edit by Claude** | the idea |
| 5 random edits of the same size | is it luck? |
| Hidden probe outside the model | the ceiling to reach |

**Success:** the 95% interval of the AUC gain over the best prompt is above 0, and the edit beats all 5 random edits.

## Experiment 3: a new case, once
Freeze everything and run it on the second case. Only then may we say "on a case it never saw".

## Left out, and why
- Merge of Kev and Instinct: the weight changes are independent (cosine 0.0003), so it is possible, but it is a different method. It is the backup if experiment 1 fails for lack of a hidden signal.
- LoRA and random search with 50 tries: only if time remains.
- Hartford as second case: it has no depositions.

## Claim we can make if it works
"With 32 examples that come from the opponent's own citations, and no gradient descent, Claude changed 0.02% of a small open model. On witnesses it had not seen, AUC went from X to Y."

## Known weak points
- "Cited by the other side" is not the same as "dangerous". Some cited facts are simple background.
- Claude has seen the Batten results in this project. Only a new case is fully clean.

## Limits on time
- Experiment 1: tonight. Experiment 2: 29 December, half a day at most.
- The demo, README and video come first if we are late (deadline 1 January, 23:59).

## Sources
- Weight-space programming, explained with audits: freecodecamp.org/news/weight-space-programming-explained
- Edits against fine-tuning with 16 examples: arXiv 2611.26841
- Legal QA model, edits against random search: github.com/Ace-2504/wsp-study
- Critique and recommended controls: arXiv 2612.07194
- Merging for rankers: arXiv 2505.00649
