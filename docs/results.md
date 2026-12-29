# How Storm Test was tested

## The case
*Batten v. K-VA-T Food Stores (Food City)*, N.D. Ga., No. 4:22-cv-00179. Food City asked the court to end the case without a trial.

- **Input:** Food City's brief (Doc. 31) and statement of facts (Doc. 30), and 21 files of the record from that day.
- **Kept out of the scan and the ranking:** everything filed later, which includes the opposition, the replies and the court's decision.

## 1. Did the other side use the gaps?
This part is about our first list, before the agents. Three lists of 10 gaps were mixed. A separate AI model scored all 30 against the opposition (Doc. 42) and the additional facts (Doc. 44). It did not know which method wrote which gap.

| | Storm Test | First version | One plain prompt |
| --- | --- | --- | --- |
| Used by the other side | 7 | 6 | 6 |
| Used in part | 1 | 3 | 3 |
| Not used | 2 | 1 | 1 |

A plain prompt to Claude Sonnet, with the same files, finds about as many. The difference is what comes with the list. Storm Test checks every passage, while the plain prompt read 5 depositions in part and did not really read most of the exhibits. It also links each gap to an argument, and it checks your reply.

Food City answered each fact in Doc. 50. It admitted 4 of the 7: paragraphs 7, 24, 41 and 51. For 7 and 24, it admitted them only for this motion.

Every score, with a reason: [`data/batten_check.json`](../data/batten_check.json).

## 2. Does the small model find the right passages?
The other side's list of facts cites pages and lines of the depositions, so it gives real labels. For 48 facts, the question is: is a cited passage in the 15% of the record that the large model reads?

| Method | Facts kept |
| --- | --- |
| Chance | 23% |
| Shared words, no model | 40% |
| Jev, first question | 56% |
| **Jev, final question** | **65%** |

With 48 facts, each number can move by about 7 points. The final question was chosen on this same case, so a second case must confirm it.

## 3. Does the live check catch bad replies?
A separate AI model wrote 24 replies to 6 of the gaps, before it saw how the check works. We set the limits first and ran this test once.

| Reply | Right result | First version | Now |
| --- | --- | --- | --- |
| Says only that the fact does not matter | does not close the attack | 3 of 6 | **6 of 6** |
| Says the opposite of the record | alarm | 0 of 6 | **6 of 6** |
| Repeats the fact, no comment | does not close the attack | 6 of 6 | **6 of 6** |
| Gives a reason | closes the attack | 6 of 6 | **6 of 6** |

A reply can also change a gap that it was not written for. This happened 4 times in 216.

We also added the answers that Food City really filed later. None of the 8 closes an attack: they admit the fact, or object without a clear reason. One sentence of its reply brief (Doc. 51, page 3) raises an alarm: "never reported any falls". Its own notes say that he told them about 5 falls.

## 4. Do the attack agents find what the other side used?
**This is the list that the page shows.** One Sonnet agent for each argument read the same passages. The run took 69 seconds and cost $1.16. A separate AI model scored each list, mixed with the first list, against Docs. 42 and 44.

| | First list | Agents, test run | Agents, run 1 | **Agents, run 2** |
| --- | --- | --- | --- | --- |
| Facts | 10 | 10 | 10 | **11** |
| Used by the other side | 7 | 6 | 4 | **7** |
| Used in part | 1 | 3 | 4 | **4** |
| Not used | 2 | 1 | 2 | **0** |

After run 1 we changed 2 rules. The program now keeps every proved attack, not only 10. The agents now write only the fact, with no conclusion. We decided before run 2 that the page would show it if the other side used 7 or more. Results change from run to run. Every score, with a reason: [run 2](../data/batten-live_check.json), [run 1](../data/clean_run_check.json).

Food City admitted 2 of the 7 (paragraphs 24 and 51; 24 only for this motion). We corrected 1 thing by hand: the agents wrote "Ms. Lyon", and the record says "Mr. Lyon".

The second set of 33 test replies, for these 11 facts, was also written by a separate AI model. All 33 were judged correctly: 11 without a reason, 11 false, 11 with a reason. Of the 11 answers that Food City really filed, 1 closes an attack, because it gives a reason.

## 5. What the strength number means
It is 100 minus the hit of the hardest open attack. Jev says for each gap if it defeats an argument, weakens it, or does nothing.

| Argument | First list | Test run | Run 1 | **Run 2** |
| --- | --- | --- | --- | --- |
| A. He did not require an accommodation | 17 | 7 | 21 | **29** |
| B. Food City did not fail to engage in the process | 48 | 18 | 15 | **35** |
| C. He was not entitled to the accommodation of his choice | 41 | 54 | 40 | **53** |
| D. There is no evidence of retaliation | 47 | 38 | 4 | **60** |

The order depends on which attacks are found. It shows where the hardest known attack is. It is not a chance to win: the judge relied on B and D.

## What we tried and left out
- **Can the small model see that 1 fact is missing?** We deleted 1 fact at a time from 2 filed statements of facts, and showed the model the testimony that the fact cites (86 facts). It saw 74 of 86 facts when they were there, but only 42 of 86 when they were gone. Shared words saw 46 and 56. Many facts are repeated elsewhere in the same paper, so a deleted fact is often still there. It is not a strong result, so we make no claim from it.
- **2 language-inference models (NLI):** 42% and 46% on the test in part 2. They judge "same or opposite", not "important".
- **A small open model, Instinct-Reranker 0.8B:** it ranks cited passages above others 60% of the time, against 77% for Jev. A trained layer on its inner state gets 73%.

## Limits
- 1 case. The large model gives a different list each time.
- The scores in part 1 come from an AI model, not from a lawyer.
- After the scoring, we corrected 3 gaps by hand against the record: 1 missing word in gap 7, the witness's answer added to the quote in gap 8, and "the complaint says" added to gap 9.
- "Answered with a reason" means that a reason is there. It does not mean that a court will accept it.
- The page's text about the result of the case, and the rule "needs any 1 of these", were written by hand.
- The passage cutter dropped a few short words in the published scan. This is now corrected in the code. The page's quotes were checked against the full files.
