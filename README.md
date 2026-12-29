# Storm Test

**Every case stands on a few pillars. Storm Test shows which one falls first, and the fact that you left out.**

A brief can be well written and still be open to a fact that it leaves out. Storm Test scans the whole case record, finds the facts that your brief leaves out, and shows how strong each of your arguments still is. You write a reply, and the argument gets stronger only if the reply gives a reason.

It is for litigators in the last days before they file: the brief is finished, the record is too long to read again, and the other side is about to read all of it.

![Graph of a real brief. Eleven facts from the case record, on the right, attack the four arguments of the brief. Each argument shows its strength. The weakest one is marked "Falls first".](docs/graph.png)

## Tested on a real case

A store refused to let an employee bring his service dog to work, and he sued. We gave Storm Test only the store's brief and the case record, and then compared the result with what his lawyers really filed.

**Storm Test found 11 facts in 69 seconds. His lawyers used 7 of them, and part of the other 4.**

One of the 7 comes from the store's own vice president, who made the decision. The store later admitted it:

<img src="docs/quote.png" width="430" alt="Deposition page 45. Question: Did you think it would constitute any type of burden on Food City? Answer: No, sir. Status: not in the brief.">

The store won the case, because the employee would accept only the dog. Storm Test does not predict the winner. It shows you what is coming, while you can still answer it.

The store's reply brief also says that the employee "never reported any falls". Storm Test raises an alarm: the store's own notes say that he told them about 5 falls.

*Batten v. K-VA-T Food Stores*, N.D. Ga., No. 4:22-cv-00179. One case so far. A separate AI model compared the facts, without knowing where they came from. [How it was tested](docs/results.md)

## How is this different from Irys Courtroom?

| [Irys Courtroom](https://www.irys.ai/compare/irys-vs-harvey) | Storm Test |
| --- | --- |
| "How will I answer in the hearing?" | "What does my brief not say?" |
| You practise with a judge, the opposing lawyer and witnesses. | You get the left-out facts, with the exact words and the page. |
| It prepares the person who speaks. | It checks the paper, before you file it. |

Storm Test finds the question. Courtroom is where you can practise the answer.

## Why it works 1 fact at a time

In a [2026 study of medical notes](https://arxiv.org/abs/2608.31016), AI judges found added or changed content well, but left-out content was close to chance. What helped was to list the facts first, and then check each one. Storm Test works in that order.

## What you get

- **The strength of each argument.** From 0 to 100, with the attacks that lower it. The weakest argument is marked "Falls first".
- **Agents that attack.** One agent for each argument, all at the same time. It works as the lawyer for the other side.
- **"Ready to file?"** Each attack is an open question on an [Irys blackboard](https://github.com/dl1683/irys-stateful-swarms). It stays open until your reply gives a reason.
- **Proof for every attack.** The exact words, the file, the page and the line. Code checks that the words are really there.
- **A live check of your reply.** A reply without a reason does not close an attack. A false reply raises an alarm. It judged 57 of 57 test replies correctly.
- **An honest "not sure".** When the model is unsure, the page asks you to read the passage yourself.
- **A low price.** The scan of this record, 21 files, cost 9 cents. The 4 agents cost $1.16, because they read only 15% of it.

## Try it

You need Python 3.10 or newer. There is nothing to install.

```bash
git clone https://github.com/Sudarsh3301/storm-test
cd storm-test
python -m http.server 8717 --directory web
```

Open http://localhost:8717 and select **Watch the run** (1 minute) or **Try it yourself**. This version uses saved answers.

For the live check, put a [TypeSafe](https://typesafe.ai) key in a file named `.env`, as `TYPESAFE_API_KEY=...`, and start this server instead:

```bash
python server.py matters/batten-live.json .env
```

## What leaves your computer

The page and the key stay on your computer. The text of the brief and the record goes to TypeSafe for the scan, and the top 15% goes to the large model that you choose. Do not use it on confidential files before you check the terms of both.

## How it works

```mermaid
flowchart LR
  A[Your brief<br/>and the record] --> B[Small model checks<br/>every passage]
  B --> C[1 attack agent<br/>for each argument]
  C --> D[Code proves<br/>every quote]
  D --> I[(Irys blackboard)]
  I --> E[Graph of attacks<br/>and strength]
  E --> F[You add a reply]
  F --> G[Small model<br/>checks the reply]
  G --> I
```

1. **Scan.** A low-cost decision model, Jev from TypeSafe, checks every passage of the record against the full brief.
2. **Attack.** One Claude Sonnet agent for each argument reads the most important 15% and returns up to 5 attacks.
3. **Prove.** Plain code finds each quote in the record. A quote that is not there is dropped. The attacks go on the Irys blackboard, which marks each attacked argument as disputed.
4. **Connect.** Jev links each gap to the arguments that it weakens, and says how hard it hits. Plain code computes the strength.
5. **Repair.** You write a reply. Jev checks if it gives a reason, and if it conflicts with the record.

## Run it on your own case

You need the brief and the record as text files, a TypeSafe key in `.env`, [Node.js](https://nodejs.org) for the Irys blackboard, and [Claude Code](https://claude.com/claude-code) for the agents. Copy `matters/batten-live.json`, change the names, and then:

```bash
python units.py scan.json .env brief.txt+facts.txt record1.txt record2.txt
python server.py matters/yours.json .env
python attack.py matters/yours.json TEXT_FOLDER scan.json .env
```

Open the page while the last command runs, in a second window, and see the attacks arrive. To use a different model, put its command in `STORM_MODEL_CMD`.

| File | Job |
| --- | --- |
| `units.py` | Cuts the record into passages and scans them |
| `attack.py` | Runs 1 attack agent for each argument |
| `board.py` | Keeps the attacks and replies on the Irys blackboard |
| `graph.py` | Proves the quotes, links the gaps, computes the states |
| `server.py` | Serves the page and the live check |
| `web/` | The page |
| `reply_test.py` | Tests the live check with good and bad replies |
| `cited_test.py` | Measures the scan against the citations of the other side (needs `scikit-learn`) |

`experiments/` holds the tests behind [the results](docs/results.md). Storm Test does not need them.

## Licence

Code: [MIT](LICENSE). The quoted court filings are public records and are not covered by this licence. Their full text is in [Killing Cases](https://github.com/Sudarsh3301/killing-cases), my earlier project, which gave me the idea of an argument graph.

Storm Test does not give legal advice. A lawyer must check its results.

Built by [Sudarsh Chaturvedi](https://linkedin.com/in/sudarsh-chaturvedi) for the Irys Prove & Build hackathon.
