# Market Council: finals presentation script

**Format (highschoolhackathon.org):** a 5-minute live demo on a public livestream, then questions from a panel of researchers and engineers from leading AI labs.

**How the finals are scored (out of 100):**

| Criterion | Points |
|---|---|
| Demo and clarity | 30 |
| Technical depth | 30 |
| Impact | 20 |
| Q&A | 20 |

The finals count for 70% of the final ranking and Round 1 for 30%.

**Length:** the script is about 750 words, which is 5 minutes at a calm pace. Words in *[brackets]* are what to do on screen, not what to say.

**Before you go live:**
- Run `uv run python web/server.py` and have http://127.0.0.1:8000 open on the Dow request.
- Keep a second tab on RESULTS.md and a third on a finished report from `runs/`, in case the live run is slow.

---

## 0:00 to 0:30, the person it's for

Hi, I'm Thomas, and this is Market Council.

Imagine you're sixteen. You've saved S$500 and you want to buy the Dow Jones, or a company like Apple. You've decided the most you can afford to lose is S$50. Every app and video tells you AI can pick winners for you.

I wanted to build the opposite: an AI that protects that person's money. It stress-tests their plan, stands up to them when the evidence disagrees, and never lets them break their own loss limit.

## 0:30 to 1:00, what it is

Market Council is a website. You tell it what you want to buy, how much, the most you'll lose, how long you'll hold it, and your own idea, like "I think it'll go up."

A council of 11 AI analysts then gives its view, and every one of them is a model I trained from scratch. No pre-trained models, and no chatbot makes the decision. A Judge weighs the analysts, checks your rules in code, and decides how much to buy and where to put the safety net.

## 1:00 to 2:30, the live demo

*[Website open on the request form.]*

Here's a real request. Buy the Dow, S$500, lose at most S$50, hold for 20 trading days, "I think it'll go up."

*[Click Run. While it loads:]*

Behind this, eleven models are running. There are trend and mean-reversion models, a gradient-boosted forecaster, and a GARCH model that measures risk. There's a text model trained on world headlines, a tiny transformer that writes possible future price paths, and a CNN that reads the chart like an image. There's a hidden Markov model for market mood, macro and Dow-breadth models, and a Devil's Advocate, whose only job is to predict when the majority is wrong.

*[Result appears.]*

The council says: buy S$500, with a stop-loss 9.9% below today's price.

*[Point to the rules panel.]* All four of my rules pass. Those are checked in plain code, and the Judge can't override a failed rule.

*[Point to the votes.]* Nine analysts supported the idea and two challenged it. The Devil's Advocate gave only a 38% chance of a rise.

*[Point to the risk line.]* The risk model's one-in-twenty bad case is a 9% fall, which is S$47, inside the S$50 limit. And the stop isn't just "minus 10%". It's placed so that even if the price jumps down overnight, past the stop, the loss still stays inside the limit. Ask the same thing for Apple and you get a tighter stop, 8.2%, because Apple's overnight jumps are bigger.

*[Scroll the report.]* Every analyst's reasons are here. Then the user approves, which places a paper trade only, or declines and says why, and the council runs again.

## 2:30 to 3:30, how I know it's honest

The hardest part of a finance project is not fooling yourself.

I split by date, never at random. The models trained on 1992 to 2019, and 2016 to 2019 was used for tuning. 2020 to 2026 is the test. The test data sits in a separate folder that the training code physically can't open, and 75 automated tests check for leaks.

Three subtler leaks:
- **Today's Dow members.** Using them would secretly tell the model which companies survived. So every date uses the Dow as it actually was then, rebuilt from 60 membership changes.
- **Macro data.** Inflation and unemployment numbers are shifted to the day they were published, not the month they describe.
- **Pre-trained language models.** I didn't use one like FinBERT, because it was trained on text written after 2020 and could already "know" the future.

## 3:30 to 4:30, results, including the bad news

Here are the results on test years, averaged over 20 different decision calendars, because results swing a lot depending on which days you happen to decide on.

*[Show the results table.]*

First, the bad news. On direction, none of my models beat the simplest guess, "always up", which was right 65.2% of the time. My best analyst got 63.7%. So the system tuned itself honestly and switched its direction check off.

The good news is in risk. Simply buying every time turned S$500 into S$890. The council turned it into S$915, the same as buying with a basic stop-loss. But look at the last column. Always buying had 673 purchases that lost more than the S$50 limit. The basic stop-loss had 339. The council had 184.

I rebuilt the whole system separately for 13 different stocks and indexes. The council had the fewest broken limits in 12 of the 13.

## 4:30 to 5:00, where it fails, and the takeaway

It does fail. AMD rose about ten times. My stop-loss kept selling during dips that recovered, so it made about half what simply holding did. Results also depend on calendar luck, and there are no trading fees in the backtest yet.

Next, I'd test it on a long falling market, add trading costs, and train a model to predict overnight-gap risk so the stops are even more precise.

My main takeaway: the AI couldn't predict the market better than "always up", and I'm reporting that honestly. But it did make a first-time investor's decisions safer, by cutting broken loss limits by about half compared with a plain stop-loss. Thank you.

---

## If the live demo fails

Say: "The live run is being slow, so here's the same request I ran on 13 November." Then switch to the saved report tab and walk through the same points: the rules, 9 for and 2 against, the 38% chance, the S$47 bad case, and the 9.9% stop. Don't apologise more than once.

## Numbers to know by heart

| | |
|---|---|
| Training / tuning / test | 1992–2019 / 2016–2019 / 2020–2026 |
| Decisions in the test years | 342 for the Dow alone, 10,051 for its companies |
| S$500 became | Always buy S$890 · stop-loss S$915 · **Council S$915** |
| Purchases that lost over S$50 | 673 · 339 · **184** |
| Worst drop from peak | −25% · −20% · **−20%** |
| Worst single loss | S$341 · S$147 · **S$147** |
| Direction accuracy (Dow, test years) | "Always up" **65.2%** · Macro 63.7% · Pattern Oracle 62.6% · ML Forecaster 59.9% |
| Validation years "always up" | 62.3% |
| Fewest broken limits | 12 of 13 councils |
| Data | about 85,000 world headlines, 3 million company headlines, 60 Dow membership spells, 49 current and past members |
| AMD | S$1,743 vs S$3,551 for buy-and-hold |
| Mosaic calendar luck | S$124 to S$989 |

---

## Likely questions and answers

**Q: If no model beats "always up", why have 11 of them?**
The council's real job is sizing and risk, not calling direction. The GARCH and regime models decide how far a bad week could go, and that's what sets the stop. The direction models were tested fairly and lost, and the system switched them off rather than hide it. That's a result, not a bug: it tells a teenager that an app promising to predict the market is probably beating a coin flip only by saying "up".

**Q: Why train everything from scratch instead of using FinBERT, like the brief suggests?**
Leakage. A pre-trained language model learned from text that includes 2020 to 2026, which is my test period. It might "know" that 2020 crashed and recovered. Training from scratch means the models only ever know the data I gave them, so the test is genuinely unseen.

**Q: How do you know there's no leakage?**
- The test years are written to a separate folder.
- Only the evaluation script is allowed to open it, and a test fails if anything else tries.
- Every function that takes a decision date only uses data from before that date.
- Prices are adjusted for splits and dividends only up to the cutoff.
- Macro numbers use their release dates.
- There's a 20-trading-day gap before the validation slice, so labels can't overlap.

**Q: Did you ever look at the test results while building?**
Yes, and I say so in the write-up. Some design ideas came after seeing test results. But every setting was chosen on training years only, and the 8 extra companies were run with settings frozen beforehand. Those are the cleanest check.

**Q: Why does the random baseline score exactly the same as "always buy"?**
The tuned council buys at every decision. It changes how much and where the stop goes, not whether it buys. So random at the same buy rate is also "buy every time".

**Q: Why average over 20 calendars?**
With one decision every 5 days, the result depends on which day you start. Mosaic ranged from S$124 to S$989 just from that. Averaging over every fair starting point removes the luck.

**Q: What's GARCH, in one sentence?**
A model of how volatile tomorrow is likely to be, based on how volatile recent days were. Big moves tend to cluster.

**Q: What does the Devil's Advocate do?**
It's trained to predict when the majority of analysts is wrong. If it's confident the council is about to make a mistake, it can make the Judge more cautious.

**Q: How does the stop-loss stay inside the limit if the price gaps down overnight?**
The backtest is realistic about this. If the price opens below the stop, it sells at that lower open. So the Judge places the stop with room for a typical overnight jump for that stock. That's why Apple gets a tighter stop than the Dow.

**Q: Where is Claude used?**
In two places, both cited:
- Claude Code helped me plan, write and test the code.
- Claude writes the plain-English report from results that are already finished. It never sees raw market data or news, never predicts or decides, and is never called during evaluation. If any number it writes doesn't match the input, that section falls back to a template. The app works without it.

**Q: How much of this did you understand versus the AI assistant?**
Answer honestly in your own words: what you designed, what you decided, and what you'd explain differently now. Pick one part you know cold, such as the leak-proof split or the gap-aware stop, and offer to explain it in detail.

**Q: Would you use this with real money?**
No, it's a prototype and not financial advice. It only places paper trades. It has no fees or slippage modelled, and it's only been tested in mostly rising markets.

**Q: Isn't 2020–2026 mostly a rising market? Does that flatter you?**
Yes, and that's why "always buy" is so hard to beat on profit. It's also why my first next step is a long falling market. The safety result is the one I'd expect to hold up, because cutting losses matters more when markets fall.

**Q: Does it treat anyone unfairly?**
It doesn't use any personal data. Everyone gets the same rules, checked in code. The fairness question I can answer is between stocks: volatile stocks like AMD get punished by stops in big rallies, and I report that.

**Q: What would you do with more time?**
1. Test on a long falling market and add trading costs.
2. Train a model to predict each trade's overnight-gap risk, so stops are placed more precisely.
