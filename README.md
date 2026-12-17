# Should a market maker pay to learn?

**Question.** A dealer doesn't know the true value of what he trades, or how many of his customers know it. Tighter quotes attract informed traders, who cost money but reveal the truth. Is that information worth buying?

**Answer.** Yes, when the truth lasts long enough to use. The best dealer earned 1% to 8% more than a dealer who updates his beliefs correctly but only maximises today's profit.

![Value of learning](value_of_learning.png)

## The learning trap

When the greedy dealer is completely unsure, his best move for today is to quote so wide that informed traders stay away. Then nobody informs him, so he stays unsure and keeps quoting wide.

The best dealer quotes slightly tighter at that moment: 0.9 from his estimate, where the greedy dealer quotes 1.0. In the base case he gives up about 0.2% of his profit on purpose and ends up 2.8% ahead.

## Results

Average profit per step over 400 simulated markets of 4,000 steps. Every dealer faces the same random numbers.

| Value switches | Informed share when high | Best | Greedy | Ignores crowd | Fixed spread |
|---:|---:|---:|---:|---:|---:|
| 0.2% | 50% | **0.1191** | 0.1135 | 0.1163 | 0.1159 |
| 0.5% | 50% | **0.1130** | 0.1083 | 0.1085 | 0.1084 |
| 1% | 30% | **0.1226** | 0.1135 | 0.1211 | 0.1176 |
| 1% (base case) | 50% | **0.1071** | 0.1042 | 0.1014 | 0.1003 |
| 1% | 70% | **0.0912** | 0.0899 | 0.0820 | 0.0842 |
| 2% | 50% | **0.1008** | 0.0996 | 0.0947 | 0.0948 |
| 5% | 50% | **0.0977** | 0.0969 | 0.0952 | 0.0952 |
| 10% | 50% | **0.0971** | 0.0962 | 0.0953 | 0.0953 |

- The best dealer's lead over each rival is at least 3 standard errors in every row.
- "Ignores crowd" assumes the informed share never changes from its average.
- "Fixed spread" uses the best single distance, chosen on separate simulations.

## Method

- **Hidden state:** the value is -1 or +1 and the informed share is low or high. Both switch at random, so the dealer tracks four probabilities.
- **Informed traders** trade only when a quote is wrong in their favour.
- **Other traders** pick a side at random and trade with chance exp(-k x distance from the fair public estimate).
- **Each step** the dealer sees a buy, a sell or nothing, and updates by Bayes' rule.
- **Best policy:** this is a partially observed decision problem. I solve it by value iteration over a grid of beliefs, choosing among 441 bid and ask pairs, with a discount of 0.99 per step.

The setting builds on Glosten and Milgrom (1985). Paying to learn is the classic exploration problem.

## Two mistakes worth knowing about

- **A grid that was too coarse.** The first version used a regular grid, and its "optimal" dealer lost to simpler ones. Placing more points near certainty fixed most of it.
- **A free lunch in the model.** Ordinary traders first followed whatever the dealer believed, so a dealer with wrong beliefs could move the market for free. They now judge prices by the correct public estimate.

Both were caught by one rule: the optimal policy must never lose to a simpler one.

## Run

```bash
make test       # about 10 seconds
make results    # about four minutes; needs pandas and matplotlib
```

The tests check that beliefs are calibrated, that Bayes' rule averages out correctly, that the plain case gives the known answer 1/k, and that simulated profit matches the solver.

## Limitations

- The solver's own value is about 1.5% above what simulation delivers, because values between grid points are interpolated. The table uses simulation.
- The dealer holds any inventory without penalty. Combining this with inventory risk is the natural next step.
- There are two possible values and two crowds. Real markets have far more.
- The parameters are illustrative, not fitted to data.
