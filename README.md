# Emil, Elliot och Deyans fond
Made by: Emil, Elliot, Deyan

## The idea
Our fund is built on big tech (AAPL, MSFT, NVDA), plus JNJ and XOM, which we hoped would move differently from tech and protect the fund when tech falls. We compare it with SPY since all five are large US companies.

## Factsheet
![Weights](figures/6_weights.png)

| | Our fund | Equal weight | SPY |
|---|---|---|---|
| Return | 17.9 % | 33.4 % | 20.7 % |
| Volatility | 13.0 % | 13.8 % | 12.4 % |
| Sharpe ratio | 1.23 | 2.27 | 1.51 |
| Max drawdown | -8.9 % | -8.8 % | -8.3 % |

![Out-of-sample](figures/5_out_of_sample.png)

## What I found
![Growth](figures/1_growth.png)

NVDA grew far more than the others, so we used a log scale. In 2022 tech fell while XOM went up.

![Rolling volatility](figures/2_rolling_volatility.png)

All assets became much riskier at the same time during covid in 2020. NVDA is the most volatile and SPY the least.

![Correlation](figures/3_correlation.png)

The tech stocks move together (around 0.5-0.6). JNJ and XOM have almost no correlation with them.

![Frontier](figures/4_frontier.png)

The minimum variance portfolio has the lowest risk but also a low return. Equal weight had a better Sharpe ratio already in the training period.

## Reflection
1. **Which asset got the largest weight in your fund, and why do you think the optimiser chose it?**
   JNJ got 71 %, because it had the lowest risk and moved differently from tech, which is what a minimum variance optimiser looks for.
2. **Did your fund beat equal weighting in the test period? Why, or why not?**
   No. Our fund returned 17.9 % a year against 33.4 % for equal weight, mainly because the optimiser gave NVDA 0 % and NVDA then rose a lot after 2022.
3. **Look back at the sentence you wrote when you chose your assets. Did it hold up?**
   Partly. JNJ and XOM did move differently from tech, but they did not protect the fund in the 2020 crash.
4. **Would you put your own money in this fund? Be honest.**
   No, simply buying SPY or holding equal weights would have been easier and better.

## Explain three lines
1. `prices = prices.ffill()`
   Fills a missing price with the price from the day before. We need `prices =` because `ffill()` returns a new table.

2. `w = w / w.sum()`
   Divides each random weight by the total so the weights add up to 1 (100 %).

3. `return monthly @ weights`
   Multiplies each month's returns by the weights and adds them up, which gives the fund's return for every month.

## AI log
| What I asked | What I used | What I changed or threw away |
|---|---|---|

## How to run
```
python -m pip install -r requirements.txt
python fund_project.py
```
