# Backtest Overfitting Detector
This project checks if a trading strategy is good or just lucky.

## Problem
If you test 1,000 random strategies, the best one can look great by pure luck.

## Method
I will use the Deflated Sharpe Ratio (Bailey and López de Prado).
It looks at the number of trials, the length of the data, skewness and kurtosis.

## Status
Work in progress.

## Plan
- [ ] Load price data
- [ ] Backtest a simple strategy
- [ ] Calculate Sharpe ratio
- [ ] Test 1,000 random strategies
- [ ] Calculate Deflated Sharpe Ratio