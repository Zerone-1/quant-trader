#!/usr/bin/env python3
"""测试简化版双均线策略"""
import pandas as pd
import numpy as np
from data_fetcher import DataFetcher

def simple_dual_ma_backtest(symbol, market, start, end):
    # 获取数据
    fetcher = DataFetcher()
    df = fetcher.get_us_stock(symbol, start, end)
    
    # 计算指标
    close = df['close']
    fast_ma = close.rolling(10).mean()
    slow_ma = close.rolling(30).mean()
    cross = fast_ma - slow_ma
    
    # 模拟交易
    trades = []
    position = 0  # 0:空仓, 1:持多
    
    for i in range(30, len(df)):
        if cross.iloc[i] > 0 and cross.iloc[i-1] <= 0 and position == 0:
            # 买入
            trades.append({'date': df.index[i], 'action': 'BUY', 'price': close.iloc[i]})
            position = 1
        elif cross.iloc[i] < 0 and cross.iloc[i-1] >= 0 and position == 1:
            # 卖出
            trades.append({'date': df.index[i], 'action': 'SELL', 'price': close.iloc[i]})
            position = 0
    
    return trades

# 测试简化版本
trades = simple_dual_ma_backtest('GOOGL', 'us', '2025-01-01', '2026-03-17')
print(f'简化版双均线策略交易次数: {len(trades)}')
if trades:
    for trade in trades:
        print(f'日期: {trade["date"]}, 操作: {trade["action"]}, 价格: {trade["price"]:.2f}')
else:
    print('无交易')