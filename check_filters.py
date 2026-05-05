#!/usr/bin/env python3
"""检查v2策略过滤条件"""
import pandas as pd
import numpy as np
from data_fetcher import DataFetcher

def check_v2_filters(symbol, market, start, end):
    # 获取数据
    fetcher = DataFetcher()
    df = fetcher.get_us_stock(symbol, start, end)
    
    # 计算v2策略所需指标
    close = df['close']
    
    # EMA指标
    fast_ema = close.ewm(span=10, adjust=False).mean()
    slow_ema = close.ewm(span=30, adjust=False).mean()
    trend_ema = close.ewm(span=60, adjust=False).mean()
    
    # 交叉信号
    cross = fast_ema - slow_ema
    
    # ADX计算（简化版）
    high = df['high']
    low = df['low']
    
    # 真实波幅
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    
    # 方向运动
    up_move = high - high.shift(1)
    down_move = low.shift(1) - low
    
    pos_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0)
    neg_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0)
    
    # 平滑
    period = 14
    tr_smooth = tr.rolling(period).mean()
    pos_dm_smooth = pd.Series(pos_dm).rolling(period).mean()
    neg_dm_smooth = pd.Series(neg_dm).rolling(period).mean()
    
    # ADX
    pos_di = 100 * pos_dm_smooth / tr_smooth
    neg_di = 100 * neg_dm_smooth / tr_smooth
    dx = 100 * abs(pos_di - neg_di) / (pos_di + neg_di)
    adx = dx.rolling(period).mean()
    
    # 检查最近几个交易日的条件
    print("v2策略买入条件检查（最近10个交易日）：")
    print("日期 | 金叉 | ADX>20 | 价格>慢线 | 慢线>趋势 | 综合条件")
    print("-" * 60)
    
    for i in range(len(df)-10, len(df)):
        date = df.index[i]
        crossover = cross.iloc[i] > 0
        adx_cond = adx.iloc[i] > 20 if not pd.isna(adx.iloc[i]) else False
        price_above_slow = close.iloc[i] > slow_ema.iloc[i]
        slow_above_trend = slow_ema.iloc[i] > trend_ema.iloc[i]
        
        all_conditions = crossover and adx_cond and price_above_slow and slow_above_trend
        
        print(f"{date.date()} | {'✓' if crossover else '✗'} | {'✓' if adx_cond else '✗'} | "
              f"{'✓' if price_above_slow else '✗'} | {'✓' if slow_above_trend else '✗'} | "
              f"{'✓' if all_conditions else '✗'}")
    
    print(f"\n当前指标值（{df.index[-1].date()}）：")
    print(f"MA10: {fast_ema.iloc[-1]:.2f}")
    print(f"MA30: {slow_ema.iloc[-1]:.2f}")
    print(f"EMA60: {trend_ema.iloc[-1]:.2f}")
    print(f"ADX(14): {adx.iloc[-1] if not pd.isna(adx.iloc[-1]) else 'N/A'}")
    print(f"金叉状态: {'快线在上' if cross.iloc[-1] > 0 else '快线在下'}")

check_v2_filters('GOOGL', 'us', '2025-01-01', '2026-03-17')