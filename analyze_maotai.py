"""茅台各策略详细诊断脚本"""
import sys
sys.path.insert(0, '.')
from backtest_engine import run_backtest

strategies = ["dual_ma", "rsi", "macd", "bollinger", "momentum", "boll_rsi", "atr_turtle"]
symbol = "600519"
market = "cn"
start  = "2020-01-01"
end    = "2025-01-01"

for key in strategies:
    r = run_backtest(symbol, market, key, start, end)
    if "error" in r:
        continue
    trades = r['trade_list']
    wins   = [t for t in trades if t['pnl'] > 0]
    losses = [t for t in trades if t['pnl'] <= 0]
    avg_win  = sum(t['pnl'] for t in wins)  / max(len(wins),  1)
    avg_loss = sum(t['pnl'] for t in losses)/ max(len(losses), 1)
    rr = abs(avg_win / avg_loss) if avg_loss != 0 else 999

    print(f"\n=== {r['strategy']} | 交易{r['total_trades']}次 | 胜率{r['win_rate']}% | 收益{r['total_return']}% ===")
    print(f"  盈利{len(wins)}次 avg={avg_win:.0f}  亏损{len(losses)}次 avg={avg_loss:.0f}  盈亏比={rr:.2f}")
    # 最后5笔
    for t in trades[-5:]:
        mark = "✓" if t['pnl'] > 0 else "✗"
        print(f"  {mark} {t['date']}  PnL={t['pnl']:>10.0f}")
