"""
回测引擎 — 封装 Backtrader 回测流程
v6: 支持组合策略（预加载市场状态 CSV）
v6.1: 支持 shsz/gem/star 细分市场 → 自动映射到 cn/hk/us
"""
import backtrader as bt
import pandas as pd
import numpy as np
from loguru import logger
from config import INITIAL_CASH, BACKTEST_START, BACKTEST_END
from data_fetcher import DataFetcher
from strategies import STRATEGIES

# v6: 市场状态 CSV 默认路径
_REGIME_CSV = None


def normalize_market(market: str) -> str:
    """
    细分市场值映射到标准市场代码。
    shsz/gem/star → cn（A股子市场统一用 get_cn_stock 获取数据）
    hk/us 直接透传。
    """
    _MAPPING = {
        'shsz': 'cn', 'gem': 'cn', 'star': 'cn', 'cn': 'cn',
        'hk': 'hk', 'us': 'us',
    }
    return _MAPPING.get(market, 'cn')


def set_regime_csv(path: str):
    """设置市场状态 CSV 路径（供组合策略使用）"""
    global _REGIME_CSV
    _REGIME_CSV = path
    logger.info(f"市场状态 CSV 已设置: {path}")


class QuantAnalyzer(bt.Analyzer):
    """自定义分析器，收集回测指标（含完整买卖明细）"""

    def start(self):
        self.trades     = []
        self._pending   = []    # 暂存成交订单队列，[(is_buy, price, size, date), ...]
        self.start_value = self.strategy.broker.getvalue()

    def notify_order(self, order):
        """捕获每笔成交订单，按时序入队"""
        if order.status != order.Completed:
            return
        date  = self.strategy.data.datetime.date(0).isoformat()
        self._pending.append({
            "is_buy": order.isbuy(),
            "price":  round(order.executed.price, 2),
            "size":   int(abs(order.executed.size)),
            "date":   date,
        })

    def notify_trade(self, trade):
        if not trade.isclosed:
            return

        close_date = self.strategy.data.datetime.date(0).isoformat()

        # 从队列中找最近一笔买入和最近一笔卖出
        buy_rec  = None
        sell_rec = None
        for rec in reversed(self._pending):
            if rec["is_buy"]  and buy_rec  is None:
                buy_rec  = rec
            if not rec["is_buy"] and sell_rec is None:
                sell_rec = rec
            if buy_rec and sell_rec:
                break

        self.trades.append({
            "date":        close_date,
            "buy_date":    buy_rec["date"]  if buy_rec  else close_date,
            "buy_price":   buy_rec["price"] if buy_rec  else round(trade.price, 2),
            "buy_size":    buy_rec["size"]  if buy_rec  else 0,
            "sell_price":  sell_rec["price"] if sell_rec else round(trade.price, 2),
            "sell_size":   sell_rec["size"]  if sell_rec else 0,
            "pnl":         round(trade.pnl,     2),
            "pnlcomm":     round(trade.pnlcomm, 2),
        })
        # 消费掉已匹配的记录（从队列移除）
        if buy_rec  and buy_rec  in self._pending: self._pending.remove(buy_rec)
        if sell_rec and sell_rec in self._pending: self._pending.remove(sell_rec)

    def get_analysis(self):
        return {"trades": self.trades}


def run_backtest(
    symbol: str,
    market: str,
    strategy_key: str,
    start: str = BACKTEST_START,
    end: str   = BACKTEST_END,
    cash: float = INITIAL_CASH,
    params: dict = None,
) -> dict:
    """
    执行回测并返回结果字典

    参数:
        symbol:       股票代码（如 '600519'、'AAPL'、'00700'）
        market:       市场类型 'cn'|'hk'|'us'
        strategy_key: 策略名称（见 strategies.STRATEGIES）
        start/end:    回测区间
        cash:         初始资金
        params:       策略参数覆盖（可选）
    """
    logger.info(f"开始回测 market={market} symbol={symbol} strategy={strategy_key} {start}~{end}")

    # 标准化市场参数（shsz/gem/star → cn/hk/us）
    market = normalize_market(market)

    # 1. 获取数据
    fetcher = DataFetcher()
    if market == "cn":
        df = fetcher.get_cn_stock(symbol, start, end)
    elif market == "hk":
        df = fetcher.get_hk_stock(symbol, start, end)
    elif market == "us":
        df = fetcher.get_us_stock(symbol, start, end)
    else:
        return {"error": f"不支持的市场: {market}"}

    if df.empty:
        return {"error": "数据获取失败，请检查 symbol 和日期范围"}

    if len(df) < 60:
        return {"error": f"数据不足（仅获取到 {len(df)} 条，需要至少 60 个交易日）。请将开始日期提前，建议区间不少于 3 个月。"}

    # 2. 转换为 Backtrader 数据格式
    data_feed = bt.feeds.PandasData(
        dataname=df,
        open="open", high="high", low="low",
        close="close", volume="volume",
    )

    # 3. 初始化 Cerebro
    cerebro = bt.Cerebro()
    cerebro.adddata(data_feed)
    cerebro.broker.setcash(cash)
    # v13: 真实A股交易成本模型
    # 券商佣金万三（双向）+ 印花税千一（仅卖出）+ 过户费万0.5（双向，沪市）
    # 使用backtrader的CommInfoBase实现非对称费率
    class CNStockCommInfo(bt.CommInfoBase):
        """A股真实费率：买入=万三佣金+过户费，卖出=万三佣金+印花税千一+过户费"""
        params = (
            ("commission", 0.0003),     # 券商佣金万三（双向）
            ("stamp_tax",   0.001),     # 印花税千一（仅卖出）
            ("transfer_fee", 0.00005),  # 过户费万0.5（双向）
            ("stocklike", True),
            ("commtype", bt.CommInfoBase.COMM_PERC),
        )

        def _getcommission(self, size, price, pseudoexec):
            # 佣金（双向）
            comm = abs(size) * price * self.p.commission
            # 过户费（双向）
            comm += abs(size) * price * self.p.transfer_fee
            return comm

        def getcommissionvalues(self, size, price):
            # 佣金（双向）
            comm = abs(size) * price * self.p.commission
            # 过户费（双向）
            comm += abs(size) * price * self.p.transfer_fee
            # 印花税（仅卖出，size<0）
            if size < 0:
                comm += abs(size) * price * self.p.stamp_tax
            return comm, 0.0  # (commission, margin)

    comm_info = CNStockCommInfo()
    cerebro.broker.addcommissioninfo(comm_info)
    # v13: 真实滑点（A股买一卖一价差约0.1%~0.2%）
    cerebro.broker.set_slippage_perc(perc=0.002)

    # 4. 加载策略
    strategy_info = STRATEGIES[strategy_key]
    strategy_class = strategy_info["class"]
    strategy_params = {**strategy_info["params"], **(params or {}), "printlog": False}
    
    # v6: 组合策略需要预加载市场状态 CSV
    if strategy_info.get("needs_regime") and _REGIME_CSV:
        strategy_params["regime_file"] = _REGIME_CSV
        logger.info(f"组合策略加载市场状态: {_REGIME_CSV}")
    
    cerebro.addstrategy(strategy_class, **strategy_params)

    # 5. 添加分析器
    cerebro.addanalyzer(bt.analyzers.DrawDown,     _name="drawdown")
    cerebro.addanalyzer(bt.analyzers.Returns,      _name="returns")
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="trades")
    cerebro.addanalyzer(bt.analyzers.TimeReturn,   _name="timereturn")
    cerebro.addanalyzer(QuantAnalyzer, _name="quant")

    start_value = cerebro.broker.getvalue()

    # 6. 执行回测
    try:
        results = cerebro.run()
    except (IndexError, ValueError, ZeroDivisionError) as e:
        row_count = len(df)
        return {"error": f"数据量不足（共 {row_count} 条），策略计算均线/指标需要至少 60 个交易日。请将开始日期提前至少 3 个月。"}
    except Exception as e:
        logger.exception("回测执行异常")
        return {"error": f"回测异常: {str(e)}"}
    strat = results[0]

    end_value = cerebro.broker.getvalue()
    total_return = (end_value - start_value) / start_value * 100

    # 7. 汇总结果
    drawdown    = strat.analyzers.drawdown.get_analysis()
    trades      = strat.analyzers.trades.get_analysis()
    quant       = strat.analyzers.quant.get_analysis()
    time_return = strat.analyzers.timereturn.get_analysis()

    # 夏普比率：行业标准年化公式，过滤空仓日（收益=0）
    # TimeReturn 空仓日返回0，若直接纳入计算会压低波动率导致夏普失真
    # 只保留有意义的交易日（账户价值发生变化的日）
    daily_rets = np.array(list(time_return.values()))
    active_rets = daily_rets[daily_rets != 0]   # 仅持仓/活跃日
    if len(active_rets) > 5:
        rf_daily   = (1.03 ** (1 / 252)) - 1
        excess     = active_rets - rf_daily
        std_excess = np.std(excess, ddof=1)
        sharpe_ratio = float(np.mean(excess) / std_excess * np.sqrt(252)) if std_excess > 0 else 0.0
    elif len(daily_rets) > 1:
        # 交易日极少时退回全量计算
        rf_daily   = (1.03 ** (1 / 252)) - 1
        excess     = daily_rets - rf_daily
        std_excess = np.std(excess, ddof=1)
        sharpe_ratio = float(np.mean(excess) / std_excess * np.sqrt(252)) if std_excess > 0 else 0.0
    else:
        sharpe_ratio = 0.0

    trade_total = trades.get("total", {}).get("total", 0)
    trade_won   = trades.get("won",   {}).get("total", 0)
    win_rate    = round(trade_won / trade_total * 100, 2) if trade_total > 0 else 0

    result = {
        "symbol":        symbol,
        "market":        market,
        "strategy":      strategy_info["name"],
        "start":         start,
        "end":           end,
        "initial_cash":  cash,
        "final_value":   round(end_value, 2),
        "total_return":  round(total_return, 2),
        "sharpe_ratio":  round(sharpe_ratio, 4),
        "max_drawdown":  round(drawdown.get("max", {}).get("drawdown", 0), 2),
        "total_trades":  trade_total,
        "win_rate":      win_rate,
        "trade_list":    quant["trades"],
    }
    logger.info(f"回测完成: 收益率={result['total_return']}% 夏普={result['sharpe_ratio']} 胜率={win_rate}%")
    return result


if __name__ == "__main__":
    # 快速测试：茅台双均线回测
    r = run_backtest("600519", "cn", "dual_ma", "2022-01-01", "2024-01-01")
    for k, v in r.items():
        if k != "trade_list":
            print(f"{k}: {v}")
