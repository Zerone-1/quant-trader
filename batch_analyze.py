#!/usr/bin/env python3
"""
批量回测分析脚本 — 对沪深主板所有股票运行全部 8 个策略（v6 含组合策略）
特点：
  1. baostock 连接复用（一次 login，全量拉取后 logout）
  2. 8 策略共享同一份数据，避免重复拉取
  3. 断点续传（已完成的股票写入 CSV，中断后可继续）
  4. 输出按策略分组的全局统计 + 诊断报告
  5. v6: 组合策略自动加载市场状态 CSV

用法：
  cd /Users/fengwei/quant-trader
  python batch_analyze.py
"""
import os
import sys
import io
import time
import warnings
import backtrader as bt
import baostock as bs
import pandas as pd
import numpy as np
from datetime import datetime
from loguru import logger

# 项目目录加入 sys.path
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)

from config import INITIAL_CASH, BACKTEST_START, BACKTEST_END
from strategies import STRATEGIES
from backtest_engine import QuantAnalyzer

warnings.filterwarnings("ignore")

# ===== 配置 =====
OUTPUT_DIR = os.path.join(PROJECT_DIR, "batch_results")
CSV_FILE = os.path.join(OUTPUT_DIR, "raw_results.csv")       # v3 结果
CSV_V2_FILE = os.path.join(OUTPUT_DIR, "raw_results_v2.csv")  # v2 备份
REPORT_FILE = os.path.join(OUTPUT_DIR, "strategy_summary.txt")
COMPARE_FILE = os.path.join(OUTPUT_DIR, "v2_vs_v3_comparison.txt")

TARGET_PCT = 0.95


# ===== 工具函数 =====

def suppress_stdout():
    """静默 baostock 输出"""
    old = sys.stdout
    sys.stdout = io.StringIO()
    return old


def restore_stdout(old):
    sys.stdout = old


def get_cn_stock_list():
    """
    从 baostock 获取全量 A 股列表，多层过滤：
    1. 基础过滤：排除创业板(300)、科创板(688)、指数(399)
    2. v4 新增：排除 ST/*ST 股票
    3. v4 新增：排除次新股（上市不足 2 年，基于上市日期）
    4. v4 新增：排除低流动性股票（上市日期作为粗筛，具体在数据拉取后二次过滤）
    """
    old = suppress_stdout()
    try:
        lg = bs.login()
        # 使用最后一个确定可用的交易日作为查询日期（不能是未来日期）
        list_date = min(BACKTEST_END, "2025-12-31")
        rs = bs.query_all_stock(day=list_date)
        all_stocks = []
        while (rs.error_code == "0") and rs.next():
            row = rs.get_row_data()
            # row: [code(e.g. "sh.600519"), tradeStatus("1"), code_name]
            bs_code = row[0]
            status = row[1]
            name = row[2] if len(row) > 2 else ""
            if status != "1":
                continue
            parts = bs_code.split(".")
            if len(parts) != 2:
                continue
            code = parts[1]
            # 只取6位数字代码
            if not code.isdigit() or len(code) != 6:
                continue
            # 排除指数(399)、创业板(300/301/302)、科创板(688/689)
            if code.startswith("399") or code.startswith("300") or code.startswith("688"):
                continue
            # v4: 排除 ST/*ST 股票
            if "ST" in name.upper():
                continue
            all_stocks.append((code, name))

        # v4: 排除次新股
        # 简化方案：排除以 001/002/003/300 开头的深市股票中上市不足 2 年的
        # 以及以 60 开头的沪市股票中代码 > 688000 的（近期新股代码更大）
        # 由于逐个查询 IPO 日期太慢（3726只×每次查询），改为保守过滤：
        # 只排除 688xxx（科创板，已排除）和 301xxx（创业板注册制次新股）
        cutoff_code = int(list_date[:4]) * 10000  # 如 2025 → 20250000
        stocks = []
        for code, name in all_stocks:
            code_int = int(code)
            # 排除 301xxx（创业板注册制次新股）和 605xxx+（沪市注册制次新股）
            if code.startswith("301") or (code.startswith("60") and code_int >= 605000):
                continue
            stocks.append((code, name))

        bs.logout()
        restore_stdout(old)
        logger.info(f"获取沪深主板股票列表：原始 {len(all_stocks)} 只 → 过滤后 {len(stocks)} 只"
                     f"（排除 ST/次新股 {(len(all_stocks) - len(stocks))} 只）")
        return stocks
    except Exception as e:
        restore_stdout(old)
        logger.error(f"获取股票列表失败: {e}")
        return []


def is_low_liquidity(df):
    """
    v4: 判断股票是否低流动性。
    条件：日均成交额低于 3000 万元 或 近 20 日有超过 5 天成交额低于 500 万
    """
    if len(df) < 20:
        return True
    recent = df.tail(60)
    # baostock 只提供 volume，没有成交额；用 volume * close 近似成交额
    amount = recent["volume"] * recent["close"]
    avg_amount = amount.mean()
    # 低流动性判断
    if avg_amount < 3_000_000:  # 日均成交额低于 3000 万
        return True
    # 近 20 日有超过 5 天成交额极低（低于 500 万）
    last20 = amount.tail(20)
    if (last20 < 500_000).sum() > 5:
        return True
    return False


def fetch_cn_data(bs_code, start, end, warmup_days=250):
    """
    用已建立的 baostock 连接获取单只股票数据。
    v4: 默认额外拉取 warmup_days 天的预热数据（给 EMA200 等长周期指标留出计算空间）。
    实际返回的数据从原始 start 日期开始（不包含预热数据）。
    """
    # v4: 计算预热开始日期
    from datetime import timedelta
    warmup_start = (pd.Timestamp(start) - timedelta(days=int(warmup_days * 1.5))).strftime("%Y-%m-%d")
    
    rs = bs.query_history_k_data_plus(
        bs_code,
        "date,open,high,low,close,volume",
        start_date=warmup_start,
        end_date=end,
        frequency="d",
        adjustflag="2",
    )
    rows = []
    while (rs.error_code == "0") and rs.next():
        rows.append(rs.get_row_data())
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=rs.fields)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["date"] = pd.to_datetime(df["date"])
    df.set_index("date", inplace=True)
    df.dropna(inplace=True)
    return df


def run_single_backtest(df, strategy_key, regime_file=None):
    """对单只股票运行单个策略回测，返回结果字典"""
    if df.empty or len(df) < 60:
        return None

    strategy_info = STRATEGIES[strategy_key]
    strategy_class = strategy_info["class"]
    strategy_params = {**strategy_info["params"], "printlog": False}

    # v6: 组合策略需要预加载市场状态 CSV
    if strategy_info.get("needs_regime") and regime_file:
        strategy_params["regime_file"] = regime_file

    data_feed = bt.feeds.PandasData(
        dataname=df,
        open="open", high="high", low="low",
        close="close", volume="volume",
    )

    cerebro = bt.Cerebro()
    cerebro.adddata(data_feed)
    cerebro.broker.setcash(INITIAL_CASH)
    cerebro.broker.setcommission(commission=0.001)
    cerebro.addstrategy(strategy_class, **strategy_params)
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")
    cerebro.addanalyzer(bt.analyzers.Returns, _name="returns")
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="trades")
    cerebro.addanalyzer(bt.analyzers.TimeReturn, _name="timereturn")
    cerebro.addanalyzer(QuantAnalyzer, _name="quant")

    start_value = cerebro.broker.getvalue()
    try:
        results = cerebro.run()
    except Exception:
        return None

    strat = results[0]
    end_value = cerebro.broker.getvalue()
    total_return = (end_value - start_value) / start_value * 100

    drawdown = strat.analyzers.drawdown.get_analysis()
    trades = strat.analyzers.trades.get_analysis()
    time_return = strat.analyzers.timereturn.get_analysis()

    # 夏普比率
    daily_rets = np.array(list(time_return.values()))
    active_rets = daily_rets[daily_rets != 0]
    if len(active_rets) > 5:
        rf_daily = (1.03 ** (1 / 252)) - 1
        excess = active_rets - rf_daily
        std_excess = np.std(excess, ddof=1)
        sharpe = float(np.mean(excess) / std_excess * np.sqrt(252)) if std_excess > 0 else 0.0
    else:
        sharpe = 0.0

    trade_total = trades.get("total", {}).get("total", 0)
    trade_won = trades.get("won", {}).get("total", 0)
    win_rate = round(trade_won / trade_total * 100, 2) if trade_total > 0 else 0

    return {
        "symbol": df.attrs.get("symbol", ""),
        "name": df.attrs.get("name", ""),
        "strategy_key": strategy_key,
        "strategy_name": strategy_info["name"],
        "total_return": round(total_return, 2),
        "sharpe_ratio": round(sharpe, 4),
        "max_drawdown": round(drawdown.get("max", {}).get("drawdown", 0), 2),
        "total_trades": trade_total,
        "win_rate": win_rate,
        "data_points": len(df),
    }


def load_existing_results():
    """加载已有的 CSV 结果（断点续传）"""
    if os.path.exists(CSV_FILE):
        df = pd.read_csv(CSV_FILE)
        logger.info(f"加载已有结果：{len(df)} 条记录")
        return df
    return pd.DataFrame()


def is_already_done(existing_df, symbol, strategy_key):
    """检查某只股票的某个策略是否已经跑过"""
    if existing_df.empty:
        return False
    mask = (existing_df["symbol"] == symbol) & (existing_df["strategy_key"] == strategy_key)
    return mask.any()


def save_results(results_df):
    """保存结果到 CSV"""
    results_df.to_csv(CSV_FILE, index=False, encoding="utf-8-sig")
    logger.info(f"结果已保存：{CSV_FILE}（{len(results_df)} 条）")


# ===== 主流程 =====

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # v6: 设置市场状态 CSV 路径（供组合策略使用）
    regime_file = os.path.join(PROJECT_DIR, "data", "market_regime.csv")
    if os.path.exists(regime_file):
        logger.info(f"市场状态 CSV: {regime_file}")
    else:
        regime_file = None
        logger.warning("未找到市场状态 CSV，组合策略将使用默认中性权重")

    # 备份 v2 结果（如果存在）
    if os.path.exists(CSV_FILE) and not os.path.exists(CSV_V2_FILE):
        import shutil
        shutil.copy2(CSV_FILE, CSV_V2_FILE)
        logger.info(f"v2 结果已备份到 {CSV_V2_FILE}")

    # 1. 获取股票列表
    logger.info("====== 批量回测分析开始 ======")
    logger.info(f"回测区间：{BACKTEST_START} ~ {BACKTEST_END}")
    stock_list = get_cn_stock_list()
    if not stock_list:
        logger.error("无法获取股票列表，退出")
        return

    # 2. 加载已有结果（断点续传）
    results_df = load_existing_results()

    # 确定哪些股票-策略组合还需要跑
    strategy_keys = list(STRATEGIES.keys())
    pending = []
    for code, name in stock_list:
        for sk in strategy_keys:
            if not is_already_done(results_df, code, sk):
                pending.append((code, name, sk))

    total_tasks = len(pending)
    done_count = len(results_df)
    total_count = len(stock_list) * len(strategy_keys)
    logger.info(f"总计 {total_count} 个回测任务，已完成 {done_count}，待执行 {total_tasks}")

    if total_tasks == 0:
        logger.info("所有任务已完成，直接生成报告")
    else:
        # 3. baostock 连接复用
        old = suppress_stdout()
        lg = bs.login()
        restore_stdout(old)
        logger.info("baostock 连接已建立")

        # 4. 批量回测
        start_time = time.time()
        error_count = 0
        batch_size = 50  # 每 50 只股票打印一次进度

        # 缓存数据：避免同一只股票重复拉取
        data_cache = {}

        for i, (code, name, sk) in enumerate(pending):
            # 进度报告
            if (i + 1) % batch_size == 0 or i == 0:
                elapsed = time.time() - start_time
                speed = (i + 1) / elapsed if elapsed > 0 else 0
                eta = (total_tasks - i - 1) / speed if speed > 0 else 0
                logger.info(
                    f"进度：{done_count + i + 1}/{total_count} "
                    f"({(done_count + i + 1) / total_count * 100:.1f}%) | "
                    f"速度：{speed:.1f} 个/秒 | 预计剩余：{eta / 60:.1f} 分钟"
                )

            try:
                # 拉取数据（复用缓存）
                if code not in data_cache:
                    prefix = "sh" if code.startswith("6") else "sz"
                    bs_code = f"{prefix}.{code}"
                    df = fetch_cn_data(bs_code, BACKTEST_START, BACKTEST_END)
                    df.attrs["symbol"] = code
                    df.attrs["name"] = name
                    data_cache[code] = df
                    # 每 100 只清理一次缓存（防止内存过大）
                    if len(data_cache) > 100:
                        # 保留最近 50 只
                        keys = list(data_cache.keys())
                        for k in keys[:-50]:
                            del data_cache[k]
                else:
                    df = data_cache[code]

                # v4: 低流动性过滤（只在第一个策略时检查，标记跳过后续策略）
                if sk == strategy_keys[0] and is_low_liquidity(df):
                    # 将该股票的所有策略标记为已完成（跳过），避免重复检查
                    for skip_sk in strategy_keys:
                        if not is_already_done(results_df, code, skip_sk):
                            results_df = pd.concat(
                                [results_df, pd.DataFrame([{
                                    "symbol": code, "name": name,
                                    "strategy_key": skip_sk,
                                    "strategy_name": STRATEGIES[skip_sk]["name"],
                                    "total_return": 0, "sharpe_ratio": 0,
                                    "max_drawdown": 0, "total_trades": 0,
                                    "win_rate": 0, "data_points": len(df),
                                }])], ignore_index=True
                            )
                    if len(results_df) % 10 == 0:
                        save_results(results_df)
                    continue

                # 运行回测（v4c: 添加单只股票 30 秒超时保护，防止死循环）
                try:
                    import signal

                    class BacktestTimeout(Exception):
                        pass

                    def _timeout_handler(signum, frame):
                        raise BacktestTimeout(f"{code} {sk} 回测超时(30s)")

                    old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
                    signal.alarm(30)  # 30 秒超时
                    try:
                        result = run_single_backtest(df, sk, regime_file=regime_file)
                    finally:
                        signal.alarm(0)
                        signal.signal(signal.SIGALRM, old_handler)
                except BacktestTimeout as e:
                    logger.warning(str(e))
                    result = None

                if result:
                    results_df = pd.concat(
                        [results_df, pd.DataFrame([result])], ignore_index=True
                    )
                    # 每 10 条保存一次（防止中断丢失）
                    if len(results_df) % 10 == 0:
                        save_results(results_df)
            except Exception as e:
                error_count += 1
                if error_count <= 5:
                    logger.warning(f"{code} {sk} 出错: {e}")

        # 5. baostock 登出
        old = suppress_stdout()
        bs.logout()
        restore_stdout(old)
        logger.info("baostock 连接已关闭")

        # 保存最终结果
        save_results(results_df)

        elapsed = time.time() - start_time
        logger.info(
            f"回测完成！总计 {done_count + total_tasks} 个任务，"
            f"耗时 {elapsed / 60:.1f} 分钟，错误 {error_count} 个"
        )

    # 6. 生成分析报告
    generate_report(results_df)

    # 7. v2 vs v3 对比报告
    if os.path.exists(CSV_V2_FILE):
        generate_comparison(CSV_V2_FILE, CSV_FILE)


def generate_report(df):
    """基于回测结果生成全局统计 + 策略诊断报告"""
    if df.empty:
        logger.warning("无回测结果可分析")
        return

    lines = []
    lines.append("=" * 80)
    lines.append("沪深主板 8 策略批量回测分析报告 (v6 市场状态+策略组合)")
    lines.append(f"回测区间：{BACKTEST_START} ~ {BACKTEST_END}")
    lines.append(f"v6: 市场状态检测 + 组合策略动态权重 | 继承v5: 反转/趋势策略精准优化")
    lines.append(f"初始资金：{INITIAL_CASH:,.0f} 元  |  手续费：万分之十（双边）")
    lines.append(f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"总样本量：{len(df)} 条回测记录")
    lines.append("=" * 80)

    # ===== 全局概览 =====
    total_stocks = df["symbol"].nunique()
    lines.append(f"\n涵盖股票数量：{total_stocks} 只")

    # ===== 按策略分组统计 =====
    lines.append("\n" + "=" * 80)
    lines.append("一、各策略全局统计")
    lines.append("=" * 80)

    strategy_stats = {}
    for sk in STRATEGIES.keys():
        sdf = df[df["strategy_key"] == sk]
        if sdf.empty:
            continue
        stats = {
            "name": STRATEGIES[sk]["name"],
            "total": len(sdf),
            "zero_trade": int((sdf["total_trades"] == 0).sum()),
            "zero_trade_pct": round((sdf["total_trades"] == 0).mean() * 100, 1),
            "avg_return": round(sdf["total_return"].mean(), 2),
            "median_return": round(sdf["total_return"].median(), 2),
            "pos_return_pct": round((sdf["total_return"] > 0).mean() * 100, 1),
            "avg_sharpe": round(sdf["sharpe_ratio"].mean(), 4),
            "avg_drawdown": round(sdf["max_drawdown"].mean(), 2),
            "avg_win_rate": round(sdf["win_rate"].mean(), 2),
            "avg_trades": round(sdf["total_trades"].mean(), 1),
            "max_return": sdf["total_return"].max(),
            "min_return": sdf["total_return"].min(),
        }
        strategy_stats[sk] = stats

        lines.append(f"\n{'─' * 60}")
        lines.append(f"  策略：{stats['name']} ({sk})")
        lines.append(f"{'─' * 60}")
        lines.append(f"  回测股票数：    {stats['total']} 只")
        lines.append(f"  零交易股票数：  {stats['zero_trade']} 只 ({stats['zero_trade_pct']}%)")
        lines.append(f"  平均收益率：    {stats['avg_return']}%")
        lines.append(f"  中位数收益率：  {stats['median_return']}%")
        lines.append(f"  正收益占比：    {stats['pos_return_pct']}%")
        lines.append(f"  平均夏普比率：  {stats['avg_sharpe']}")
        lines.append(f"  平均最大回撤：  {stats['avg_drawdown']}%")
        lines.append(f"  平均胜率：      {stats['avg_win_rate']}%")
        lines.append(f"  平均交易次数：  {stats['avg_trades']}")
        lines.append(f"  最高收益率：    {stats['max_return']}%")
        lines.append(f"  最低收益率：    {stats['min_return']}%")

    # ===== 汇总对比表 =====
    lines.append("\n" + "=" * 80)
    lines.append("二、策略横向对比")
    lines.append("=" * 80)
    header = f"{'策略':<16} {'平均收益':>8} {'中位数':>8} {'正收益%':>8} {'夏普':>7} {'回撤':>7} {'胜率':>7} {'零交易%':>8} {'平均交易':>8}"
    lines.append(header)
    lines.append("─" * len(header))
    for sk, s in strategy_stats.items():
        line = (
            f"{s['name']:<14} "
            f"{s['avg_return']:>7.2f}% "
            f"{s['median_return']:>7.2f}% "
            f"{s['pos_return_pct']:>7.1f}% "
            f"{s['avg_sharpe']:>7.3f} "
            f"{s['avg_drawdown']:>6.2f}% "
            f"{s['avg_win_rate']:>6.1f}% "
            f"{s['zero_trade_pct']:>7.1f}% "
            f"{s['avg_trades']:>7.1f}"
        )
        lines.append(line)

    # ===== Top/Bottom 排名 =====
    lines.append("\n" + "=" * 80)
    lines.append("三、各策略 Top 10 / Bottom 10 股票")
    lines.append("=" * 80)

    for sk, s in strategy_stats.items():
        sdf = df[df["strategy_key"] == sk].copy()
        lines.append(f"\n--- {s['name']} ({sk}) ---")

        # Top 10
        top10 = sdf.nlargest(10, "total_return")
        lines.append(f"  📈 Top 10（收益率最高）：")
        for _, row in top10.iterrows():
            lines.append(
                f"    {row['symbol']} {row['name']:<10} "
                f"收益:{row['total_return']:>8.2f}% "
                f"夏普:{row['sharpe_ratio']:>7.3f} "
                f"胜率:{row['win_rate']:>5.1f}% "
                f"交易:{row['total_trades']:>3}次"
            )

        # Bottom 10
        bot10 = sdf.nsmallest(10, "total_return")
        lines.append(f"  📉 Bottom 10（收益率最低）：")
        for _, row in bot10.iterrows():
            lines.append(
                f"    {row['symbol']} {row['name']:<10} "
                f"收益:{row['total_return']:>8.2f}% "
                f"夏普:{row['sharpe_ratio']:>7.3f} "
                f"胜率:{row['win_rate']:>5.1f}% "
                f"交易:{row['total_trades']:>3}次"
            )

    # ===== 策略诊断与改进建议 =====
    lines.append("\n" + "=" * 80)
    lines.append("四、策略诊断与改进建议")
    lines.append("=" * 80)

    for sk, s in strategy_stats.items():
        lines.append(f"\n{'─' * 60}")
        lines.append(f"  【{s['name']}】诊断")

        issues = []
        suggestions = []

        # 零交易率过高
        if s["zero_trade_pct"] > 50:
            issues.append(
                f"零交易率极高 ({s['zero_trade_pct']}%)，超过一半股票未产生任何交易"
            )
            suggestions.append(
                "→ 过滤条件过严，建议放宽入场条件（如降低 ADX 阈值、放宽趋势过滤、减少确认条件）"
            )
        elif s["zero_trade_pct"] > 30:
            issues.append(
                f"零交易率偏高 ({s['zero_trade_pct']}%)，约三分之一股票无交易"
            )
            suggestions.append(
                "→ 可考虑适度放宽过滤条件，或增加不同市场环境下的策略分支"
            )

        # 平均收益为负
        if s["avg_return"] < 0:
            issues.append(
                f"平均收益率为负 ({s['avg_return']}%)，策略整体亏损"
            )
            if s["avg_drawdown"] > 20:
                suggestions.append(
                    f"→ 平均回撤 {s['avg_drawdown']}%，止损可能过松或趋势过滤失效导致逆势持仓"
                )
            if s["avg_win_rate"] < 40:
                suggestions.append(
                    f"→ 胜率仅 {s['avg_win_rate']}%，入场信号质量差，需优化入场条件"
                )
            suggestions.append("→ 建议检查策略在熊市/震荡市的表现，考虑增加空仓等待机制")

        # 正收益占比低
        if s["pos_return_pct"] < 40:
            issues.append(
                f"仅 {s['pos_return_pct']}% 的股票获得正收益，策略普适性差"
            )
            suggestions.append("→ 策略可能只适合特定类型的股票（如趋势股/大盘股），建议加入股票筛选器")

        # 回撤过大
        if s["avg_drawdown"] > 25:
            issues.append(
                f"平均最大回撤 {s['avg_drawdown']}%，风险偏高"
            )
            suggestions.append("→ 建议收紧止损（降低 ATR 止损倍数）或增加趋势反转过滤")

        # 胜率过低
        if s["avg_win_rate"] < 35:
            issues.append(
                f"平均胜率 {s['avg_win_rate']}%，交易质量差"
            )
            suggestions.append("→ 入场信号可能含过多噪音，考虑增加确认条件或优化参数")

        # 交易次数过少
        if s["avg_trades"] < 2:
            issues.append(
                f"平均交易次数仅 {s['avg_trades']}，样本不足难以评估策略有效性"
            )
            suggestions.append("→ 策略过于保守，可考虑缩短均线周期或降低阈值")

        # 如果没有明显问题
        if not issues:
            issues.append("未发现严重问题")

        for iss in issues:
            lines.append(f"  ⚠️  {iss}")
        for sug in suggestions:
            lines.append(f"  💡 {sug}")

    # ===== 全局改进建议 =====
    lines.append("\n" + "=" * 80)
    lines.append("五、全局改进方向")
    lines.append("=" * 80)

    # 计算全局统计
    all_avg = df["total_return"].mean()
    all_pos = (df["total_return"] > 0).mean() * 100
    avg_zero = df[df["total_trades"] == 0].groupby("strategy_key").size()
    total_stocks_all = df.groupby("strategy_key")["symbol"].nunique()

    lines.append("")
    lines.append(f"  全市场 7 策略平均收益率：{all_avg:.2f}%")
    lines.append(f"  全市场正收益占比：{all_pos:.1f}%")
    lines.append("")
    lines.append("  核心问题分析：")

    # 分析回测区间的市场特征
    start_year = int(BACKTEST_START[:4])
    end_year = int(BACKTEST_END[:4])
    lines.append(
        f"  📊 {start_year}-{end_year} 年 A 股市场经历了完整牛熊周期"
        f"（2017蓝筹牛市、2018熊市、2019-2020结构牛、2021顶部、2022-2024下行），"
        "覆盖了多种市场环境，能更全面验证策略的普适性。"
    )
    lines.append("")

    lines.append("  🔑 关键改进方向：")
    lines.append("")
    lines.append("  1. 增加市场环境识别模块")
    lines.append("     → 区分牛市/熊市/震荡市，熊市自动空仓或降低仓位")
    lines.append("     → 可用 MA200 方向 + 成交量趋势 + 市场宽度指标综合判断")
    lines.append("")
    lines.append("  2. 引入动态仓位管理")
    lines.append("     → 当前策略固定 95% 仓位，建议改为根据信号强度/市场状态动态调整")
    lines.append("     → 强趋势时满仓，震荡市半仓，弱势时空仓")
    lines.append("")
    lines.append("  3. 优化止损策略")
    lines.append("     → ATR 止损倍数可考虑动态调整（波动率低时收紧，波动率高时放宽）")
    lines.append("     → 增加时间止损（持仓超过 N 天无盈利则出场）")
    lines.append("")
    lines.append("  4. 增加股票筛选器")
    lines.append("     → 只对流动性好、趋势性强的股票运行策略（如排除 ST/次新/低成交股）")
    lines.append("     → 增加板块轮动过滤，只做多强势板块的龙头股")
    lines.append("")
    lines.append("  5. 参数自适应")
    lines.append("     → 当前参数为固定值，不同股票/行业适用不同参数")
    lines.append("     → 可考虑根据股票特性（波动率/市值/行业）动态选择参数组")

    # ===== 附加统计：按收益区间分布 =====
    lines.append("\n" + "=" * 80)
    lines.append("六、各策略收益率分布（收益区间占比）")
    lines.append("=" * 80)

    bins = [-100, -30, -10, 0, 10, 30, 100, 1000]
    bin_labels = ["<-30%", "-30~-10%", "-10~0%", "0~10%", "10~30%", "30~100%", ">100%"]

    for sk in STRATEGIES.keys():
        sdf = df[df["strategy_key"] == sk]
        if sdf.empty:
            continue
        cuts = pd.cut(sdf["total_return"], bins=bins, labels=bin_labels, right=True)
        dist = cuts.value_counts(normalize=True).reindex(bin_labels, fill_value=0) * 100
        line = f"  {STRATEGIES[sk]['name']:<14}: "
        line += " | ".join(f"{l}={v:>5.1f}%" for l, v in zip(bin_labels, dist))
        lines.append(line)

    # ===== 输出报告 =====
    report = "\n".join(lines)
    print(report)
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write(report)
    logger.info(f"报告已生成：{REPORT_FILE}")

    # 同时输出 CSV 格式的策略统计
    stats_csv = os.path.join(OUTPUT_DIR, "strategy_stats.csv")
    stats_rows = []
    for sk, s in strategy_stats.items():
        stats_rows.append({
            "strategy_key": sk,
            "strategy_name": s["name"],
            "total_stocks": s["total"],
            "zero_trade_count": s["zero_trade"],
            "zero_trade_pct": s["zero_trade_pct"],
            "avg_return": s["avg_return"],
            "median_return": s["median_return"],
            "pos_return_pct": s["pos_return_pct"],
            "avg_sharpe": s["avg_sharpe"],
            "avg_drawdown": s["avg_drawdown"],
            "avg_win_rate": s["avg_win_rate"],
            "avg_trades": s["avg_trades"],
            "max_return": s["max_return"],
            "min_return": s["min_return"],
        })
    stats_df = pd.DataFrame(stats_rows)
    stats_df.to_csv(stats_csv, index=False, encoding="utf-8-sig")
    logger.info(f"策略统计已保存：{stats_csv}")


def generate_comparison(v2_csv, v3_csv):
    """生成 v2 vs v3 策略对比报告"""
    v2_df = pd.read_csv(v2_csv)
    v3_df = pd.read_csv(v3_csv)

    lines = []
    lines.append("=" * 80)
    lines.append("v2 vs v3 策略优化对比报告")
    lines.append(f"v2 回测记录：{len(v2_df)} 条 | v3 回测记录：{len(v3_df)} 条")
    lines.append(f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 80)

    # 按策略统计 v2 和 v3 的核心指标
    lines.append("\n" + "=" * 80)
    lines.append("一、策略核心指标对比")
    lines.append("=" * 80)

    header = (
        f"{'策略':<14} | {'指标':<10} | {'v2':>10} | {'v3':>10} | {'变化':>10}"
    )
    lines.append(header)
    lines.append("─" * len(header))

    metrics = [
        ("avg_return", "平均收益", True),
        ("pos_return_pct", "正收益%", True),
        ("avg_sharpe", "平均夏普", True),
        ("avg_drawdown", "平均回撤", False),  # 越小越好
        ("avg_win_rate", "平均胜率", True),
        ("zero_trade_pct", "零交易%", False),  # 越小越好
    ]

    for sk in STRATEGIES.keys():
        v2_s = v2_df[v2_df["strategy_key"] == sk]
        v3_s = v3_df[v3_df["strategy_key"] == sk]
        if v2_s.empty or v3_s.empty:
            continue

        name = STRATEGIES[sk]["name"]
        lines.append(f"\n  【{name}】")

        for col, label, higher_better in metrics:
            if col == "pos_return_pct":
                v2_val = round((v2_s["total_return"] > 0).mean() * 100, 1)
                v3_val = round((v3_s["total_return"] > 0).mean() * 100, 1)
            elif col == "zero_trade_pct":
                v2_val = round((v2_s["total_trades"] == 0).mean() * 100, 1)
                v3_val = round((v3_s["total_trades"] == 0).mean() * 100, 1)
            elif col == "avg_return":
                v2_val = round(v2_s["total_return"].mean(), 2)
                v3_val = round(v3_s["total_return"].mean(), 2)
            elif col == "avg_sharpe":
                v2_val = round(v2_s["sharpe_ratio"].mean(), 3)
                v3_val = round(v3_s["sharpe_ratio"].mean(), 3)
            elif col == "avg_drawdown":
                v2_val = round(v2_s["max_drawdown"].mean(), 2)
                v3_val = round(v3_s["max_drawdown"].mean(), 2)
            elif col == "avg_win_rate":
                v2_val = round(v2_s["win_rate"].mean(), 1)
                v3_val = round(v3_s["win_rate"].mean(), 1)
            else:
                continue

            diff = v3_val - v2_val
            if higher_better:
                arrow = "↑" if diff > 0 else ("↓" if diff < 0 else "—")
            else:
                arrow = "↑" if diff < 0 else ("↓" if diff > 0 else "—")

            sign = "+" if diff > 0 else ""
            if col in ("avg_return", "avg_drawdown"):
                diff_str = f"{sign}{diff:.2f}%"
            elif col in ("avg_sharpe",):
                diff_str = f"{sign}{diff:.3f}"
            else:
                diff_str = f"{sign}{diff:.1f}%"

            line = f"    {label:<10} | {v2_val:>10} | {v3_val:>10} | {arrow} {diff_str:>8}"
            lines.append(line)

    # ===== 汇总对比 =====
    lines.append("\n" + "=" * 80)
    lines.append("二、汇总对比")
    lines.append("=" * 80)

    v2_avg_all = v2_df["total_return"].mean()
    v3_avg_all = v3_df["total_return"].mean()
    v2_pos_all = (v2_df["total_return"] > 0).mean() * 100
    v3_pos_all = (v3_df["total_return"] > 0).mean() * 100
    v2_dd_all = v2_df["max_drawdown"].mean()
    v3_dd_all = v3_df["max_drawdown"].mean()
    v2_sharpe_all = v2_df["sharpe_ratio"].mean()
    v3_sharpe_all = v3_df["sharpe_ratio"].mean()

    lines.append(f"\n  全策略平均收益率：v2={v2_avg_all:.2f}% → v3={v3_avg_all:.2f}% ({'+' if v3_avg_all-v2_avg_all>0 else ''}{v3_avg_all-v2_avg_all:.2f}%)")
    lines.append(f"  全策略正收益占比：v2={v2_pos_all:.1f}% → v3={v3_pos_all:.1f}% ({'+' if v3_pos_all-v2_pos_all>0 else ''}{v3_pos_all-v2_pos_all:.1f}%)")
    lines.append(f"  全策略平均回撤：  v2={v2_dd_all:.2f}% → v3={v3_dd_all:.2f}% ({'+' if v3_dd_all-v2_dd_all>0 else ''}{v3_dd_all-v2_dd_all:.2f}%)")
    lines.append(f"  全策略平均夏普：  v2={v2_sharpe_all:.3f} → v3={v3_sharpe_all:.3f} ({'+' if v3_sharpe_all-v2_sharpe_all>0 else ''}{v3_sharpe_all-v2_sharpe_all:.3f})")

    # ===== 优化效果评估 =====
    lines.append("\n" + "=" * 80)
    lines.append("三、优化效果评估")
    lines.append("=" * 80)

    improved_count = 0
    worsened_count = 0
    for sk in STRATEGIES.keys():
        v2_s = v2_df[v2_df["strategy_key"] == sk]
        v3_s = v3_df[v3_df["strategy_key"] == sk]
        if v2_s.empty or v3_s.empty:
            continue
        v2_ret = v2_s["total_return"].mean()
        v3_ret = v3_s["total_return"].mean()
        name = STRATEGIES[sk]["name"]
        if v3_ret > v2_ret:
            improved_count += 1
            lines.append(f"  ✅ {name}：{v2_ret:+.2f}% → {v3_ret:+.2f}%（提升 {'+' if v3_ret-v2_ret>0 else ''}{v3_ret-v2_ret:.2f}%）")
        else:
            worsened_count += 1
            lines.append(f"  ❌ {name}：{v2_ret:+.2f}% → {v3_ret:+.2f}%（下降 {v3_ret-v2_ret:.2f}%）")

    lines.append(f"\n  总结：{improved_count} 个策略提升，{worsened_count} 个策略下降")

    # ===== 输出报告 =====
    report = "\n".join(lines)
    print(report)
    with open(COMPARE_FILE, "w", encoding="utf-8") as f:
        f.write(report)
    logger.info(f"对比报告已生成：{COMPARE_FILE}")


if __name__ == "__main__":
    main()
