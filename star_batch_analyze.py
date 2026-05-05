#!/usr/bin/env python3
"""
科创板50只板块龙头股 — 8策略批量回测分析脚本
特点：
  1. 科创板50只各板块龙头（688开头）
  2. 8个独立策略 + 1个组合策略
  3. 2016-01-01 至最新数据（约10年，科创板2019年7月开板）
  4. baostock 连接复用，数据缓存
  5. 输出 CSV + 综合分析 HTML 报告

用法：
  cd /Users/fengwei/quant-trader
  source venv/bin/activate
  python star_batch_analyze.py
"""
import os
import sys
import io
import time
import warnings
import json
import backtrader as bt
import baostock as bs
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from loguru import logger

# 项目目录加入 sys.path
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)

from config import INITIAL_CASH
from strategies import STRATEGIES
from backtest_engine import QuantAnalyzer

warnings.filterwarnings("ignore")

# ===== 配置 =====
OUTPUT_DIR = os.path.join(PROJECT_DIR, "batch_results")
CSV_FILE = os.path.join(OUTPUT_DIR, "star50_results.csv")
BACKTEST_START = "2016-01-01"
BACKTEST_END = "2026-04-07"

# 科创板50只各板块龙头（按板块分类，无重复）
# 科创板2019年7月22日正式开板，之前无数据
STAR50 = [
    # ===== 半导体/芯片（10只）=====
    ("688981", "中芯国际"),   # 芯片代工龙头
    ("688041", "海光信息"),   # 国产CPU
    ("688012", "中微公司"),   # 刻蚀设备
    ("688396", "华润微"),     # 功率半导体
    ("688126", "沪硅产业"),   # 硅片材料
    ("688256", "寒武纪"),     # AI芯片
    ("688536", "思瑞浦"),     # 模拟芯片
    ("688099", "晶晨股份"),   # 智能音视频芯片
    ("688521", "芯原股份"),   # 芯片IP平台
    ("688690", "纳芯微"),     # 信号链芯片

    # ===== 新能源/电力设备（8只）=====
    ("688599", "天合光能"),   # 光伏组件龙头
    ("688516", "奥特维"),     # 光伏串焊机设备
    ("688303", "大全能源"),   # 硅料龙头
    ("688223", "晶科能源"),   # 光伏组件
    ("688005", "容百科技"),   # 锂电正极材料
    ("688006", "杭可科技"),   # 锂电后段设备
    ("688556", "高测股份"),   # 硅片切割设备
    ("688598", "金博股份"),   # 碳基复合材料

    # ===== 医药生物（7只）=====
    ("688185", "康希诺"),     # 疫苗（新冠疫苗龙头）
    ("688180", "君实生物"),   # 生物创新药
    ("688271", "联影医疗"),   # 医疗影像设备龙头
    ("688298", "东方生物"),   # IVD体外诊断
    ("688202", "美迪西"),     # CRO医药研发
    ("688266", "泽璟制药"),   # 创新药
    ("688065", "凯赛生物"),   # 生物基材料

    # ===== 智能制造/高端装备（8只）=====
    ("688169", "石头科技"),   # 扫地机器人
    ("688696", "极米科技"),   # 投影仪龙头
    ("688015", "交控科技"),   # 轨道交通信号系统
    ("688777", "中控技术"),   # 工业自动化DCS
    ("688025", "杰普特"),     # 激光器
    ("688143", "矩子科技"),   # 机器视觉检测
    ("688002", "睿创微纳"),   # 红外探测器
    ("688122", "西部超导"),   # 超导材料

    # ===== 软件/信息技术（7只）=====
    ("688111", "金山办公"),   # 国产办公软件
    ("688036", "传音控股"),   # 手机（非洲之王）
    ("688188", "柏楚电子"),   # 激光控制系统
    ("688100", "威胜信息"),   # 智能电表物联网
    ("688561", "奇安信"),     # 网络安全
    ("688083", "中望软件"),   # CAD软件
    ("688234", "天德钰"),     # 显示驱动芯片

    # ===== 新材料/化工/其他（10只）=====
    ("688009", "中国通号"),   # 轨道交通控制
    ("688023", "安恒信息"),   # 网络安全
    ("688800", "瑞可达"),     # 新能源连接器
    ("688172", "燕东微"),     # 半导体分立器件
    ("688722", "同益中"),     # 超高分子量聚乙烯纤维
    ("688432", "星环科技"),   # 大数据基础软件
    ("688630", "芯聚科技"),   # IC设计
    ("688063", "澜起科技"),   # 内存接口芯片
    ("688787", "海天瑞声"),   # AI数据服务
    ("688208", "道通科技"),   # 汽车智能诊断
]


# ===== 工具函数 =====

def suppress_stdout():
    old = sys.stdout
    sys.stdout = io.StringIO()
    return old

def restore_stdout(old):
    sys.stdout = old


def fetch_star_data(bs_code, start, end, warmup_days=300):
    """获取科创板股票数据（后复权），带预热期"""
    warmup_start = (pd.Timestamp(start) - timedelta(days=int(warmup_days * 1.5))).strftime("%Y-%m-%d")
    rs = bs.query_history_k_data_plus(
        bs_code,
        "date,open,high,low,close,volume",
        start_date=warmup_start,
        end_date=end,
        frequency="d",
        adjustflag="3",  # 后复权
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
    # 只保留回测区间内的数据（保留预热用于指标计算）
    return df


def run_single_backtest(df, strategy_key, regime_file=None):
    """对单只股票运行单个策略回测"""
    if df.empty or len(df) < 60:
        return None

    strategy_info = STRATEGIES[strategy_key]
    strategy_class = strategy_info["class"]
    strategy_params = {**strategy_info["params"], "printlog": False}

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

    # A股真实费率（同 backtest_engine.py v13）
    class CNStockCommInfo(bt.CommInfoBase):
        params = (
            ("commission", 0.0003),
            ("stamp_tax", 0.001),
            ("transfer_fee", 0.00005),
            ("stocklike", True),
            ("commtype", bt.CommInfoBase.COMM_PERC),
        )
        def _getcommission(self, size, price, pseudoexec):
            comm = abs(size) * price * self.p.commission
            comm += abs(size) * price * self.p.transfer_fee
            return comm
        def getcommissionvalues(self, size, price):
            comm = abs(size) * price * self.p.commission
            comm += abs(size) * price * self.p.transfer_fee
            if size < 0:
                comm += abs(size) * price * self.p.stamp_tax
            return comm, 0.0

    comm_info = CNStockCommInfo()
    cerebro.broker.addcommissioninfo(comm_info)
    cerebro.broker.set_slippage_perc(perc=0.002)

    cerebro.addstrategy(strategy_class, **strategy_params)
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")
    cerebro.addanalyzer(bt.analyzers.Returns, _name="returns")
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="trades")
    cerebro.addanalyzer(bt.analyzers.TimeReturn, _name="timereturn")
    cerebro.addanalyzer(QuantAnalyzer, _name="quant")

    start_value = cerebro.broker.getvalue()
    try:
        results = cerebro.run()
    except Exception as e:
        return None

    strat = results[0]
    end_value = cerebro.broker.getvalue()
    total_return = (end_value - start_value) / start_value * 100

    drawdown = strat.analyzers.drawdown.get_analysis()
    trades = strat.analyzers.trades.get_analysis()
    time_return = strat.analyzers.timereturn.get_analysis()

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

    # 计算盈亏比
    if trade_total > 0:
        avg_win = trades.get("won", {}).get("pnl", {}).get("average", 0) if trades.get("won") else 0
        avg_loss = abs(trades.get("lost", {}).get("pnl", {}).get("average", 0)) if trades.get("lost") else 0
        profit_loss_ratio = round(avg_win / avg_loss, 2) if avg_loss > 0 else 0
    else:
        profit_loss_ratio = 0

    # 最大回撤持续时间
    max_dd = drawdown.get("max", {})
    max_dd_len = max_dd.get("len", 0) if max_dd else 0

    # 年化收益率
    data_len = len(df)
    years = data_len / 252
    annual_return = round(((1 + total_return / 100) ** (1 / years) - 1) * 100, 2) if years > 0 else 0

    # 卡玛比率
    calmar = round(annual_return / max_dd.get("drawdown", 1), 2) if max_dd.get("drawdown", 0) > 0 else 0

    return {
        "symbol": df.attrs.get("symbol", ""),
        "name": df.attrs.get("name", ""),
        "strategy_key": strategy_key,
        "strategy_name": strategy_info["name"],
        "total_return": round(total_return, 2),
        "annual_return": annual_return,
        "sharpe_ratio": round(sharpe, 4),
        "calmar_ratio": calmar,
        "max_drawdown": round(drawdown.get("max", {}).get("drawdown", 0), 2),
        "max_dd_length": max_dd_len,
        "total_trades": trade_total,
        "win_rate": win_rate,
        "profit_loss_ratio": profit_loss_ratio,
        "data_points": len(df),
        "data_start": str(df.index.min().date()) if len(df) > 0 else "",
        "data_end": str(df.index.max().date()) if len(df) > 0 else "",
    }


def load_existing_results():
    if os.path.exists(CSV_FILE):
        df = pd.read_csv(CSV_FILE)
        logger.info(f"加载已有结果：{len(df)} 条记录")
        return df
    return pd.DataFrame()


def is_already_done(existing_df, symbol, strategy_key):
    if existing_df.empty:
        return False
    mask = (existing_df["symbol"] == symbol) & (existing_df["strategy_key"] == strategy_key)
    return mask.any()


def save_results(results_df):
    results_df.to_csv(CSV_FILE, index=False, encoding="utf-8-sig")
    logger.info(f"结果已保存：{CSV_FILE}（{len(results_df)} 条）")


# ===== 主流程 =====

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    regime_file = os.path.join(PROJECT_DIR, "data", "market_regime.csv")
    if os.path.exists(regime_file):
        logger.info(f"市场状态 CSV: {regime_file}")
    else:
        regime_file = None
        logger.warning("未找到市场状态 CSV，组合策略将使用默认权重")

    # 打印科创板龙头股列表
    logger.info(f"科创板龙头股列表：{len(STAR50)} 只")
    for i, (code, name) in enumerate(STAR50):
        logger.info(f"  {i+1:2d}. {code} {name}")

    # 加载已有结果（断点续传）
    results_df = load_existing_results()

    strategy_keys = list(STRATEGIES.keys())
    pending = []
    for code, name in STAR50:
        for sk in strategy_keys:
            if not is_already_done(results_df, code, sk):
                pending.append((code, name, sk))

    total_tasks = len(pending)
    done_count = len(results_df)
    total_count = len(STAR50) * len(strategy_keys)
    logger.info(f"回测区间：{BACKTEST_START} ~ {BACKTEST_END}")
    logger.info(f"总计 {total_count} 个回测任务，已完成 {done_count}，待执行 {total_tasks}")

    if total_tasks == 0:
        logger.info("所有任务已完成，直接生成报告")
    else:
        # baostock 连接复用
        old = suppress_stdout()
        lg = bs.login()
        restore_stdout(old)
        logger.info("baostock 连接已建立")

        start_time = time.time()
        error_count = 0
        batch_size = 10
        data_cache = {}

        for i, (code, name, sk) in enumerate(pending):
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
                if code not in data_cache:
                    bs_code = f"sh.{code}"
                    df = fetch_star_data(bs_code, BACKTEST_START, BACKTEST_END)
                    df.attrs["symbol"] = code
                    df.attrs["name"] = name
                    data_cache[code] = df
                    if len(data_cache) > 50:
                        keys = list(data_cache.keys())
                        for k in keys[:-30]:
                            del data_cache[k]
                else:
                    df = data_cache[code]

                if df.empty or len(df) < 60:
                    # 科创板2019年7月才开板，有些股票上市较晚
                    if sk == strategy_keys[0]:
                        for skip_sk in strategy_keys:
                            if not is_already_done(results_df, code, skip_sk):
                                results_df = pd.concat(
                                    [results_df, pd.DataFrame([{
                                        "symbol": code, "name": name,
                                        "strategy_key": skip_sk,
                                        "strategy_name": STRATEGIES[skip_sk]["name"],
                                        "total_return": 0, "annual_return": 0,
                                        "sharpe_ratio": 0, "calmar_ratio": 0,
                                        "max_drawdown": 0, "max_dd_length": 0,
                                        "total_trades": 0, "win_rate": 0,
                                        "profit_loss_ratio": 0,
                                        "data_points": len(df) if not df.empty else 0,
                                        "data_start": "", "data_end": "",
                                    }])], ignore_index=True
                                )
                    continue

                # 超时保护
                try:
                    import signal
                    class BacktestTimeout(Exception):
                        pass
                    def _timeout_handler(signum, frame):
                        raise BacktestTimeout(f"{code} {sk} 回测超时(60s)")
                    old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
                    signal.alarm(60)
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
                    if len(results_df) % 10 == 0:
                        save_results(results_df)
            except Exception as e:
                error_count += 1
                if error_count <= 10:
                    logger.warning(f"{code} {sk} 出错: {e}")

        old = suppress_stdout()
        bs.logout()
        restore_stdout(old)

        save_results(results_df)

        elapsed = time.time() - start_time
        logger.info(
            f"回测完成！总计 {done_count + total_tasks} 个任务，"
            f"耗时 {elapsed / 60:.1f} 分钟，错误 {error_count} 个"
        )

    # 生成分析报告
    generate_report(results_df)


def generate_report(df):
    """生成科创板批量回测综合分析报告"""
    if df.empty:
        logger.warning("无回测结果可分析")
        return

    # 过滤掉无数据的记录（data_points < 60）
    valid_df = df[df["data_points"] >= 60].copy()

    lines = []
    lines.append("=" * 90)
    lines.append("科创板50只板块龙头 — 8策略批量回测分析报告")
    lines.append(f"回测区间：{BACKTEST_START} ~ {BACKTEST_END}")
    lines.append(f"初始资金：{INITIAL_CASH:,.0f} 元  |  费率：佣金万三+印花税千一+过户费万0.5+滑点0.2%")
    lines.append(f"数据复权：后复权（回测价格=实际价格）")
    lines.append(f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"有效样本：{len(valid_df)} 条（共 {df['symbol'].nunique()} 只股票）")
    lines.append("=" * 90)

    # ===== 按策略分组统计 =====
    lines.append("\n" + "=" * 90)
    lines.append("一、各策略全局统计")
    lines.append("=" * 90)

    strategy_stats = {}
    for sk in STRATEGIES.keys():
        sdf = valid_df[valid_df["strategy_key"] == sk]
        if sdf.empty:
            continue
        stats = {
            "name": STRATEGIES[sk]["name"],
            "total": len(sdf),
            "zero_trade": int((sdf["total_trades"] == 0).sum()),
            "zero_trade_pct": round((sdf["total_trades"] == 0).mean() * 100, 1),
            "avg_return": round(sdf["total_return"].mean(), 2),
            "median_return": round(sdf["total_return"].median(), 2),
            "avg_annual": round(sdf["annual_return"].mean(), 2),
            "pos_return_pct": round((sdf["total_return"] > 0).mean() * 100, 1),
            "avg_sharpe": round(sdf["sharpe_ratio"].mean(), 4),
            "avg_calmar": round(sdf["calmar_ratio"].mean(), 2),
            "avg_drawdown": round(sdf["max_drawdown"].mean(), 2),
            "avg_win_rate": round(sdf["win_rate"].mean(), 2),
            "avg_pl_ratio": round(sdf["profit_loss_ratio"].mean(), 2),
            "avg_trades": round(sdf["total_trades"].mean(), 1),
            "max_return": sdf["total_return"].max(),
            "min_return": sdf["total_return"].min(),
            "max_return_name": sdf.loc[sdf["total_return"].idxmax(), "name"] if len(sdf) > 0 else "",
            "min_return_name": sdf.loc[sdf["total_return"].idxmin(), "name"] if len(sdf) > 0 else "",
        }

        strategy_stats[sk] = stats

        lines.append(f"\n{'─' * 70}")
        lines.append(f"  策略：{stats['name']} ({sk})")
        lines.append(f"{'─' * 70}")
        lines.append(f"  有效股票数：    {stats['total']} 只")
        lines.append(f"  零交易股票数：  {stats['zero_trade']} 只 ({stats['zero_trade_pct']}%)")
        lines.append(f"  平均总收益：    {stats['avg_return']}%")
        lines.append(f"  中位总收益：    {stats['median_return']}%")
        lines.append(f"  平均年化收益：  {stats['avg_annual']}%")
        lines.append(f"  正收益占比：    {stats['pos_return_pct']}%")
        lines.append(f"  平均夏普比率：  {stats['avg_sharpe']}")
        lines.append(f"  平均卡玛比率：  {stats['avg_calmar']}")
        lines.append(f"  平均最大回撤：  {stats['avg_drawdown']}%")
        lines.append(f"  平均胜率：      {stats['avg_win_rate']}%")
        lines.append(f"  平均盈亏比：    {stats['avg_pl_ratio']}")
        lines.append(f"  平均交易次数：  {stats['avg_trades']}")
        lines.append(f"  最佳股票：      {stats['max_return_name']} ({stats['max_return']}%)")
        lines.append(f"  最差股票：      {stats['min_return_name']} ({stats['min_return']}%)")

    # ===== 汇总对比表 =====
    lines.append("\n" + "=" * 90)
    lines.append("二、策略横向对比")
    lines.append("=" * 90)
    header = f"{'策略':<16} {'总收益':>8} {'年化':>8} {'中位':>8} {'正收%':>7} {'夏普':>7} {'卡玛':>7} {'回撤':>7} {'胜率':>6} {'盈亏比':>6} {'零交易%':>8}"
    lines.append(header)
    lines.append("─" * len(header))
    for sk, s in strategy_stats.items():
        line = (
            f"{s['name']:<14} "
            f"{s['avg_return']:>7.2f}% "
            f"{s['avg_annual']:>7.2f}% "
            f"{s['median_return']:>7.2f}% "
            f"{s['pos_return_pct']:>6.1f}% "
            f"{s['avg_sharpe']:>7.3f} "
            f"{s['avg_calmar']:>7.2f} "
            f"{s['avg_drawdown']:>6.2f}% "
            f"{s['avg_win_rate']:>5.1f}% "
            f"{s['avg_pl_ratio']:>5.2f} "
            f"{s['zero_trade_pct']:>7.1f}%"
        )
        lines.append(line)

    # ===== 按股票维度统计 =====
    lines.append("\n" + "=" * 90)
    lines.append("三、各股票8策略综合表现排名")
    lines.append("=" * 90)

    # 每只股票所有策略的平均收益
    stock_stats = valid_df.groupby(["symbol", "name"]).agg(
        avg_return=("total_return", "mean"),
        median_return=("total_return", "median"),
        pos_count=("total_return", lambda x: (x > 0).sum()),
        total_strategies=("total_return", "count"),
        avg_sharpe=("sharpe_ratio", "mean"),
        avg_drawdown=("max_drawdown", "mean"),
        avg_win_rate=("win_rate", "mean"),
        avg_trades=("total_trades", "mean"),
    ).reset_index()
    stock_stats["pos_pct"] = round(stock_stats["pos_count"] / stock_stats["total_strategies"] * 100, 1)
    stock_stats = stock_stats.sort_values("avg_return", ascending=False)

    lines.append(f"\n{'排名':>4} {'代码':>8} {'名称':<10} {'8策略均值':>10} {'中位':>8} {'正收%':>6} {'夏普':>7} {'回撤':>7} {'胜率':>6} {'交易':>5}")
    lines.append("─" * 85)
    for rank, (_, row) in enumerate(stock_stats.iterrows(), 1):
        lines.append(
            f"{rank:>4} {row['symbol']:>8} {row['name']:<10} "
            f"{row['avg_return']:>9.2f}% "
            f"{row['median_return']:>7.2f}% "
            f"{row['pos_pct']:>5.1f}% "
            f"{row['avg_sharpe']:>7.3f} "
            f"{row['avg_drawdown']:>6.2f}% "
            f"{row['avg_win_rate']:>5.1f}% "
            f"{row['avg_trades']:>5.1f}"
        )

    # ===== 各策略 Top/Bottom 排名 =====
    lines.append("\n" + "=" * 90)
    lines.append("四、各策略 Top 5 / Bottom 5")
    lines.append("=" * 90)

    for sk, s in strategy_stats.items():
        sdf = valid_df[valid_df["strategy_key"] == sk].copy()
        lines.append(f"\n--- {s['name']} ({sk}) ---")

        top5 = sdf.nlargest(5, "total_return")
        lines.append(f"  Top 5：")
        for _, row in top5.iterrows():
            lines.append(
                f"    {row['symbol']} {row['name']:<10} "
                f"收益:{row['total_return']:>8.2f}% "
                f"夏普:{row['sharpe_ratio']:>7.3f} "
                f"胜率:{row['win_rate']:>5.1f}% "
                f"交易:{row['total_trades']:>3}次"
            )

        bot5 = sdf.nsmallest(5, "total_return")
        lines.append(f"  Bottom 5：")
        for _, row in bot5.iterrows():
            lines.append(
                f"    {row['symbol']} {row['name']:<10} "
                f"收益:{row['total_return']:>8.2f}% "
                f"夏普:{row['sharpe_ratio']:>7.3f} "
                f"胜率:{row['win_rate']:>5.1f}% "
                f"交易:{row['total_trades']:>3}次"
            )

    # ===== 策略诊断与改进建议 =====
    lines.append("\n" + "=" * 90)
    lines.append("五、策略诊断与科创板适配优化建议")
    lines.append("=" * 90)

    for sk, s in strategy_stats.items():
        lines.append(f"\n{'─' * 70}")
        lines.append(f"  【{s['name']}】科创板诊断")

        issues = []
        suggestions = []

        if s["zero_trade_pct"] > 50:
            issues.append(f"零交易率极高 ({s['zero_trade_pct']}%)，科创板高波动环境下信号被过滤")
            suggestions.append("→ 科创板波动率远高于主板，ADX/ATR阈值应针对科创板单独调整")
        elif s["zero_trade_pct"] > 30:
            issues.append(f"零交易率偏高 ({s['zero_trade_pct']}%)")
            suggestions.append("→ 可考虑科创板专属参数组，放宽入场过滤条件")

        if s["avg_return"] < 0:
            issues.append(f"平均收益为负 ({s['avg_return']}%)，策略在科创板失效")
            if s["avg_drawdown"] > 25:
                suggestions.append(f"→ 科创板平均回撤 {s['avg_drawdown']}%，止损可能过松或趋势追踪在高波动下频繁被触发")
            if s["avg_win_rate"] < 40:
                suggestions.append(f"→ 胜率仅 {s['avg_win_rate']}%，科创板噪声大，入场信号质量需提升")
            suggestions.append("→ 科创板T+1规则下，反转策略需要更严格的入场确认（避免追涨被套）")
        elif s["avg_return"] < 10:
            issues.append(f"平均收益偏低 ({s['avg_return']}%)，未能充分利用科创板弹性")
            suggestions.append("→ 科创板涨跌幅20%，趋势策略应加宽追踪止损范围")

        if s["pos_return_pct"] < 40:
            issues.append(f"仅 {s['pos_return_pct']}% 的股票获得正收益")
            suggestions.append("→ 策略可能不适合科创板高波动特征，需加入波动率自适应参数")

        if s["avg_drawdown"] > 30:
            issues.append(f"平均最大回撤 {s['avg_drawdown']}%，科创板风控不足")
            suggestions.append("→ 建议：科创板ATR止损倍数从默认值缩小（如2.0x→1.5x）")

        if s["avg_trades"] < 2:
            issues.append(f"平均交易仅 {s['avg_trades']} 次，信号过少")
            suggestions.append("→ 可缩短均线周期或降低阈值，适配科创板短周期特征")

        # 科创板特有问题
        if s["avg_win_rate"] > 55 and s["avg_return"] < 0:
            issues.append(f"胜率不低({s['avg_win_rate']}%)但亏损，说明止损过宽或盈亏比差")
            suggestions.append("→ 科创板波动大，需收紧止损并放宽止盈（让利润奔跑）")

        if not issues:
            issues.append("未发现严重问题")

        for iss in issues:
            lines.append(f"  [!] {iss}")
        for sug in suggestions:
            lines.append(f"  >> {sug}")

    # ===== 科创板专属优化方向 =====
    lines.append("\n" + "=" * 90)
    lines.append("六、科创板专属优化方向（综合建议）")
    lines.append("=" * 90)

    # 计算全局统计
    all_avg = valid_df["total_return"].mean()
    all_pos = (valid_df["total_return"] > 0).mean() * 100
    all_sharpe = valid_df["sharpe_ratio"].mean()

    lines.append(f"\n  科创板全策略平均收益率：{all_avg:.2f}%")
    lines.append(f"  科创板全策略正收益占比：{all_pos:.1f}%")
    lines.append(f"  科创板全策略平均夏普：{all_sharpe:.4f}")

    lines.append("\n  科创板市场特征分析：")
    lines.append("  1. 科创板涨跌幅限制20%（主板10%），波动率约为主板2-3倍")
    lines.append("  2. 科创板以科技股为主，受政策/产业周期影响大，趋势性强")
    lines.append("  3. 科创板2019年7月开板，多数股票数据不足7年，回测样本有限")
    lines.append("  4. 科创板退市制度更严格，部分股票可能退市或长期阴跌")
    lines.append("  5. 科创板个人投资者门槛50万+2年经验，流动性相对较低")

    lines.append("\n  核心优化方向：")

    lines.append("\n  [P0] 波动率自适应参数")
    lines.append("  → 科创板ATR约为主板2-3倍，需动态调整：")
    lines.append("    - ATR止损倍数：主板2.0x → 科创板1.2-1.5x")
    lines.append("    - ADX阈值：主板20 → 科创板25-30（过滤高波动噪声）")
    lines.append("    - 布林带宽度：科创板需更宽的带（2.5σ代替2σ）")

    lines.append("\n  [P0] 涨跌停20%适配")
    lines.append("  → 科创板涨跌幅20%，现有涨停过滤需调整：")
    lines.append("    - 涨停判断阈值从10%改为20%")
    lines.append("    - 隔夜跳空阈值从3%改为5%")
    lines.append("    - 追高风险更大，反转策略需更严格的RSI确认")

    lines.append("\n  [P1] 科创板趋势策略强化")
    lines.append("  → 科创板趋势性更强，趋势策略应加宽止损让利润充分奔跑：")
    lines.append("    - 双均线/ATR海龟策略追踪止损从8%加宽到12-15%")
    lines.append("    - 动量策略最小持仓期缩短（科创板趋势持续期更短）")
    lines.append("    - 回调策略适配：科创板回调幅度更大，入场回调比例从EMA20改为EMA60")

    lines.append("\n  [P1] 反转策略科创板参数")
    lines.append("  → 科创板波动大，反转策略容易假反转：")
    lines.append("    - RSI超卖阈值从35降到30（科创板才到真正超卖）")
    lines.append("    - 布林带下轨入场增加成交量确认（放量反弹更可靠）")
    lines.append("    - 反转策略持仓期缩短，快速止盈")

    lines.append("\n  [P2] 科创板板块轮动")
    lines.append("  → 科创板不同板块波动差异极大：")
    lines.append("    - 半导体/新能源：高波动高弹性，适合趋势策略")
    lines.append("    - 医药生物：政策敏感，适合反转策略+基本面过滤")
    lines.append("    - 软件/信息技术：波动中等，组合策略效果可能最好")

    lines.append("\n  [P2] 流动性过滤")
    lines.append("  → 科创板部分股票日均成交额不足：")
    lines.append("    - 过滤日均成交额<5000万的股票")
    lines.append("    - 大仓位交易需考虑冲击成本")

    # ===== 输出报告 =====
    report = "\n".join(lines)
    print(report)
    report_file = os.path.join(OUTPUT_DIR, "star50_analysis_report.txt")
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(report)
    logger.info(f"文本报告已生成：{report_file}")

    # 同时保存统计 CSV
    stats_csv = os.path.join(OUTPUT_DIR, "star50_strategy_stats.csv")
    stats_rows = []
    for sk, s in strategy_stats.items():
        stats_rows.append({
            "strategy_key": sk,
            "strategy_name": s["name"],
            "total_stocks": s["total"],
            "zero_trade_pct": s["zero_trade_pct"],
            "avg_return": s["avg_return"],
            "median_return": s["median_return"],
            "avg_annual": s["avg_annual"],
            "pos_return_pct": s["pos_return_pct"],
            "avg_sharpe": s["avg_sharpe"],
            "avg_calmar": s["avg_calmar"],
            "avg_drawdown": s["avg_drawdown"],
            "avg_win_rate": s["avg_win_rate"],
            "avg_pl_ratio": s["avg_pl_ratio"],
            "avg_trades": s["avg_trades"],
            "max_return": s["max_return"],
            "min_return": s["min_return"],
        })
    stats_df = pd.DataFrame(stats_rows)
    stats_df.to_csv(stats_csv, index=False, encoding="utf-8-sig")
    logger.info(f"策略统计已保存：{stats_csv}")

    # 股票维度统计 CSV
    stock_csv = os.path.join(OUTPUT_DIR, "star50_stock_stats.csv")
    stock_stats.to_csv(stock_csv, index=False, encoding="utf-8-sig")
    logger.info(f"股票统计已保存：{stock_csv}")

    # 保存 JSON 格式供后续可视化使用
    json_file = os.path.join(OUTPUT_DIR, "star50_results.json")
    # 转换 numpy 类型
    valid_df_out = valid_df.copy()
    valid_df_out = valid_df_out.where(pd.notnull(valid_df_out), None)
    results_json = valid_df_out.to_dict(orient="records")
    # 手动转换 numpy 类型
    for r in results_json:
        for k, v in r.items():
            if hasattr(v, 'item'):
                r[k] = v.item()
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(results_json, f, ensure_ascii=False, indent=2)
    logger.info(f"JSON结果已保存：{json_file}")

    return report


if __name__ == "__main__":
    main()
