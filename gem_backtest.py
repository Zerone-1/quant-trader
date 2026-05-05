#!/usr/bin/env python3
"""
创业板(ChiNext) 策略回测分析脚本
对10只代表性创业板股票运行8个独立策略，过去10年回测
生成综合分析报告用于策略改进

用法:
  cd /Users/fengwei/quant-trader
  source venv/bin/activate
  python gem_backtest.py
"""
import os, sys, json, time
import numpy as np
import pandas as pd
from datetime import datetime
from loguru import logger

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)

from backtest_engine import run_backtest

# ===== 配置 =====
START_DATE = "2016-01-01"
END_DATE = "2026-04-06"
INITIAL_CASH = 1_000_000
OUTPUT_DIR = os.path.join(PROJECT_DIR, "batch_results")
OUTPUT_HTML = os.path.join(OUTPUT_DIR, "gem_analysis_report.html")

# 10只代表性创业板股票（覆盖多行业，上市>8年）
STOCKS = [
    ("300059", "东方财富", "券商+互联网"),
    ("300015", "爱尔眼科", "医疗服务"),
    ("300033", "同花顺",  "金融科技"),
    ("300014", "亿纬锂能", "锂电池"),
    ("300003", "乐普医疗", "医疗器械"),
    ("300124", "汇川技术", "工控自动化"),
    ("300274", "阳光电源", "光伏逆变器"),
    ("300750", "宁德时代", "新能源电池"),
    ("300142", "沃森生物", "生物医药"),
    ("300039", "泰格医药", "CRO医药研发"),
]

# 8个独立策略
STRATEGY_KEYS = [
    "dual_ma", "rsi", "macd", "bollinger",
    "momentum", "boll_rsi", "atr_turtle", "pullback",
]


def run_all_backtests():
    """执行所有回测，返回结果列表"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    results = []
    total = len(STOCKS) * len(STRATEGY_KEYS)
    done = 0
    errors = []

    logger.info(f"开始创业板批量回测: {len(STOCKS)}只股票 × {len(STRATEGY_KEYS)}个策略 = {total}个任务")
    logger.info(f"回测区间: {START_DATE} ~ {END_DATE}")

    # 检查是否有缓存
    cache_file = os.path.join(OUTPUT_DIR, "gem_cache.json")
    if os.path.exists(cache_file):
        with open(cache_file, "r") as f:
            cached = json.load(f)
        logger.info(f"加载缓存: {len(cached)} 条记录")
    else:
        cached = {}

    start_time = time.time()

    for code, name, sector in STOCKS:
        for sk in STRATEGY_KEYS:
            done += 1
            cache_key = f"{code}_{sk}"

            # 断点续传
            if cache_key in cached:
                r = cached[cache_key]
                # 检查是否有效
                if "error" not in r and r.get("total_trades", 0) >= 0:
                    results.append(r)
                    if done % 10 == 0:
                        elapsed = time.time() - start_time
                        speed = done / elapsed if elapsed > 0 else 0
                        logger.info(f"进度: {done}/{total} ({done/total*100:.0f}%) | {speed:.1f}个/s")
                    continue

            # 执行回测
            try:
                logger.info(f"[{done}/{total}] {code} {name} - {sk}")
                r = run_backtest(
                    symbol=code,
                    market="cn",
                    strategy_key=sk,
                    start=START_DATE,
                    end=END_DATE,
                    cash=INITIAL_CASH,
                )
                r["stock_code"] = code
                r["stock_name"] = name
                r["stock_sector"] = sector
                r["strategy_key"] = sk
                results.append(r)
                cached[cache_key] = r

                # 定期保存缓存
                if done % 5 == 0:
                    with open(cache_file, "w") as f:
                        json.dump(cached, f, ensure_ascii=False)

            except Exception as e:
                errors.append(f"{code} {name} {sk}: {str(e)}")
                logger.error(f"回测失败: {code} {name} {sk} - {e}")

            # 进度报告
            if done % 10 == 0:
                elapsed = time.time() - start_time
                speed = done / elapsed if elapsed > 0 else 0
                logger.info(f"进度: {done}/{total} ({done/total*100:.0f}%) | {speed:.1f}个/s")

    # 保存最终缓存
    with open(cache_file, "w") as f:
        json.dump(cached, f, ensure_ascii=False)

    elapsed = time.time() - start_time
    logger.info(f"回测完成! 耗时 {elapsed:.0f}秒, 错误 {len(errors)} 个")
    for err in errors:
        logger.warning(f"  错误: {err}")

    return results


def analyze_results(results):
    """分析回测结果，生成统计报告"""
    if not results:
        return None

    # 过滤有效结果
    valid = [r for r in results if "error" not in r]
    failed = [r for r in results if "error" in r]

    if not valid:
        return None

    # 构建DataFrame
    rows = []
    for r in valid:
        rows.append({
            "stock_code": r["stock_code"],
            "stock_name": r["stock_name"],
            "stock_sector": r["stock_sector"],
            "strategy_key": r["strategy_key"],
            "strategy_name": r["strategy"],
            "total_return": r.get("total_return", 0),
            "sharpe_ratio": r.get("sharpe_ratio", 0),
            "max_drawdown": r.get("max_drawdown", 0),
            "total_trades": r.get("total_trades", 0),
            "win_rate": r.get("win_rate", 0),
            "final_value": r.get("final_value", INITIAL_CASH),
            "trade_list": r.get("trade_list", []),
        })

    df = pd.DataFrame(rows)

    # ===== 按策略统计 =====
    strategy_stats = {}
    for sk in STRATEGY_KEYS:
        sdf = df[df["strategy_key"] == sk]
        if sdf.empty:
            continue
        s = {
            "key": sk,
            "name": sdf["strategy_name"].iloc[0],
            "count": len(sdf),
            "avg_return": round(sdf["total_return"].mean(), 2),
            "median_return": round(sdf["total_return"].median(), 2),
            "std_return": round(sdf["total_return"].std(), 2),
            "pos_pct": round((sdf["total_return"] > 0).mean() * 100, 1),
            "avg_sharpe": round(sdf["sharpe_ratio"].mean(), 4),
            "avg_drawdown": round(sdf["max_drawdown"].mean(), 2),
            "avg_win_rate": round(sdf["win_rate"].mean(), 2),
            "avg_trades": round(sdf["total_trades"].mean(), 1),
            "max_return": sdf["total_return"].max(),
            "min_return": sdf["total_return"].min(),
            "zero_trade_pct": round((sdf["total_trades"] == 0).mean() * 100, 1),
        }
        strategy_stats[sk] = s

    # ===== 按股票统计 =====
    stock_stats = {}
    for _, row in df.groupby(["stock_code", "stock_name", "stock_sector"]):
        code = row["stock_code"].iloc[0]
        name = row["stock_name"].iloc[0]
        sector = row["stock_sector"].iloc[0]
        stock_stats[code] = {
            "code": code, "name": name, "sector": sector,
            "avg_return": round(row["total_return"].mean(), 2),
            "best_strategy": row.loc[row["total_return"].idxmax(), "strategy_name"],
            "best_return": row["total_return"].max(),
            "worst_strategy": row.loc[row["total_return"].idxmin(), "strategy_name"],
            "worst_return": row["total_return"].min(),
            "pos_pct": round((row["total_return"] > 0).mean() * 100, 1),
        }

    # ===== 每只股票每个策略详细 =====
    detail = []
    for _, row in df.iterrows():
        detail.append(row.to_dict())

    return {
        "strategy_stats": strategy_stats,
        "stock_stats": stock_stats,
        "detail": detail,
        "total_tests": len(results),
        "valid_tests": len(valid),
        "failed_tests": len(failed),
        "failed_list": [{"code": r["stock_code"], "name": r["stock_name"],
                         "strategy": r["strategy_key"], "error": r["error"]} for r in failed],
        "start_date": START_DATE,
        "end_date": END_DATE,
        "initial_cash": INITIAL_CASH,
    }


def generate_html_report(analysis):
    """生成HTML分析报告"""
    if not analysis:
        return None

    ss = analysis["strategy_stats"]
    stocks = analysis["stock_stats"]
    detail = analysis["detail"]

    # 策略类型映射
    type_map = {
        "dual_ma": "趋势", "rsi": "反转", "macd": "趋势",
        "bollinger": "反转", "momentum": "趋势", "boll_rsi": "反转",
        "atr_turtle": "趋势", "pullback": "趋势",
    }

    # 策略排名
    ranked = sorted(ss.values(), key=lambda x: x["avg_return"], reverse=True)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>创业板策略回测分析报告 v13</title>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
         background: #0f172a; color: #e2e8f0; line-height: 1.6; }}
  .container {{ max-width: 1400px; margin: 0 auto; padding: 20px; }}
  h1 {{ color: #f8fafc; font-size: 24px; margin-bottom: 8px; }}
  h2 {{ color: #94a3b8; font-size: 18px; margin: 24px 0 12px; border-bottom: 1px solid #334155;
       padding-bottom: 8px; }}
  h3 {{ color: #cbd5e1; font-size: 16px; margin: 16px 0 8px; }}
  .meta {{ color: #64748b; font-size: 13px; margin-bottom: 20px; }}
  .summary-cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                   gap: 12px; margin: 16px 0; }}
  .card {{ background: #1e293b; border-radius: 8px; padding: 16px; text-align: center; }}
  .card .label {{ font-size: 12px; color: #64748b; }}
  .card .value {{ font-size: 28px; font-weight: 700; margin-top: 4px; }}
  .card .value.red {{ color: #ef4444; }}
  .card .value.green {{ color: #22c55e; }}
  .card .value.yellow {{ color: #eab308; }}
  .card .value.blue {{ color: #3b82f6; }}

  table {{ width: 100%; border-collapse: collapse; margin: 12px 0; font-size: 13px; }}
  th {{ background: #1e293b; color: #94a3b8; padding: 10px 8px; text-align: center;
       position: sticky; top: 0; font-weight: 600; }}
  td {{ padding: 8px; text-align: center; border-bottom: 1px solid #1e293b; }}
  tr:hover {{ background: #1e293b40; }}
  .red {{ color: #ef4444; }}
  .green {{ color: #22c55e; }}
  .yellow {{ color: #eab308; }}
  .bold {{ font-weight: 700; }}

  .rank-1 {{ background: #22c55e20; }}
  .rank-2 {{ background: #3b82f620; }}
  .rank-3 {{ background: #8b5cf620; }}
  .rank-worst {{ background: #ef444420; }}

  .diag-box {{ background: #1e293b; border-radius: 8px; padding: 16px; margin: 12px 0;
               border-left: 4px solid #3b82f6; }}
  .diag-box.warn {{ border-left-color: #eab308; }}
  .diag-box.danger {{ border-left-color: #ef4444; }}
  .diag-box.good {{ border-left-color: #22c55e; }}

  .tag {{ display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 11px;
         font-weight: 600; }}
  .tag-trend {{ background: #3b82f630; color: #60a5fa; }}
  .tag-reversal {{ background: #a855f730; color: #c084fc; }}

  .improve-list {{ list-style: none; padding: 0; }}
  .improve-list li {{ padding: 10px 16px; margin: 6px 0; background: #1e293b;
                     border-radius: 6px; border-left: 3px solid #eab308; }}
  .improve-list li strong {{ color: #eab308; }}

  .footer {{ color: #475569; font-size: 12px; margin-top: 40px; text-align: center;
             padding-top: 20px; border-top: 1px solid #1e293b; }}
</style>
</head>
<body>
<div class="container">

<h1>创业板(ChiNext) 策略回测分析报告</h1>
<p class="meta">
  回测版本: v13 (后复权 + 真实A股费率) | 回测区间: {analysis['start_date']} ~ {analysis['end_date']}<br>
  样本: 10只创业板股票 × 8个独立策略 = {analysis['total_tests']}个回测 | 有效: {analysis['valid_tests']} | 失败: {analysis['failed_tests']}<br>
  生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
</p>

<!-- 概览卡片 -->
<div class="summary-cards">
"""

    # 概览数据
    all_returns = [d["total_return"] for d in detail]
    avg_all = round(np.mean(all_returns), 2)
    pos_all = round(sum(1 for r in all_returns if r > 0) / len(all_returns) * 100, 1)
    avg_dd = round(np.mean([d["max_drawdown"] for d in detail]), 2)
    avg_sharpe = round(np.mean([d["sharpe_ratio"] for d in detail]), 4)
    zero_trade = round(sum(1 for d in detail if d["total_trades"] == 0) / len(detail) * 100, 1)

    ret_color = "green" if avg_all > 0 else "red"
    html += f"""
  <div class="card">
    <div class="label">平均收益率</div>
    <div class="value {ret_color}">{'+' if avg_all > 0 else ''}{avg_all}%</div>
  </div>
  <div class="card">
    <div class="label">正收益占比</div>
    <div class="value {'green' if pos_all > 50 else 'yellow'}">{pos_all}%</div>
  </div>
  <div class="card">
    <div class="label">平均最大回撤</div>
    <div class="value red">{avg_dd}%</div>
  </div>
  <div class="card">
    <div class="label">平均夏普比率</div>
    <div class="value {'green' if avg_sharpe > 0 else 'red'}">{avg_sharpe}</div>
  </div>
  <div class="card">
    <div class="label">零交易占比</div>
    <div class="value {'red' if zero_trade > 30 else 'yellow'}">{zero_trade}%</div>
  </div>
  <div class="card">
    <div class="label">最佳策略(平均)</div>
    <div class="value green">{ranked[0]['name']}</div>
  </div>
</div>
"""

    # ===== 一、策略综合排名 =====
    html += """
<h2>一、策略综合排名（按平均收益率）</h2>
<table>
<tr>
  <th>排名</th><th>策略</th><th>类型</th>
  <th>平均收益</th><th>中位收益</th><th>正收益%</th>
  <th>夏普</th><th>平均回撤</th><th>胜率</th>
  <th>平均交易</th><th>零交易%</th>
</tr>
"""
    for i, s in enumerate(ranked):
        rank_class = "rank-1" if i == 0 else ("rank-worst" if i == len(ranked)-1 and s["avg_return"] < -5 else "")
        stype = type_map.get(s["key"], "")
        tag_class = "tag-trend" if stype == "趋势" else "tag-reversal"
        ret_c = "green" if s["avg_return"] > 0 else "red"
        html += f"""<tr class="{rank_class}">
  <td class="bold">{i+1}</td>
  <td>{s['name']}</td>
  <td><span class="tag {tag_class}">{stype}</span></td>
  <td class="bold {ret_c}">{'+' if s['avg_return']>0 else ''}{s['avg_return']}%</td>
  <td>{s['median_return']}%</td>
  <td>{s['pos_pct']}%</td>
  <td>{s['avg_sharpe']}</td>
  <td>{s['avg_drawdown']}%</td>
  <td>{s['avg_win_rate']}%</td>
  <td>{s['avg_trades']}</td>
  <td class="{'red' if s['zero_trade_pct']>30 else ''}">{s['zero_trade_pct']}%</td>
</tr>"""

    html += "</table>"

    # ===== 二、各策略×各股票详细收益矩阵 =====
    html += """
<h2>二、策略 × 股票 收益矩阵（%）</h2>
<table>
<tr><th>策略 \\ 股票</th>"""

    # 表头：股票名
    for code in STOCKS:
        _, name, _ = code
        html += f"<th>{name}<br><small>{code[0]}</small></th>"
    html += "<th>平均</th><th>中位</th></tr>"

    # 每个策略一行
    for sk in STRATEGY_KEYS:
        if sk not in ss:
            continue
        sname = ss[sk]["name"]
        html += f"<tr><td class='bold'>{sname}</td>"
        returns_for_sk = []
        for code, name, sector in STOCKS:
            found = [d for d in detail if d["stock_code"] == code and d["strategy_key"] == sk]
            if found:
                val = found[0]["total_return"]
                returns_for_sk.append(val)
                c = "green" if val > 0 else "red"
                html += f"<td class='{c}'>{'+' if val > 0 else ''}{val}%</td>"
            else:
                html += "<td>-</td>"
        avg_r = round(np.mean(returns_for_sk), 2) if returns_for_sk else 0
        med_r = round(np.median(returns_for_sk), 2) if returns_for_sk else 0
        c_avg = "green" if avg_r > 0 else "red"
        html += f"<td class='bold {c_avg}'>{'+' if avg_r>0 else ''}{avg_r}%</td>"
        html += f"<td>{med_r}%</td></tr>"

    # 最后一行：股票平均
    html += "<tr class='bold'><td>股票平均</td>"
    all_stock_avg = []
    for code, name, sector in STOCKS:
        stock_data = [d for d in detail if d["stock_code"] == code]
        if stock_data:
            avg = round(np.mean([d["total_return"] for d in stock_data]), 2)
            all_stock_avg.append(avg)
            c = "green" if avg > 0 else "red"
            html += f"<td class='{c}'>{'+' if avg>0 else ''}{avg}%</td>"
        else:
            html += "<td>-</td>"
    total_avg = round(np.mean(all_stock_avg), 2) if all_stock_avg else 0
    total_med = round(np.median(all_stock_avg), 2) if all_stock_avg else 0
    c = "green" if total_avg > 0 else "red"
    html += f"<td class='{c}'>{'+' if total_avg>0 else ''}{total_avg}%</td>"
    html += f"<td>{total_med}%</td></tr>"
    html += "</table>"

    # ===== 三、各股票最佳/最差策略 =====
    html += """
<h2>三、各股票最佳/最差策略</h2>
<table>
<tr><th>股票</th><th>行业</th><th>8策略平均</th><th>最佳策略</th><th>最佳收益</th><th>最差策略</th><th>最差收益</th><th>正收益策略数</th></tr>"""
    for code, name, sector in STOCKS:
        if code in stocks:
            s = stocks[code]
            avg_c = "green" if s["avg_return"] > 0 else "red"
            pos_count = sum(1 for d in detail if d["stock_code"] == code and d["total_return"] > 0)
            html += f"""<tr>
  <td class="bold">{s['name']}</td>
  <td>{s['sector']}</td>
  <td class="bold {avg_c}">{'+' if s['avg_return']>0 else ''}{s['avg_return']}%</td>
  <td>{s['best_strategy']}</td>
  <td class="green">{'+' if s['best_return']>0 else ''}{s['best_return']}%</td>
  <td>{s['worst_strategy']}</td>
  <td class="red">{'+' if s['worst_return']>0 else ''}{s['worst_return']}%</td>
  <td>{pos_count}/8</td>
</tr>"""
    html += "</table>"

    # ===== 四、策略诊断 =====
    html += """
<h2>四、各策略诊断与问题分析</h2>"""

    for sk in STRATEGY_KEYS:
        if sk not in ss:
            continue
        s = ss[sk]
        stype = type_map.get(sk, "")

        issues = []
        suggestions = []

        # 零交易率
        if s["zero_trade_pct"] > 50:
            issues.append(("danger", f"零交易率极高({s['zero_trade_pct']}%)，超过一半股票未产生任何交易"))
            suggestions.append("入场过滤条件过严，建议大幅放宽（降低ADX阈值、减少确认条件）")
        elif s["zero_trade_pct"] > 20:
            issues.append(("warn", f"零交易率偏高({s['zero_trade_pct']}%)"))
            suggestions.append("可考虑适度放宽过滤条件或增加市场环境分支")

        # 收益率
        if s["avg_return"] < -5:
            issues.append(("danger", f"平均收益{s['avg_return']}%，策略整体严重亏损"))
            suggestions.append("策略逻辑可能在创业板不适用，需要重新审视参数或逻辑")
        elif s["avg_return"] < 0:
            issues.append(("warn", f"平均收益{s['avg_return']}%，策略整体亏损"))

        # 回撤
        if s["avg_drawdown"] > 30:
            issues.append(("danger", f"平均最大回撤{s['avg_drawdown']}%，风险极高"))
            suggestions.append("建议收紧止损或增加趋势反转保护")
        elif s["avg_drawdown"] > 20:
            issues.append(("warn", f"平均最大回撤{s['avg_drawdown']}%"))

        # 胜率
        if s["avg_win_rate"] < 30:
            issues.append(("warn", f"平均胜率{s['avg_win_rate']}%，交易质量差"))
            suggestions.append("入场信号噪音过多，需优化确认条件")

        # 交易次数
        if s["avg_trades"] < 2:
            issues.append(("warn", f"平均交易{s['avg_trades']}次，样本不足"))
            suggestions.append("策略过于保守")

        # 收益标准差（稳定性）
        if s["std_return"] > 30:
            issues.append(("warn", f"收益波动极大(标准差{s['std_return']}%)，策略不稳定"))

        if not issues:
            issues.append(("good", "策略表现良好，未发现严重问题"))

        html += f"""
<div class="diag-box {'good' if issues[0][0]=='good' else 'warn' if issues[0][0]=='warn' else 'danger'}">
  <h3>{s['name']} <span class="tag {('tag-trend' if stype=='趋势' else 'tag-reversal')}">{stype}</span></h3>
  <p style="margin:4px 0;color:#94a3b8">平均: {'+' if s['avg_return']>0 else ''}{s['avg_return']}% | 中位: {s['median_return']}% | 夏普: {s['avg_sharpe']} | 回撤: {s['avg_drawdown']}% | 胜率: {s['avg_win_rate']}% | 交易: {s['avg_trades']}</p>
"""
        for level, text in issues:
            icon = "✅" if level == "good" else ("⚠️" if level == "warn" else "🔴")
            html += f"  <p>{icon} {text}</p>\n"
        if suggestions:
            html += "  <p style='color:#eab308;margin-top:6px'>💡 改进建议:</p>\n"
            for sug in suggestions:
                html += f"  <p style='color:#94a3b8;padding-left:16px'>→ {sug}</p>\n"
        html += "</div>"

    # ===== 五、创业板适配性问题分析 =====
    html += """
<h2>五、创业板适配性分析与改进方向</h2>

<h3>5.1 创业板特征</h3>
<div class="diag-box">
  <p>创业板股票相比主板有显著差异：</p>
  <p>• <strong>涨跌幅限制±20%</strong>（主板±10%），单日波动更大</p>
  <p>• <strong>成长性强</strong>，科技/医药占比高，估值波动大</p>
  <p>• <strong>游资活跃</strong>，短线波动剧烈，技术指标噪音更多</p>
  <p>• <strong>趋势持续性差</strong>，快速拉涨后容易A杀</p>
</div>

<h3>5.2 策略表现总评</h3>
<div class="diag-box">"""

    # 总体评价
    if avg_all > 0:
        html += f"<p>✅ 8策略在创业板平均收益{'+' if avg_all>0 else ''}{avg_all}%，策略整体在创业板有效</p>"
    else:
        html += f"<p>🔴 8策略在创业板平均收益{avg_all}%，策略整体在创业板表现不佳</p>"

    if pos_all < 40:
        html += f"<p>⚠️ 正收益占比仅{pos_all}%，策略在创业板的普适性较差</p>"

    if zero_trade > 20:
        html += f"<p>⚠️ 零交易率{zero_trade}%，部分策略入场条件对创业板波动特征不适应</p>"

    # 趋势 vs 反转对比
    trend_strats = ["dual_ma", "macd", "momentum", "atr_turtle", "pullback"]
    reversal_strats = ["rsi", "bollinger", "boll_rsi"]
    trend_avg = np.mean([ss[sk]["avg_return"] for sk in trend_strats if sk in ss])
    reversal_avg = np.mean([ss[sk]["avg_return"] for sk in reversal_strats if sk in ss])
    html += f"""
  <p style="margin-top:10px"><strong>趋势类策略平均:</strong> {trend_avg:.2f}% | <strong>反转类策略平均:</strong> {reversal_avg:.2f}%</p>
  <p>→ {'趋势策略更适合创业板' if trend_avg > reversal_avg else '反转策略更适合创业板'}（差异: {abs(trend_avg - reversal_avg):.2f}%）</p>
</div>

<h3>5.3 核心改进建议</h3>
<ul class="improve-list">
  <li><strong>创业板涨跌幅±20%适配</strong>
    <br>→ ATR止损倍数对创业板应更宽松（2.0→2.5），避免被正常波动震出
    <br>→ 涨跌停过滤阈值需从3%调整为5%+（创业板±20%限制下3%跳空很常见）
  </li>
  <li><strong>波动率差异化参数</strong>
    <br>→ 创业板平均波动率高于主板，ADX阈值应适当降低（20→18）
    <br>→ 动量策略的突破阈值（5%）在创业板可能偏低，容易产生假突破信号
  </li>
  <li><strong>趋势跟踪 vs 均值回归</strong>
    <br>→ 创业板趋势持续性差，纯趋势策略容易在快速反转中亏损
    <br>→ {'趋势策略在创业板表现优于反转' if trend_avg > reversal_avg else '反转策略表现略好，可增加均值回归类策略权重'}
    <br>→ 建议在组合策略中根据板块（创业板 vs 主板）动态调整策略权重
  </li>
  <li><strong>创业板专属过滤规则</strong>
    <br>→ 增加20cm涨停附近不追涨规则
    <br>→ 创业板次新股（上市<2年）波动极端，应单独处理或排除
    <br>→ 创业板龙头效应更明显，可增加市值/成交量排名过滤
  </li>
  <li><strong>冷却期优化</strong>
    <br>→ 创业板波动大，止损退出后快速反弹概率高，冷却期应适当缩短
    <br>→ 止盈退出可短冷却甚至无冷却，硬止损后长冷却
  </li>
</ul>
"""

    # ===== 六、失败记录 =====
    if analysis["failed_tests"] > 0:
        html += f"""
<h2>六、回测失败记录 ({analysis['failed_tests']}个)</h2>
<table>
<tr><th>股票</th><th>策略</th><th>错误信息</th></tr>"""
        for f in analysis["failed_list"]:
            html += f"<tr><td>{f['name']}</td><td>{f['strategy']}</td><td>{f['error']}</td></tr>"
        html += "</table>"

    # ===== 附录：完整数据 =====
    html += """
<h2>附录：完整回测数据</h2>
<table>
<tr><th>股票</th><th>行业</th><th>策略</th><th>收益率%</th><th>夏普</th><th>最大回撤%</th><th>交易次数</th><th>胜率%</th></tr>"""
    for d in sorted(detail, key=lambda x: (x["stock_code"], x["strategy_key"])):
        ret_c = "green" if d["total_return"] > 0 else "red"
        html += f"""<tr>
  <td>{d['stock_name']}</td><td>{d['stock_sector']}</td>
  <td>{d['strategy_name']}</td>
  <td class="{ret_c}">{'+' if d['total_return']>0 else ''}{d['total_return']}%</td>
  <td>{d['sharpe_ratio']}</td>
  <td>{d['max_drawdown']}%</td>
  <td>{d['total_trades']}</td>
  <td>{d['win_rate']}%</td>
</tr>"""
    html += "</table>"

    html += f"""
<div class="footer">
  创业板策略回测分析报告 | v13 后复权 + 真实A股费率 | 生成于 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}<br>
  此报告仅用于策略改进参考，不构成投资建议
</div>
</div>
</body>
</html>"""

    return html


def main():
    logger.info("=" * 60)
    logger.info("创业板策略回测分析 v13")
    logger.info("=" * 60)

    # 1. 执行回测
    results = run_all_backtests()

    # 2. 分析结果
    analysis = analyze_results(results)
    if not analysis:
        logger.error("无有效回测结果")
        return

    # 3. 生成HTML报告
    html = generate_html_report(analysis)
    if html:
        with open(OUTPUT_HTML, "w", encoding="utf-8") as f:
            f.write(html)
        logger.info(f"HTML报告已生成: {OUTPUT_HTML}")

    # 4. 同时保存JSON数据
    json_file = os.path.join(OUTPUT_DIR, "gem_analysis_data.json")
    # 去掉trade_list（太大）
    clean_detail = []
    for d in analysis["detail"]:
        cd = {k: v for k, v in d.items() if k != "trade_list"}
        clean_detail.append(cd)
    analysis["detail"] = clean_detail
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(analysis, f, ensure_ascii=False, indent=2)
    logger.info(f"JSON数据已保存: {json_file}")

    # 5. 打印摘要
    logger.info("\n" + "=" * 60)
    logger.info("策略排名（按平均收益）:")
    ranked = sorted(analysis["strategy_stats"].values(), key=lambda x: x["avg_return"], reverse=True)
    for i, s in enumerate(ranked):
        logger.info(f"  {i+1}. {s['name']:12s} 平均:{s['avg_return']:+7.2f}% 中位:{s['median_return']:+7.2f}% 正收益:{s['pos_pct']:5.1f}% 夏普:{s['avg_sharpe']:.4f}")
    logger.info("=" * 60)

    print(f"\n报告已生成: {OUTPUT_HTML}")


if __name__ == "__main__":
    main()
