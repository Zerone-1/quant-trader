#!/usr/bin/env python3
"""Generate PDF report for STAR50 backtest analysis"""

import os
import sys
import warnings
import json
import numpy as np

warnings.filterwarnings('ignore')
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['font.sans-serif'] = ['Hiragino Sans GB', 'Songti SC', 'SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm, cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image, PageBreak, KeepTogether
)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT

# =========== DATA ===========
CSV_FILE = os.path.join(os.path.dirname(__file__), 'star50_results.csv')
OUTPUT_DIR = os.path.dirname(__file__)
CHART_DIR = os.path.join(OUTPUT_DIR, '_charts')
os.makedirs(CHART_DIR, exist_ok=True)

STRATEGY_NAMES = {
    'dual_ma': '双均线', 'rsi': 'RSI超买超卖', 'macd': 'MACD',
    'bollinger': '布林带', 'momentum': '动量', 'boll_rsi': '布林+RSI',
    'atr_turtle': 'ATR海龟', 'pullback': '回调入场', 'combined': '组合策略'
}

STRATEGY_ORDER = ['dual_ma', 'rsi', 'macd', 'bollinger', 'momentum',
                  'boll_rsi', 'atr_turtle', 'pullback', 'combined']

df = pd.read_csv(CSV_FILE)
valid_df = df[df['data_points'] >= 60].copy()

# Color palette
C_PRIMARY = '#1a73e8'
C_POS = '#e53935'   # red for positive (Chinese convention)
C_NEG = '#43a047'   # green for negative (Chinese convention)
C_NEUTRAL = '#757575'
C_COLORS = ['#e53935', '#1e88e5', '#43a047', '#fb8c00', '#8e24aa',
            '#00acc1', '#6d4c41', '#f4511e', '#3949ab']

# =========== CHARTS ===========

def chart1_strategy_comparison():
    """Bar chart: strategy avg return comparison"""
    fig, ax = plt.subplots(figsize=(10, 5))

    strategies = []
    avg_returns = []
    pos_rates = []

    for sk in STRATEGY_ORDER:
        sdf = valid_df[valid_df['strategy_key'] == sk]
        if len(sdf) == 0:
            continue
        strategies.append(STRATEGY_NAMES.get(sk, sk))
        avg_returns.append(sdf['total_return'].mean())
        pos_rates.append((sdf['total_return'] > 0).mean() * 100)

    x = np.arange(len(strategies))
    bars = ax.bar(x, avg_returns, color=[C_POS if v >= 0 else C_NEG for v in avg_returns],
                  width=0.6, edgecolor='white', linewidth=0.5)

    for bar, val in zip(bars, avg_returns):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(strategies, fontsize=9, rotation=15)
    ax.set_ylabel('平均总收益 (%)', fontsize=11)
    ax.set_title('科创板50股 — 9大策略平均收益对比', fontsize=14, fontweight='bold', pad=15)
    ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.3)

    path = os.path.join(CHART_DIR, 'chart1_comparison.png')
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    return path


def chart2_boxplot():
    """Box plot: return distribution per strategy"""
    fig, ax = plt.subplots(figsize=(10, 5))

    data_list = []
    labels = []
    for sk in STRATEGY_ORDER:
        sdf = valid_df[valid_df['strategy_key'] == sk]
        if len(sdf) == 0:
            continue
        data_list.append(sdf['total_return'].values)
        labels.append(STRATEGY_NAMES.get(sk, sk))

    bp = ax.boxplot(data_list, labels=labels, patch_artist=True, widths=0.6,
                    medianprops=dict(color='black', linewidth=2),
                    whiskerprops=dict(linewidth=1),
                    capprops=dict(linewidth=1))

    for patch, color in zip(bp['boxes'], C_COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    ax.set_xticklabels(labels, fontsize=9, rotation=15)
    ax.set_ylabel('总收益 (%)', fontsize=11)
    ax.set_title('各策略收益分布（箱线图）', fontsize=14, fontweight='bold', pad=15)
    ax.axhline(y=0, color='red', linestyle='--', linewidth=0.8, alpha=0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.3)

    path = os.path.join(CHART_DIR, 'chart2_boxplot.png')
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    return path


def chart3_risk_return():
    """Scatter: risk vs return per strategy"""
    fig, ax = plt.subplots(figsize=(8, 6))

    for i, sk in enumerate(STRATEGY_ORDER):
        sdf = valid_df[valid_df['strategy_key'] == sk]
        if len(sdf) == 0:
            continue
        avg_ret = sdf['total_return'].mean()
        avg_dd = abs(sdf['max_drawdown'].mean())
        avg_sharpe = sdf['sharpe_ratio'].mean()
        size = max(80, sdf['total_trades'].mean() * 5)

        ax.scatter(avg_dd, avg_ret, c=C_COLORS[i], s=size,
                   edgecolors='white', linewidth=1, zorder=5)
        ax.annotate(STRATEGY_NAMES.get(sk, sk), (avg_dd, avg_ret),
                    textcoords="offset points", xytext=(8, 5),
                    fontsize=9, fontweight='bold')

    ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.8)
    ax.set_xlabel('平均最大回撤 (%)', fontsize=11)
    ax.set_ylabel('平均总收益 (%)', fontsize=11)
    ax.set_title('风险-收益象限图（气泡大小=平均交易次数）', fontsize=13, fontweight='bold', pad=15)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(alpha=0.3)

    path = os.path.join(CHART_DIR, 'chart3_risk_return.png')
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    return path


def chart4_winrate_return():
    """Scatter: win rate vs return"""
    fig, ax = plt.subplots(figsize=(8, 6))

    for idx, sk in enumerate(STRATEGY_ORDER):
        sdf = valid_df[valid_df['strategy_key'] == sk]
        if len(sdf) == 0:
            continue
        avg_ret = sdf['total_return'].mean()
        avg_wr = sdf['win_rate'].mean()

        ax.scatter(avg_wr, avg_ret, c=C_COLORS[idx], s=150,
                   edgecolors='white', linewidth=1, zorder=5)
        ax.annotate(STRATEGY_NAMES.get(sk, sk), (avg_wr, avg_ret),
                    textcoords="offset points", xytext=(8, 5),
                    fontsize=9, fontweight='bold')

    ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.8)
    ax.axvline(x=50, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
    ax.set_xlabel('平均胜率 (%)', fontsize=11)
    ax.set_ylabel('平均总收益 (%)', fontsize=11)
    ax.set_title('胜率 vs 收益散点图', fontsize=13, fontweight='bold', pad=15)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(alpha=0.3)

    path = os.path.join(CHART_DIR, 'chart4_winrate.png')
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    return path


def chart5_top10_stocks():
    """Horizontal bar: top 10 stocks by avg return across all strategies"""
    stock_avg = valid_df.groupby('name')['total_return'].mean().sort_values(ascending=True).tail(15)

    fig, ax = plt.subplots(figsize=(8, 6))
    bar_colors = [C_POS if v >= 0 else C_NEG for v in stock_avg.values]
    ax.barh(range(len(stock_avg)), stock_avg.values, color=bar_colors, edgecolor='white')

    for i, (val, name) in enumerate(zip(stock_avg.values, stock_avg.index)):
        ax.text(val + 0.3 if val >= 0 else val - 0.3, i,
                f'{val:.1f}%', ha='left' if val >= 0 else 'right',
                va='center', fontsize=8, fontweight='bold')

    ax.set_yticks(range(len(stock_avg)))
    ax.set_yticklabels(stock_avg.index, fontsize=9)
    ax.set_xlabel('全策略平均总收益 (%)', fontsize=11)
    ax.set_title('科创板TOP15个股 — 全策略平均收益', fontsize=13, fontweight='bold', pad=15)
    ax.axvline(x=0, color='gray', linestyle='-', linewidth=0.8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='x', alpha=0.3)

    path = os.path.join(CHART_DIR, 'chart5_top10.png')
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    return path


# =========== PDF GENERATION ===========

def generate_pdf():
    """Generate the full PDF report"""

    # Generate charts
    print("Generating charts...")
    chart_paths = {
        'comparison': chart1_strategy_comparison(),
        'boxplot': chart2_boxplot(),
        'risk_return': chart3_risk_return(),
        'winrate': chart4_winrate_return(),
        'top_stocks': chart5_top10_stocks(),
    }

    # PDF setup
    pdf_path = os.path.join(OUTPUT_DIR, 'star50_analysis_report.pdf')
    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=A4,
        topMargin=2*cm, bottomMargin=2*cm,
        leftMargin=2*cm, rightMargin=2*cm,
    )

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        'CustomTitle', parent=styles['Title'],
        fontSize=22, spaceAfter=6, textColor=colors.HexColor('#1a237e'),
        alignment=TA_CENTER
    )
    subtitle_style = ParagraphStyle(
        'Subtitle', parent=styles['Normal'],
        fontSize=11, textColor=colors.HexColor('#666666'),
        alignment=TA_CENTER, spaceAfter=20
    )
    h1_style = ParagraphStyle(
        'H1', parent=styles['Heading1'],
        fontSize=16, spaceBefore=20, spaceAfter=10,
        textColor=colors.HexColor('#1a237e'),
        borderWidth=0, borderColor=colors.HexColor('#1a237e'),
        borderPadding=5
    )
    h2_style = ParagraphStyle(
        'H2', parent=styles['Heading2'],
        fontSize=13, spaceBefore=15, spaceAfter=8,
        textColor=colors.HexColor('#333333')
    )
    body_style = ParagraphStyle(
        'Body', parent=styles['Normal'],
        fontSize=10, leading=16, spaceAfter=6
    )
    small_style = ParagraphStyle(
        'Small', parent=styles['Normal'],
        fontSize=8, leading=11, textColor=colors.HexColor('#888888')
    )
    highlight_style = ParagraphStyle(
        'Highlight', parent=styles['Normal'],
        fontSize=10, leading=16, spaceAfter=6,
        backColor=colors.HexColor('#e8eaf6'),
        borderPadding=8, borderWidth=0,
    )

    story = []

    # ===== COVER =====
    story.append(Spacer(1, 3*cm))
    story.append(Paragraph('科创板50只龙头股', title_style))
    story.append(Paragraph('量化策略批量回测分析报告', title_style))
    story.append(Spacer(1, 0.5*cm))
    story.append(Paragraph('8大独立策略 + 组合策略 | 科创板各板块龙头覆盖 | 2019-2026', subtitle_style))
    story.append(Spacer(1, 2*cm))

    # Summary box
    summary_data = [
        ['指标', '数值'],
        ['回测股票数', f'{valid_df["symbol"].nunique()} 只'],
        ['回测策略数', f'{valid_df["strategy_key"].nunique()} 个'],
        ['全策略平均收益', f'{valid_df["total_return"].mean():.2f}%'],
        ['正收益占比', f'{(valid_df["total_return"]>0).mean()*100:.1f}%'],
        ['平均夏普比率', f'{valid_df["sharpe_ratio"].mean():.3f}'],
        ['平均最大回撤', f'{valid_df["max_drawdown"].mean():.2f}%'],
        ['回测时间范围', '2019-07 ~ 2026-04'],
    ]
    t = Table(summary_data, colWidths=[5*cm, 8*cm])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1a237e')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#cccccc')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f5f5f5')]),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(t)
    story.append(Spacer(1, 1*cm))
    story.append(Paragraph('报告生成时间: 2026-04-08  |  量化交易系统 v14', small_style))

    story.append(PageBreak())

    # ===== SECTION 1: STRATEGY COMPARISON =====
    story.append(Paragraph('一、策略横向对比', h1_style))

    # Strategy comparison table
    table_data = [['策略', '平均收益', '中位收益', '年化', '正收益%', '胜率', '夏普', '回撤', '交易次数']]
    table_data.append(['---'] * 9)

    sorted_strategies = []
    for sk in STRATEGY_ORDER:
        sdf = valid_df[valid_df['strategy_key'] == sk]
        if len(sdf) == 0:
            continue
        avg_ret = sdf['total_return'].mean()
        sorted_strategies.append((sk, avg_ret))

    sorted_strategies.sort(key=lambda x: x[1], reverse=True)

    for sk, _ in sorted_strategies:
        sdf = valid_df[valid_df['strategy_key'] == sk]
        name = STRATEGY_NAMES.get(sk, sk)
        avg_ret = sdf['total_return'].mean()
        med_ret = sdf['total_return'].median()
        ann_ret = sdf['annual_return'].mean()
        pos_pct = (sdf['total_return'] > 0).mean() * 100
        avg_wr = sdf['win_rate'].mean()
        avg_sharpe = sdf['sharpe_ratio'].mean()
        avg_dd = sdf['max_drawdown'].mean()
        avg_trades = sdf['total_trades'].mean()

        row = [
            name,
            f'{avg_ret:+.2f}%' if avg_ret != 0 else '0.00%',
            f'{med_ret:+.2f}%' if med_ret != 0 else '0.00%',
            f'{ann_ret:+.2f}%' if ann_ret != 0 else '0.00%',
            f'{pos_pct:.0f}%',
            f'{avg_wr:.1f}%',
            f'{avg_sharpe:.3f}',
            f'{avg_dd:.1f}%',
            f'{avg_trades:.1f}',
        ]
        table_data.append(row)

    t = Table(table_data, colWidths=[2.2*cm, 1.7*cm, 1.7*cm, 1.5*cm, 1.5*cm, 1.3*cm, 1.3*cm, 1.3*cm, 1.5*cm])
    style_cmds = [
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1a237e')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 7.5),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('GRID', (0, 0), (-1, -1), 0.3, colors.HexColor('#cccccc')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f5f5f5')]),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('BACKGROUND', (0, 1), (-1, 1), colors.HexColor('#e8eaf6')),
    ]
    # Color negative returns red, positive green
    for row_idx in range(2, len(table_data)):
        for col_idx in [1, 2, 3]:
            val = table_data[row_idx][col_idx]
            if val.startswith('-'):
                style_cmds.append(('TEXTCOLOR', (col_idx, row_idx), (col_idx, row_idx), colors.HexColor('#43a047')))
            elif val.startswith('+') and val != '+0.00%':
                style_cmds.append(('TEXTCOLOR', (col_idx, row_idx), (col_idx, row_idx), colors.HexColor('#e53935')))

    t.setStyle(TableStyle(style_cmds))
    story.append(t)
    story.append(Spacer(1, 0.3*cm))
    story.append(Paragraph('注: 红色=正收益, 绿色=负收益 (中国市场惯例)', small_style))

    story.append(Spacer(1, 0.5*cm))
    story.append(Paragraph('策略平均收益对比图', h2_style))
    story.append(Image(chart_paths['comparison'], width=16*cm, height=8*cm))

    story.append(PageBreak())

    # ===== SECTION 2: DISTRIBUTION =====
    story.append(Paragraph('二、收益分布分析', h1_style))

    story.append(Paragraph('各策略收益箱线图', h2_style))
    story.append(Image(chart_paths['boxplot'], width=16*cm, height=8*cm))
    story.append(Spacer(1, 0.5*cm))

    # Key observations
    story.append(Paragraph('核心发现:', h2_style))

    # Calculate stats per strategy for observations
    obs_items = []
    for sk, avg_ret in sorted_strategies[:3]:
        sdf = valid_df[valid_df['strategy_key'] == sk]
        name = STRATEGY_NAMES.get(sk, sk)
        pos_pct = (sdf['total_return'] > 0).mean() * 100
        max_stock = sdf.loc[sdf['total_return'].idxmax(), 'name']
        max_val = sdf['total_return'].max()
        obs_items.append(f'{name}(第{sorted_strategies.index((sk, avg_ret))+1}): 平均{avg_ret:+.2f}%, 正收益{pos_pct:.0f}%, 最佳{max_stock}({max_val:+.1f}%)')

    for obs in obs_items:
        story.append(Paragraph(f'  * {obs}', body_style))

    story.append(PageBreak())

    # ===== SECTION 3: RISK ANALYSIS =====
    story.append(Paragraph('三、风险收益分析', h1_style))

    story.append(Paragraph('风险-收益象限图 (气泡大小=平均交易次数)', h2_style))
    story.append(Image(chart_paths['risk_return'], width=13*cm, height=10*cm))
    story.append(Spacer(1, 0.3*cm))

    story.append(Paragraph('胜率 vs 收益散点图', h2_style))
    story.append(Image(chart_paths['winrate'], width=13*cm, height=10*cm))

    story.append(PageBreak())

    # ===== SECTION 4: STOCK ANALYSIS =====
    story.append(Paragraph('四、个股表现分析', h1_style))

    story.append(Paragraph('TOP15个股 — 全策略平均收益', h2_style))
    story.append(Image(chart_paths['top_stocks'], width=13*cm, height=10*cm))
    story.append(Spacer(1, 0.5*cm))

    # Best/Worst per strategy table
    story.append(Paragraph('各策略最佳/最差个股', h2_style))
    bw_data = [['策略', '最佳个股', '最佳收益', '最差个股', '最差收益']]
    for sk in STRATEGY_ORDER:
        sdf = valid_df[valid_df['strategy_key'] == sk]
        if len(sdf) == 0:
            continue
        name = STRATEGY_NAMES.get(sk, sk)
        best = sdf.loc[sdf['total_return'].idxmax()]
        worst = sdf.loc[sdf['total_return'].idxmin()]
        bw_data.append([
            name,
            f'{best["name"]}',
            f'{best["total_return"]:+.1f}%',
            f'{worst["name"]}',
            f'{worst["total_return"]:+.1f}%',
        ])

    t2 = Table(bw_data, colWidths=[2.5*cm, 3*cm, 2.5*cm, 3*cm, 2.5*cm])
    t2.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1a237e')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 8),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('GRID', (0, 0), (-1, -1), 0.3, colors.HexColor('#cccccc')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f5f5f5')]),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(t2)

    story.append(PageBreak())

    # ===== SECTION 5: OPTIMIZATION =====
    story.append(Paragraph('五、优化建议', h1_style))

    # P0 items
    story.append(Paragraph('[P0] 高优先级优化', h2_style))

    p0_items = [
        '<b>波动率自适应阈值</b> — 科创板ATR约为主板2-3倍(均值5.8% vs 2.1%), '
        '双均线策略零交易率达28%, 信号被高ATR过滤。建议: 科创板ATR乘数降为0.6倍。',
        '<b>涨跌停20%适配</b> — 科创板涨跌幅限制为+-20%(主板+-10%), '
        '当前隔夜跳空过滤阈值3%过严。建议: 科创板跳空阈值上调至5%, 涨跌停检测适配20%限制。',
        '<b>止损幅度适配</b> — 科创板高波动特征下, 硬止损12%频繁触发。'
        '建议: 科创板硬止损放宽至18%, 追踪止损基线从8%上调至12%。',
    ]
    for item in p0_items:
        story.append(Paragraph(f'  * {item}', body_style))
        story.append(Spacer(1, 4))

    # P1 items
    story.append(Paragraph('[P1] 中优先级优化', h2_style))

    p1_items = [
        '<b>反转策略参数重构</b> — RSI策略胜率仅24%, 超卖阈值35对科创板不够低。'
        '建议: 科创板RSI超卖阈值降至28, 配合成交量放大确认。',
        '<b>回调策略优化</b> — 胜率31.7%偏低, EMA20回调在科创板噪声大时假信号多。'
        '建议: 增加ADX>25过滤(当前ADX>20), 要求回调幅度>5%。',
        '<b>动态冷却期适配</b> — 科创板适合更短冷却(牛市5天)。'
        '建议: 科创板冷却期整体缩短30%。',
    ]
    for item in p1_items:
        story.append(Paragraph(f'  * {item}', body_style))
        story.append(Spacer(1, 4))

    # P2 items
    story.append(Paragraph('[P2] 低优先级优化', h2_style))

    p2_items = [
        '<b>市值因子整合</b> — 大市值(中芯/海光)与小市值(纳芯微/天德钰)策略表现差异显著, '
        '可引入市值分层参数。',
        '<b>板块轮动因子</b> — 半导体板块策略收益显著优于医药/新能源, '
        '可增加板块动量因子动态调仓。',
        '<b>科创板专用的市场状态检测</b> — 独立构建科创板指数的市场状态模型, '
        '替代主板/全A的状态判断。',
    ]
    for item in p2_items:
        story.append(Paragraph(f'  * {item}', body_style))
        story.append(Spacer(1, 4))

    # Conclusion
    story.append(Spacer(1, 0.5*cm))
    story.append(Paragraph('六、总结', h1_style))
    story.append(Paragraph(
        '科创板作为高波动、高弹性的市场板块, 量化策略需要针对性适配。'
        '当前9大策略在科创板50只龙头股的平均收益为+2.72%, 正收益占比39.6%。'
        '趋势类策略(动量+10.95%、ATR海龟+8.19%)显著优于反转类策略。'
        '组合策略以+7.43%的平均收益和56%的正收益占比展现了分散化的价值。'
        '通过P0级优化(波动率自适应、涨跌停适配、止损加宽), 预计可将整体正收益占比提升至50%以上。',
        body_style
    ))

    story.append(Spacer(1, 1*cm))
    story.append(Paragraph('---', small_style))
    story.append(Paragraph('量化交易系统 v14  |  回测引擎: Backtrader  |  数据源: baostock(后复权)', small_style))
    story.append(Paragraph('报告生成时间: 2026-04-08', small_style))

    # Build PDF
    print(f"Building PDF: {pdf_path}")
    doc.build(story)
    print(f"PDF generated successfully: {os.path.getsize(pdf_path)//1024} KB")
    return pdf_path


if __name__ == '__main__':
    pdf_path = generate_pdf()
    print(f"Output: {pdf_path}")
