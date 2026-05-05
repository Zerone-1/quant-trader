#!/usr/bin/env python3
"""Generate charts for ChiNext backtest analysis PPT"""

import os, warnings, json, numpy as np
warnings.filterwarnings('ignore')
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['font.sans-serif'] = ['Hiragino Sans GB', 'Songti SC', 'SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False
import matplotlib.pyplot as plt

CHART_DIR = "/Users/fengwei/quant-trader/batch_results/_gem_charts"
os.makedirs(CHART_DIR, exist_ok=True)

# Load data
with open("/Users/fengwei/quant-trader/batch_results/gem_analysis_data.json") as f:
    data = json.load(f)

ss = data["strategy_stats"]
stocks = data["stock_stats"]
details = data["detail"]

C_POS = '#E53935'
C_NEG = '#43A047'
C_COLORS = ['#E53935', '#1E88E5', '#43A047', '#FB8C00', '#8E24AA', '#00ACC1', '#6D4C41', '#F4511E']

# ===== CHART 1: Strategy Comparison Bar =====
fig, ax = plt.subplots(figsize=(10, 5))
strategies_sorted = sorted(ss.items(), key=lambda x: x[1]["avg_return"], reverse=True)
names = [v["name"].replace("策略","") for k, v in strategies_sorted]
returns = [v["avg_return"] for k, v in strategies_sorted]

bars = ax.bar(range(len(names)), returns, 
              color=[C_POS if v >= 0 else C_NEG for v in returns],
              width=0.6, edgecolor='white', linewidth=0.5)
for bar, val in zip(bars, returns):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
            f'{val:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')

ax.set_xticks(range(len(names)))
ax.set_xticklabels(names, fontsize=10)
ax.set_ylabel('平均总收益 (%)', fontsize=12)
ax.set_title('创业板10股 — 8大策略平均收益对比 (v14)', fontsize=14, fontweight='bold', pad=15)
ax.axhline(y=0, color='gray', linewidth=0.8)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='y', alpha=0.3)
plt.savefig(os.path.join(CHART_DIR, 'chart1_comparison.png'), dpi=150, bbox_inches='tight', facecolor='white')
plt.close()

# ===== CHART 2: Stock Performance =====
fig, ax = plt.subplots(figsize=(10, 5))
stocks_sorted = sorted(stocks.items(), key=lambda x: x[1]["avg_return"])
s_names = [v["name"] for k, v in stocks_sorted]
s_returns = [v["avg_return"] for k, v in stocks_sorted]
s_sectors = [v["sector"] for k, v in stocks_sorted]

bar_colors = [C_POS if v >= 0 else C_NEG for v in s_returns]
ax.barh(range(len(s_names)), s_returns, color=bar_colors, edgecolor='white', height=0.6)
for i, (val, name) in enumerate(zip(s_returns, s_names)):
    offset = 2 if val >= 0 else -2
    ax.text(val + offset, i, f'{val:.1f}%', ha='left' if val >= 0 else 'right',
            va='center', fontsize=9, fontweight='bold')
    ax.text(-2, i, s_sectors[i], ha='right', va='center', fontsize=7, color='gray')

ax.set_yticks(range(len(s_names)))
ax.set_yticklabels(s_names, fontsize=10)
ax.set_xlabel('全策略平均总收益 (%)', fontsize=11)
ax.set_title('创业板10只龙头 — 全策略平均收益排名', fontsize=14, fontweight='bold', pad=15)
ax.axvline(x=0, color='gray', linewidth=0.8)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='x', alpha=0.3)
plt.savefig(os.path.join(CHART_DIR, 'chart2_stocks.png'), dpi=150, bbox_inches='tight', facecolor='white')
plt.close()

# ===== CHART 3: Risk-Return Scatter =====
fig, ax = plt.subplots(figsize=(8, 6))
for i, (k, v) in enumerate(strategies_sorted):
    avg_ret = v["avg_return"]
    avg_dd = v["avg_drawdown"]
    avg_sharpe = v["avg_sharpe"]
    size = max(100, v["avg_trades"] * 4)
    ax.scatter(avg_dd, avg_ret, c=C_COLORS[i % len(C_COLORS)], s=size,
               edgecolors='white', linewidth=1, zorder=5)
    name_short = v["name"].replace("策略","")
    ax.annotate(name_short, (avg_dd, avg_ret),
                textcoords="offset points", xytext=(8, 5),
                fontsize=10, fontweight='bold')

ax.axhline(y=0, color='gray', linewidth=0.8)
ax.set_xlabel('平均最大回撤 (%)', fontsize=11)
ax.set_ylabel('平均总收益 (%)', fontsize=11)
ax.set_title('风险-收益象限图 (气泡大小=平均交易次数)', fontsize=13, fontweight='bold', pad=15)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(alpha=0.3)
plt.savefig(os.path.join(CHART_DIR, 'chart3_risk.png'), dpi=150, bbox_inches='tight', facecolor='white')
plt.close()

# ===== CHART 4: Win Rate vs Return =====
fig, ax = plt.subplots(figsize=(8, 6))
for i, (k, v) in enumerate(strategies_sorted):
    name_short = v["name"].replace("策略","")
    ax.scatter(v["avg_win_rate"], v["avg_return"], c=C_COLORS[i % len(C_COLORS)], s=180,
               edgecolors='white', linewidth=1, zorder=5)
    ax.annotate(name_short, (v["avg_win_rate"], v["avg_return"]),
                textcoords="offset points", xytext=(8, 5),
                fontsize=10, fontweight='bold')

ax.axhline(y=0, color='gray', linewidth=0.8)
ax.axvline(x=50, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
ax.set_xlabel('平均胜率 (%)', fontsize=11)
ax.set_ylabel('平均总收益 (%)', fontsize=11)
ax.set_title('胜率 vs 收益散点图', fontsize=13, fontweight='bold', pad=15)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(alpha=0.3)
plt.savefig(os.path.join(CHART_DIR, 'chart4_winrate.png'), dpi=150, bbox_inches='tight', facecolor='white')
plt.close()

# ===== CHART 5: Sector Heatmap =====
fig, ax = plt.subplots(figsize=(10, 5))
# Create matrix: strategy x stock
strategy_keys = [k for k, v in strategies_sorted]
stock_keys = [k for k, v in stocks_sorted]

matrix = []
for sk in strategy_keys:
    row = []
    for stk in stock_keys:
        d = [x for x in details if x["strategy_key"] == sk and x["stock_code"] == stk]
        row.append(d[0]["total_return"] if d else 0)
    matrix.append(row)

matrix = np.array(matrix)
im = ax.imshow(matrix, cmap='RdYlGn', aspect='auto', vmin=-70, vmax=200)

s_labels = [stocks[k]["name"] for k in stock_keys]
st_labels = [ss[k]["name"].replace("策略","") for k in strategy_keys]
ax.set_xticks(range(len(s_labels)))
ax.set_xticklabels(s_labels, fontsize=9, rotation=30, ha='right')
ax.set_yticks(range(len(st_labels)))
ax.set_yticklabels(st_labels, fontsize=9)

for i in range(len(st_labels)):
    for j in range(len(s_labels)):
        val = matrix[i, j]
        color = 'white' if abs(val) > 80 else 'black'
        ax.text(j, i, f'{val:.0f}', ha='center', va='center', fontsize=7, color=color, fontweight='bold')

plt.colorbar(im, ax=ax, shrink=0.8, label='总收益 (%)')
ax.set_title('策略×个股收益热力图', fontsize=14, fontweight='bold', pad=15)
plt.savefig(os.path.join(CHART_DIR, 'chart5_heatmap.png'), dpi=150, bbox_inches='tight', facecolor='white')
plt.close()

# ===== CHART 6: v13 vs v14 Comparison =====
fig, ax = plt.subplots(figsize=(10, 5))
v13_data = {
    "布林带": 0.5, "布林+RSI": 0.0, "RSI": 0.0, "动量": 86.2,
    "MACD": 33.82, "ATR海龟": 41.12, "回调": 7.94, "双均线": 3.82
}
v14_data = {
    "布林带": 10.4, "布林+RSI": -2.76, "RSI": -6.78, "动量": 67.6,
    "MACD": 33.82, "ATR海龟": 41.12, "回调": 7.94, "双均线": 3.82
}

labels = list(v13_data.keys())
v13_vals = [v13_data[l] for l in labels]
v14_vals = [v14_data[l] for l in labels]
x = np.arange(len(labels))
w = 0.35

bars1 = ax.bar(x - w/2, v13_vals, w, label='v13', color='#B0BEC5', edgecolor='white')
bars2 = ax.bar(x + w/2, v14_vals, w, label='v14', color='#1A237E', edgecolor='white')

for b1, b2, v13, v14 in zip(bars1, bars2, v13_vals, v14_vals):
    diff = v14 - v13
    if abs(diff) > 0.5:
        y_pos = max(b1.get_height(), b2.get_height()) + 2
        color = C_POS if diff > 0 else C_NEG
        ax.text(b2.get_x() + b2.get_width()/2, y_pos,
                f'{diff:+.1f}', ha='center', fontsize=8, color=color, fontweight='bold')

ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=9, rotation=15)
ax.set_ylabel('平均总收益 (%)', fontsize=11)
ax.set_title('v14 vs v13 策略改进对比 (创业板)', fontsize=14, fontweight='bold', pad=15)
ax.legend(fontsize=10)
ax.axhline(y=0, color='gray', linewidth=0.8)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='y', alpha=0.3)
plt.savefig(os.path.join(CHART_DIR, 'chart6_v13v14.png'), dpi=150, bbox_inches='tight', facecolor='white')
plt.close()

print(f"Charts saved to {CHART_DIR}")
print("Files:", os.listdir(CHART_DIR))
