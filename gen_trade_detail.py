"""把交易明细区块插入 strategy_analysis.html — 纯 CSS radio-tab 方案，无需 JS"""
import json
from datetime import date

with open("_backtest_data.json", encoding="utf-8") as f:
    all_data = json.load(f)

KEY_ORDER = ["dual_ma", "rsi", "macd", "bollinger", "momentum", "boll_rsi", "atr_turtle"]

def calc_stats(trades):
    wins  = [t for t in trades if t["pnl"] > 0]
    losses= [t for t in trades if t["pnl"] <= 0]
    aw = sum(t["pnl"] for t in wins)  / len(wins)  if wins   else 0
    al = sum(t["pnl"] for t in losses)/ len(losses) if losses else 0
    rr = abs(aw / al) if al != 0 else float("inf")
    return aw, al, rr

def hold_days(buy_date, sell_date):
    return (date.fromisoformat(sell_date) - date.fromisoformat(buy_date)).days

# ---- 纯 CSS radio-tab 方案 ----
# 原理：<input type="radio" hidden> + <label> 当 Tab 按钮
#       用 :checked ~ .tab-panels .trade-panel 选择器控制显隐，无需任何 JS

css_extra = """
/* ===== 纯 CSS Radio Tab ===== */
.tab-radio { display: none; }
.trade-tabs-wrap { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 16px; }
.trade-tabs-wrap label {
  padding: 6px 14px; border-radius: 20px; font-size: .8rem; font-weight: 600;
  cursor: pointer; background: #21262d; border: 1px solid #30363d; color: #8b949e;
  transition: all .15s; user-select: none;
}
.trade-tabs-wrap label:hover { border-color: #58a6ff; color: #58a6ff; }
.tab-panels .trade-panel { display: none; }
"""

# 为每个 tab 生成 :checked 选择器
for i, key in enumerate(KEY_ORDER):
    if key not in all_data: continue
    css_extra += (
        f"#tab-{key}:checked ~ .trade-tabs-wrap label[for='tab-{key}']"
        "{ background:#1f6feb; border-color:#1f6feb; color:#fff; }\n"
        f"#tab-{key}:checked ~ .tab-panels #panel-{key} {{ display:block; }}\n"
    )

css_extra += """
/* 明细表样式（如已有则忽略） */
.trade-summary { display:flex; gap:24px; flex-wrap:wrap; background:#161b22;
  border:1px solid #30363d; border-radius:8px; padding:14px 20px; margin-bottom:14px; }
.ts-item { text-align:center; }
.ts-val  { font-size:1.15rem; font-weight:700; }
.ts-lbl  { font-size:.72rem; color:#7d8590; margin-top:2px; }
.detail-table { width:100%; border-collapse:collapse; font-size:.82rem; }
.detail-table th { background:#161b22; color:#7d8590; font-size:.75rem; font-weight:600;
  padding:9px 10px; text-align:right; border-bottom:1px solid #30363d; white-space:nowrap; }
.detail-table th:nth-child(1),.detail-table th:nth-child(2),
.detail-table th:nth-child(3),.detail-table th:nth-child(4) { text-align:center; }
.detail-table td { padding:8px 10px; text-align:right; border-bottom:1px solid #21262d; }
.detail-table td:nth-child(1),.detail-table td:nth-child(2),
.detail-table td:nth-child(3),.detail-table td:nth-child(4) { text-align:center; }
.detail-table tr:last-child td { border-bottom:none; }
.detail-table tr:hover td { background:rgba(255,255,255,.03); }
.win-row  td:nth-child(1) { color:#3fb950; font-weight:600; }
.loss-row td:nth-child(1) { color:#f85149; font-weight:600; }
.pnl-pos { color:#3fb950; }
.pnl-neg { color:#f85149; }
.tag-hold { display:inline-block; background:rgba(88,166,255,.12); color:#58a6ff;
  border-radius:4px; padding:1px 6px; font-size:.72rem; margin-left:4px; }
"""

# ---- radios (在 wrap 外面，作为兄弟节点，这样 ~ 选择器才能生效) ----
radios_html = ""
for i, key in enumerate(KEY_ORDER):
    if key not in all_data: continue
    checked = ' checked' if i == 0 else ''
    radios_html += f'<input type="radio" class="tab-radio" id="tab-{key}" name="trade-tabs"{checked}>\n'

# ---- labels (tab 按钮) ----
labels_html = '<div class="trade-tabs-wrap">\n'
for key in KEY_ORDER:
    if key not in all_data: continue
    name = all_data[key]["strategy"]
    labels_html += f'  <label for="tab-{key}">{name}</label>\n'
labels_html += '</div>\n'

# ---- panels ----
panels_html = '<div class="tab-panels">\n'
for key in KEY_ORDER:
    if key not in all_data: continue
    r      = all_data[key]
    trades = r["trade_list"]
    aw, al, rr = calc_stats(trades)
    wins_n   = len([t for t in trades if t["pnl"] > 0])
    losses_n = r["total_trades"] - wins_n
    ret_cls    = "green" if r["total_return"] >= 0 else "red"
    sharpe_cls = "green" if r["sharpe_ratio"] >= 0.5 else ("yellow" if r["sharpe_ratio"] >= 0 else "red")
    rr_str     = f"{rr:.2f}" if rr != float("inf") else "∞"

    summary = (
        '<div class="trade-summary">'
        f'<div class="ts-item"><div class="ts-val {ret_cls}">{r["total_return"]:+.2f}%</div><div class="ts-lbl">总收益</div></div>'
        f'<div class="ts-item"><div class="ts-val {sharpe_cls}">{r["sharpe_ratio"]:.3f}</div><div class="ts-lbl">夏普比率</div></div>'
        f'<div class="ts-item"><div class="ts-val">{r["win_rate"]:.1f}%</div><div class="ts-lbl">胜率（{wins_n}胜/{losses_n}败）</div></div>'
        f'<div class="ts-item"><div class="ts-val">{rr_str}</div><div class="ts-lbl">盈亏比</div></div>'
        f'<div class="ts-item"><div class="ts-val">{r["total_trades"]}</div><div class="ts-lbl">交易次数</div></div>'
        f'<div class="ts-item"><div class="ts-val red">{r["max_drawdown"]:.2f}%</div><div class="ts-lbl">最大回撤</div></div>'
        f'<div class="ts-item"><div class="ts-val">{r["final_value"]:,.0f}</div><div class="ts-lbl">终值（元）</div></div>'
        '</div>'
    )

    rows = ""
    for i, t in enumerate(trades, 1):
        win      = t["pnl"] > 0
        row_cls  = "win-row" if win else "loss-row"
        mark     = "✓ 盈" if win else "✗ 亏"
        hd       = hold_days(t["buy_date"], t["date"])
        pnl_cls  = "pnl-pos" if win else "pnl-neg"
        buy_amt  = t["buy_price"]  * t["buy_size"]
        sell_amt = t["sell_price"] * t["sell_size"]
        rows += (
            f'<tr class="{row_cls}">'
            f'<td>{mark}</td><td>#{i}</td>'
            f'<td>{t["buy_date"]}</td>'
            f'<td>{t["date"]}<span class="tag-hold">{hd}天</span></td>'
            f'<td>{t["buy_price"]:,.2f}</td>'
            f'<td>{t["buy_size"]:,}</td>'
            f'<td>{buy_amt:,.0f}</td>'
            f'<td>{t["sell_price"]:,.2f}</td>'
            f'<td>{t["sell_size"]:,}</td>'
            f'<td>{sell_amt:,.0f}</td>'
            f'<td class="{pnl_cls}">{t["pnl"]:+,.2f}</td>'
            f'<td class="{pnl_cls}">{t["pnlcomm"]:+,.2f}</td>'
            '</tr>'
        )

    table = (
        '<div style="overflow-x:auto">'
        '<table class="detail-table"><thead><tr>'
        '<th>结果</th><th>#</th><th>开仓日</th><th>平仓日</th>'
        '<th>买入价(元)</th><th>买入量(股)</th><th>买入金额(元)</th>'
        '<th>卖出价(元)</th><th>卖出量(股)</th><th>卖出金额(元)</th>'
        '<th>毛盈亏(元)</th><th>佣后盈亏(元)</th>'
        '</tr></thead>'
        f'<tbody>{rows}</tbody></table></div>'
    )

    panels_html += f'<div class="trade-panel" id="panel-{key}">\n{summary}\n{table}\n</div>\n'

panels_html += '</div>\n'  # .tab-panels

trade_section = (
    "\n<!-- 交易明细 -->\n"
    '<h2>交易明细（含完整买卖价/量/金额）</h2>\n'
    + radios_html
    + labels_html
    + panels_html
)

# ---- 读取、清理旧内容、写入 ----
with open("strategy_analysis.html", encoding="utf-8") as f:
    html = f.read()

# 清理旧的 trade 区块（如有）
start_m = "\n<!-- 交易明细 -->"
end_m   = '<p style="text-align:center; color:#484f58'
if start_m in html:
    html = html[:html.index(start_m)] + "\n" + html[html.index(end_m):]

# 注入 CSS（插入 </style> 之前）
html = html.replace("</style>", css_extra + "\n</style>", 1)

# 插入明细区块
html = html.replace(end_m, trade_section + "\n" + end_m, 1)

with open("strategy_analysis.html", "w", encoding="utf-8") as f:
    f.write(html)

print(f"OK, size: {len(html)}")
