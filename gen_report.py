"""
生成全策略回测分析报告 strategy_report.html
"""
import json, sys
from datetime import date as ddate

sys.path.insert(0, '.')
from backtest_engine import run_backtest

# ── 1. 跑数据 ──────────────────────────────────────────────
STRATEGIES = ["dual_ma","rsi","macd","bollinger","momentum","boll_rsi","atr_turtle"]
NAMES = {
    "dual_ma":    "双均线",
    "rsi":        "RSI",
    "macd":       "MACD",
    "bollinger":  "布林带",
    "momentum":   "动量",
    "boll_rsi":   "布林+RSI",
    "atr_turtle": "ATR海龟",
}
SYMBOL     = "600519"
MARKET     = "cn"
START_DATE = "2020-01-01"
END_DATE   = "2025-01-01"

all_data = {}
for key in STRATEGIES:
    r = run_backtest(SYMBOL, MARKET, key, START_DATE, END_DATE)
    if "error" not in r:
        all_data[key] = r

# ── 2. 工具函数 ────────────────────────────────────────────
def hold_days(buy_date, sell_date):
    try:
        return (ddate.fromisoformat(sell_date) - ddate.fromisoformat(buy_date)).days
    except:
        return "-"

def color_cls(val, positive_good=True):
    if val > 0: return "c-green" if positive_good else "c-red"
    if val < 0: return "c-red"   if positive_good else "c-green"
    return "c-gray"

def rating(r):
    score = 0
    if r["total_return"] > 20:  score += 2
    elif r["total_return"] > 0: score += 1
    if r["sharpe_ratio"] > 1.0: score += 2
    elif r["sharpe_ratio"] > 0.3: score += 1
    if r["win_rate"] > 50:      score += 1
    if r["max_drawdown"] < 15:  score += 1
    if score >= 5: return "推荐", "badge-green"
    if score >= 3: return "良好", "badge-blue"
    if score >= 1: return "一般", "badge-yellow"
    return "较差", "badge-red"

# ── 3. 构建资产曲线数据（JSON） ───────────────────────────
def build_equity_series(r):
    trades = r["trade_list"]
    cash = r["initial_cash"]
    pts  = [{"x": r["start"], "y": round(cash, 2)}]
    for t in trades:
        cash += t["pnlcomm"]
        pts.append({"x": t["date"], "y": round(cash, 2)})
    pts.append({"x": r["end"], "y": round(r["final_value"], 2)})
    return pts

# ── 4. 生成总览对比表 ─────────────────────────────────────
def build_overview_table():
    rows = ""
    sorted_data = sorted(all_data.items(), key=lambda x: -x[1]["total_return"])
    for i, (key, r) in enumerate(sorted_data):
        rt_cls  = color_cls(r["total_return"])
        sh_cls  = color_cls(r["sharpe_ratio"])
        dd_cls  = "c-red" if r["max_drawdown"] > 20 else ("c-yellow" if r["max_drawdown"] > 10 else "c-green")
        wr_cls  = "c-green" if r["win_rate"] >= 50 else ("c-yellow" if r["win_rate"] >= 35 else "c-red")
        label, badge = rating(r)
        medal = ["🥇","🥈","🥉","","","",""][i] if i < 3 else ""
        wins   = len([t for t in r["trade_list"] if t["pnl"] > 0])
        losses = r["total_trades"] - wins
        rows += f"""
        <tr data-key="{key}" class="overview-row" onclick="switchTab('{key}')">
          <td><span class="strat-name">{medal}{NAMES[key]}</span></td>
          <td><span class="{badge}">{label}</span></td>
          <td class="{rt_cls} mono">{r['total_return']:+.2f}%</td>
          <td class="mono c-gray">¥{r['final_value']/10000:.1f}w</td>
          <td class="{sh_cls} mono">{r['sharpe_ratio']:.3f}</td>
          <td class="{wr_cls} mono">{r['win_rate']:.1f}% <span class="sub">({wins}胜{losses}败)</span></td>
          <td class="{dd_cls} mono">-{r['max_drawdown']:.2f}%</td>
          <td class="mono c-gray">{r['total_trades']}</td>
        </tr>"""
    return rows

# ── 5. 生成单策略详情面板 ──────────────────────────────────
def build_panel(key):
    r      = all_data[key]
    trades = r["trade_list"]
    wins   = [t for t in trades if t["pnl"] > 0]
    losses = [t for t in trades if t["pnl"] <= 0]
    avg_win  = sum(t["pnl"] for t in wins)  / len(wins)  if wins   else 0
    avg_loss = sum(t["pnl"] for t in losses)/ len(losses) if losses else 0
    rr       = abs(avg_win / avg_loss) if avg_loss else 0
    total_pnl = sum(t["pnlcomm"] for t in trades)

    label, badge = rating(r)
    rt_cls = color_cls(r["total_return"])
    eq_pts = json.dumps(build_equity_series(r))

    # 指标卡
    metrics = f"""
    <div class="metrics-row">
      <div class="mcard">
        <div class="mval {rt_cls}">{r['total_return']:+.2f}%</div>
        <div class="mlbl">总收益率</div>
      </div>
      <div class="mcard">
        <div class="mval {color_cls(r['sharpe_ratio'])}">{r['sharpe_ratio']:.3f}</div>
        <div class="mlbl">夏普比率</div>
      </div>
      <div class="mcard">
        <div class="mval {'c-green' if r['win_rate']>=50 else 'c-yellow' if r['win_rate']>=35 else 'c-red'}">{r['win_rate']:.1f}%</div>
        <div class="mlbl">胜率 ({len(wins)}胜/{len(losses)}败)</div>
      </div>
      <div class="mcard">
        <div class="mval c-red">-{r['max_drawdown']:.2f}%</div>
        <div class="mlbl">最大回撤</div>
      </div>
      <div class="mcard">
        <div class="mval {'c-green' if rr>=1.5 else 'c-yellow' if rr>=1 else 'c-red'}">{rr:.2f}</div>
        <div class="mlbl">盈亏比</div>
      </div>
      <div class="mcard">
        <div class="mval c-gray">{r['total_trades']}</div>
        <div class="mlbl">交易次数</div>
      </div>
      <div class="mcard">
        <div class="mval {color_cls(total_pnl)}">¥{total_pnl/10000:.2f}w</div>
        <div class="mlbl">累计净盈亏</div>
      </div>
      <div class="mcard">
        <div class="mval c-gray">¥{r['final_value']/10000:.2f}w</div>
        <div class="mlbl">期末资产</div>
      </div>
    </div>"""

    # 资产曲线占位（用 canvas id 区分，JS 渲染）
    chart = f"""
    <div class="chart-wrap">
      <canvas id="chart-{key}" height="200"></canvas>
    </div>"""

    # 交易明细表
    if not trades:
        trade_rows = '<tr><td colspan="12" class="empty">暂无交易记录</td></tr>'
    else:
        trade_rows = ""
        for i, t in enumerate(trades, 1):
            win     = t["pnl"] > 0
            pnl_cls = "c-green" if win else "c-red"
            mark    = "盈" if win else "亏"
            mkc     = "win-mark" if win else "loss-mark"
            hd      = hold_days(t.get("buy_date",""), t["date"])
            ba      = t["buy_price"] * t["buy_size"]  if t.get("buy_price") and t.get("buy_size")  else 0
            sa      = t["sell_price"] * t["sell_size"] if t.get("sell_price") and t.get("sell_size") else 0
            trade_rows += f"""
            <tr>
              <td class="{mkc}">{mark}</td>
              <td class="mono c-gray">#{i}</td>
              <td class="mono">{t.get('buy_date','-')}</td>
              <td class="mono">{t['date']}<span class="hold-tag">{hd}天</span></td>
              <td class="mono">{t['buy_price']:,.2f}</td>
              <td class="mono">{t.get('buy_size','-'):,}</td>
              <td class="mono c-gray">{ba:,.0f}</td>
              <td class="mono">{t['sell_price']:,.2f}</td>
              <td class="mono">{t.get('sell_size','-'):,}</td>
              <td class="mono c-gray">{sa:,.0f}</td>
              <td class="mono {pnl_cls}">{t['pnl']:+,.2f}</td>
              <td class="mono {pnl_cls}">{t['pnlcomm']:+,.2f}</td>
            </tr>"""

    table = f"""
    <div class="table-scroll">
      <table class="trade-table">
        <thead>
          <tr>
            <th>结果</th><th>#</th>
            <th>开仓日</th><th>平仓日</th>
            <th>买入价</th><th>买入量</th><th>买入额</th>
            <th>卖出价</th><th>卖出量</th><th>卖出额</th>
            <th>毛盈亏</th><th>佣后盈亏</th>
          </tr>
        </thead>
        <tbody>{trade_rows}</tbody>
      </table>
    </div>"""

    return f"""
  <div class="tab-panel" id="panel-{key}" data-eq='{eq_pts}' data-init-cash="{r['initial_cash']}">
    <div class="panel-header">
      <span class="panel-title">{NAMES[key]}策略</span>
      <span class="{badge}">{label}</span>
      <span class="panel-period">{START_DATE} → {END_DATE} · 贵州茅台 {SYMBOL}</span>
    </div>
    {metrics}
    <div class="section-title">资产曲线</div>
    {chart}
    <div class="section-title">交易明细 <span class="trade-count">{len(trades)} 笔</span></div>
    {table}
  </div>"""

# ── 6. 组装所有面板 ───────────────────────────────────────
tab_labels = ""
tab_panels = ""
for i, key in enumerate(STRATEGIES):
    if key not in all_data: continue
    r = all_data[key]
    label, badge = rating(r)
    active = "active" if i == 0 else ""
    tab_labels += f'<button class="tab-btn {active}" onclick="switchTab(\'{key}\')" id="tab-btn-{key}">{NAMES[key]}<br><span class="tab-sub">{r["total_return"]:+.1f}%</span></button>\n'
    tab_panels += build_panel(key)

overview_rows = build_overview_table()

# ── 7. 所有策略的 equity 数据给 JS ───────────────────────
all_eq_json = {}
for key, r in all_data.items():
    all_eq_json[key] = build_equity_series(r)

# ── 8. 完整 HTML ──────────────────────────────────────────
html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>量化策略分析报告 · 贵州茅台 {SYMBOL}</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{font-family:-apple-system,'PingFang SC','Helvetica Neue',sans-serif;background:#0d1117;color:#e6edf3;min-height:100vh}}
a{{color:inherit;text-decoration:none}}

/* ── 顶栏 ── */
.topbar{{background:#161b22;border-bottom:1px solid #21262d;padding:16px 32px;display:flex;align-items:center;gap:16px;flex-wrap:wrap}}
.topbar h1{{font-size:1.25rem;font-weight:700;color:#e6edf3}}
.topbar .meta{{font-size:.82rem;color:#7d8590}}
.topbar .dot{{color:#30363d}}

/* ── 主布局 ── */
.layout{{display:flex;min-height:calc(100vh - 57px)}}

/* ── 左侧 Tab 栏 ── */
.sidebar{{width:130px;flex-shrink:0;background:#161b22;border-right:1px solid #21262d;padding:16px 8px;display:flex;flex-direction:column;gap:6px}}
.tab-btn{{background:transparent;border:1px solid transparent;border-radius:8px;color:#7d8590;cursor:pointer;padding:10px 8px;text-align:center;font-size:.8rem;font-weight:600;line-height:1.4;transition:all .15s;width:100%}}
.tab-btn:hover{{background:#21262d;color:#e6edf3;border-color:#30363d}}
.tab-btn.active{{background:#1c2d4d;border-color:#1f6feb;color:#58a6ff}}
.tab-sub{{font-size:.72rem;font-weight:400}}

/* ── 右侧内容区 ── */
.content{{flex:1;padding:24px 28px;overflow:auto;min-width:0}}

/* ── 总览区 ── */
.overview-wrap{{background:#161b22;border:1px solid #21262d;border-radius:10px;overflow:hidden;margin-bottom:28px}}
.overview-hd{{padding:14px 20px;border-bottom:1px solid #21262d;font-size:.95rem;font-weight:700;color:#e6edf3;display:flex;align-items:center;gap:8px}}
.overview-hd .sub{{font-size:.78rem;font-weight:400;color:#7d8590}}
.overview-table{{width:100%;border-collapse:collapse}}
.overview-table th{{background:#1c2128;font-size:.75rem;color:#7d8590;font-weight:600;padding:9px 14px;text-align:right;border-bottom:1px solid #21262d;white-space:nowrap}}
.overview-table th:first-child,.overview-table th:nth-child(2){{text-align:left}}
.overview-table td{{padding:10px 14px;text-align:right;border-bottom:1px solid #21262d;font-size:.85rem;vertical-align:middle}}
.overview-table td:first-child{{text-align:left}}
.overview-table td:nth-child(2){{text-align:left}}
.overview-table tr:last-child td{{border-bottom:none}}
.overview-row{{cursor:pointer;transition:background .1s}}
.overview-row:hover td{{background:rgba(88,166,255,.06)}}
.overview-row.active td{{background:rgba(31,111,235,.1)}}
.strat-name{{font-weight:600;font-size:.88rem}}
.sub{{font-size:.75rem;color:#7d8590}}

/* ── 面板 ── */
.tab-panel{{display:none}}
.tab-panel.active{{display:block}}
.panel-header{{display:flex;align-items:center;gap:12px;margin-bottom:20px;flex-wrap:wrap}}
.panel-title{{font-size:1.3rem;font-weight:700}}
.panel-period{{font-size:.78rem;color:#7d8590;margin-left:auto}}
.section-title{{font-size:.9rem;font-weight:700;color:#58a6ff;margin:24px 0 12px;display:flex;align-items:center;gap:8px;border-left:3px solid #58a6ff;padding-left:10px}}
.trade-count{{font-size:.75rem;color:#7d8590;font-weight:400}}

/* ── 指标卡 ── */
.metrics-row{{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:4px}}
.mcard{{background:#161b22;border:1px solid #21262d;border-radius:8px;padding:12px 16px;min-width:110px;flex:1}}
.mval{{font-size:1.2rem;font-weight:700;margin-bottom:4px}}
.mlbl{{font-size:.72rem;color:#7d8590}}

/* ── 资产曲线 ── */
.chart-wrap{{background:#161b22;border:1px solid #21262d;border-radius:10px;padding:16px 20px;margin-bottom:4px}}

/* ── 交易表 ── */
.table-scroll{{overflow-x:auto;border-radius:10px;border:1px solid #21262d}}
.trade-table{{width:100%;border-collapse:collapse;font-size:.82rem}}
.trade-table th{{background:#1c2128;color:#7d8590;font-size:.74rem;font-weight:600;padding:9px 12px;text-align:right;white-space:nowrap;border-bottom:1px solid #21262d}}
.trade-table th:nth-child(1),.trade-table th:nth-child(2),.trade-table th:nth-child(3),.trade-table th:nth-child(4){{text-align:center}}
.trade-table td{{padding:8px 12px;text-align:right;border-bottom:1px solid #21262d}}
.trade-table td:nth-child(1),.trade-table td:nth-child(2),.trade-table td:nth-child(3),.trade-table td:nth-child(4){{text-align:center}}
.trade-table tr:last-child td{{border-bottom:none}}
.trade-table tr:hover td{{background:rgba(255,255,255,.025)}}
.win-mark{{color:#3fb950;font-weight:700;font-size:.8rem}}
.loss-mark{{color:#f85149;font-weight:700;font-size:.8rem}}
.hold-tag{{display:inline-block;background:rgba(88,166,255,.1);color:#58a6ff;border-radius:3px;padding:1px 5px;font-size:.7rem;margin-left:4px}}
.empty{{text-align:center;color:#484f58;padding:32px}}

/* ── 通用色 ── */
.c-green{{color:#3fb950}}.c-red{{color:#f85149}}.c-yellow{{color:#f0b429}}.c-gray{{color:#7d8590}}.c-blue{{color:#58a6ff}}
.mono{{font-variant-numeric:tabular-nums}}

/* ── 徽章 ── */
.badge-green{{background:rgba(63,185,80,.15);color:#3fb950;border:1px solid rgba(63,185,80,.3);padding:2px 9px;border-radius:20px;font-size:.73rem;font-weight:600;white-space:nowrap}}
.badge-blue {{background:rgba(88,166,255,.15);color:#58a6ff;border:1px solid rgba(88,166,255,.3);padding:2px 9px;border-radius:20px;font-size:.73rem;font-weight:600;white-space:nowrap}}
.badge-yellow{{background:rgba(240,180,41,.15);color:#f0b429;border:1px solid rgba(240,180,41,.3);padding:2px 9px;border-radius:20px;font-size:.73rem;font-weight:600;white-space:nowrap}}
.badge-red  {{background:rgba(248,81,73,.12);color:#f85149;border:1px solid rgba(248,81,73,.3);padding:2px 9px;border-radius:20px;font-size:.73rem;font-weight:600;white-space:nowrap}}
</style>
</head>
<body>

<div class="topbar">
  <h1>量化策略回测分析报告</h1>
  <span class="dot">·</span>
  <span class="meta">标的：贵州茅台 {SYMBOL}</span>
  <span class="dot">·</span>
  <span class="meta">区间：{START_DATE} → {END_DATE}</span>
  <span class="dot">·</span>
  <span class="meta">初始资金：¥100万</span>
  <span class="dot">·</span>
  <span class="meta">共 {len(all_data)} 个策略</span>
</div>

<div class="layout">

  <!-- 左侧 Tab 按钮 -->
  <div class="sidebar">
    <div style="font-size:.7rem;color:#484f58;padding:4px 6px 8px;border-bottom:1px solid #21262d;margin-bottom:4px">策略</div>
    {tab_labels}
  </div>

  <!-- 右侧内容 -->
  <div class="content">

    <!-- 总览对比表（常驻，始终显示） -->
    <div class="overview-wrap">
      <div class="overview-hd">策略总览对比 <span class="sub">· 点击行切换详情</span></div>
      <table class="overview-table">
        <thead>
          <tr>
            <th>策略</th><th>评级</th>
            <th>总收益率</th><th>期末资产</th>
            <th>夏普比率</th><th>胜率</th>
            <th>最大回撤</th><th>交易次数</th>
          </tr>
        </thead>
        <tbody>{overview_rows}</tbody>
      </table>
    </div>

    <!-- 各策略详情面板 -->
    {tab_panels}

  </div>
</div>

<script>
// ── 全局数据 ──
const EQ_DATA = {json.dumps(all_eq_json, ensure_ascii=False)};
const charts  = {{}};

function switchTab(key) {{
  // 激活 tab 按钮
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  const btn = document.getElementById('tab-btn-' + key);
  if (btn) btn.classList.add('active');

  // 激活总览行
  document.querySelectorAll('.overview-row').forEach(r => r.classList.remove('active'));
  const row = document.querySelector('.overview-row[data-key="' + key + '"]');
  if (row) row.classList.add('active');

  // 激活面板
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  const panel = document.getElementById('panel-' + key);
  if (panel) panel.classList.add('active');

  // 渲染图表（每个图表只初始化一次）
  renderChart(key);
}}

function renderChart(key) {{
  if (charts[key]) return;   // 已渲染过
  const canvas = document.getElementById('chart-' + key);
  if (!canvas) return;
  const pts   = EQ_DATA[key] || [];
  const labels = pts.map(p => p.x);
  const values = pts.map(p => p.y);
  const initCash = parseFloat(canvas.closest('.tab-panel').dataset.initCash) || 1000000;
  const color = values[values.length-1] >= initCash ? '#3fb950' : '#f85149';
  charts[key] = new Chart(canvas, {{
    type: 'line',
    data: {{
      labels,
      datasets: [{{
        data: values,
        borderColor: color,
        borderWidth: 2,
        backgroundColor: color.replace(')', ', 0.08)').replace('rgb', 'rgba'),
        fill: true,
        tension: 0.3,
        pointRadius: pts.length > 20 ? 0 : 4,
        pointHoverRadius: 5,
      }}]
    }},
    options: {{
      responsive: true,
      plugins: {{
        legend: {{ display: false }},
        tooltip: {{
          callbacks: {{
            label: ctx => '¥' + ctx.parsed.y.toLocaleString('zh-CN', {{maximumFractionDigits:0}})
          }}
        }}
      }},
      scales: {{
        x: {{ ticks: {{ color:'#7d8590', maxTicksLimit:8 }}, grid: {{ color:'#21262d' }} }},
        y: {{ ticks: {{ color:'#7d8590', callback: v => '¥'+(v/10000).toFixed(0)+'w' }}, grid: {{ color:'#21262d' }} }}
      }}
    }}
  }});
}}

// 初始化：激活第一个
document.addEventListener('DOMContentLoaded', () => {{
  const first = document.querySelector('.tab-btn');
  if (first) {{
    const key = first.id.replace('tab-btn-', '');
    switchTab(key);
  }}
}});
</script>
</body>
</html>"""

out = "/Users/fengwei/quant-trader/strategy_report.html"
with open(out, "w", encoding="utf-8") as f:
    f.write(html)

print(f"生成完成: {out}  ({len(html):,} 字节)")
