"""验证纯CSS radio-tab版本"""
import urllib.request, re

url = "http://localhost:8765/strategy_analysis.html"
with urllib.request.urlopen(url, timeout=5) as resp:
    html = resp.read().decode("utf-8")

print(f"[OK] 大小: {len(html)} 字节")

checks = [
    ("radio input dual_ma",      'id="tab-dual_ma"'),
    ("radio checked 默认",        'name="trade-tabs" checked'),
    ("label for dual_ma",        'for="tab-dual_ma"'),
    ("label for atr_turtle",     'for="tab-atr_turtle"'),
    ("panel-dual_ma",            'id="panel-dual_ma"'),
    ("panel-atr_turtle",         'id="panel-atr_turtle"'),
    ("CSS :checked selector",    ':checked ~ .tab-panels'),
    ("tab-panels wrapper",       'class="tab-panels"'),
    ("display:none panel",       '.tab-panels .trade-panel { display: none; }'),
    ("display:block on checked", ':checked ~ .tab-panels #panel-dual_ma { display:block; }'),
    ("买入价表头",                '买入价(元)'),
    ("无JS依赖",                  'DOMContentLoaded'),  # 应该不存在
]

for label, needle in checks:
    found = needle in html
    if label == "无JS依赖":
        print(f"  {'✓' if not found else '✗'} {label}: {'已移除' if not found else '还有JS！'}")
    else:
        print(f"  {'✓' if found else '✗'} {label}")

radios = re.findall(r'id="tab-(\w+)"', html)
labels = re.findall(r'for="tab-(\w+)"', html)
panels = re.findall(r'id="panel-(\w+)"', html)
css_sel= re.findall(r'#tab-(\w+):checked ~ \.tab-panels #panel-\1', html)

print(f"\n  radios ({len(radios)}): {radios}")
print(f"  labels ({len(labels)}): {labels}")
print(f"  panels ({len(panels)}): {panels}")
print(f"  css-selectors ({len(css_sel)}): {css_sel}")

# 验证radio/label/panel/css 四组完全一致
ok = (set(radios)==set(labels)==set(panels)==set(css_sel)==set(["dual_ma","rsi","macd","bollinger","momentum","boll_rsi","atr_turtle"]))
print(f"\n  {'✓ 四组完全匹配，结构正确' if ok else '✗ 四组不匹配，有问题'}")
