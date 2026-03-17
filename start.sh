#!/bin/bash
# 量化交易系统一键启动脚本

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo ""
echo "╔══════════════════════════════════════╗"
echo "║       量化交易系统 启动脚本          ║"
echo "╚══════════════════════════════════════╝"
echo ""

# 1. 激活虚拟环境
if [ ! -d "venv" ]; then
  echo "📦 创建虚拟环境..."
  python3 -m venv venv
fi

echo "🔌 激活虚拟环境..."
source venv/bin/activate

# 2. 安装依赖
echo "📥 检查/安装依赖..."
pip install -q --upgrade pip
pip install -q -r requirements.txt

echo ""
echo "✅ 依赖安装完成！"
echo ""

# 3. 创建数据目录
mkdir -p data

# 4. 创建 .env 文件（如果不存在）
if [ ! -f ".env" ]; then
  echo "# 可选：填入 Tushare Token 以获取更丰富的A股数据" > .env
  echo "# TUSHARE_TOKEN=your_token_here" >> .env
  echo "📝 已创建 .env 配置文件"
fi

# 5. 启动服务
echo "🚀 启动量化交易服务..."
echo "👉 访问地址: http://127.0.0.1:5000"
echo "👉 按 Ctrl+C 停止服务"
echo ""

python3 app.py
