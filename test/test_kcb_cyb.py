#!/usr/bin/env python3
"""
测试科创板和创业板数据接入功能
"""
import sys
sys.path.append('.')

from data_fetcher import DataFetcher
from stock_search import search_stocks

def test_kcb_cyb_stocks():
    """测试科创板（688开头）和创业板（300开头）股票"""
    
    print("=== 测试科创板（688开头）和创业板（300开头）数据接入 ===\n")
    
    # 测试搜索功能
    print("1. 搜索科创板股票:")
    kcb_results = search_stocks("688", "cn", 5)
    for stock in kcb_results:
        print(f"   {stock['code']} - {stock['name']}")
    
    print("\n2. 搜索创业板股票:")
    cyb_results = search_stocks("300", "cn", 5)
    for stock in cyb_results:
        print(f"   {stock['code']} - {stock['name']}")
    
    print("\n3. 测试科创板数据获取（688041 海光信息）:")
    try:
        df_kcb = DataFetcher.get_cn_stock("688041", "2024-01-01", "2024-06-30")
        if not df_kcb.empty:
            print(f"   ✅ 成功获取 {len(df_kcb)} 条数据")
            print(f"   最新3条数据:")
            print(df_kcb.tail(3))
        else:
            print("   ❌ 未获取到数据")
    except Exception as e:
        print(f"   ❌ 获取失败: {e}")
    
    print("\n4. 测试创业板数据获取（300014 亿纬锂能）:")
    try:
        df_cyb = DataFetcher.get_cn_stock("300014", "2024-01-01", "2024-06-30")
        if not df_cyb.empty:
            print(f"   ✅ 成功获取 {len(df_cyb)} 条数据")
            print(f"   最新3条数据:")
            print(df_cyb.tail(3))
        else:
            print("   ❌ 未获取到数据")
    except Exception as e:
        print(f"   ❌ 获取失败: {e}")
    
    print("\n5. 测试拼音搜索科创板股票:")
    kcb_pinyin = search_stocks("hgyx", "cn", 3)  # 海光信息首字母
    for stock in kcb_pinyin:
        print(f"   {stock['code']} - {stock['name']}")
    
    print("\n6. 测试拼音搜索创业板股票:")
    cyb_pinyin = search_stocks("ywln", "cn", 3)  # 亿纬锂能首字母
    for stock in cyb_pinyin:
        print(f"   {stock['code']} - {stock['name']}")

if __name__ == "__main__":
    test_kcb_cyb_stocks()