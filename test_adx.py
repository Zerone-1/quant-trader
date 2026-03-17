import sys; sys.path.insert(0, '.')
import backtrader as bt
from data_fetcher import DataFetcher
from backtrader.feeds import PandasData

fetcher = DataFetcher()
df = fetcher.get_cn_stock("600519", "2020-01-01", "2025-01-01")
data_feed = PandasData(dataname=df, open='open', high='high', low='low', close='close', volume='volume')

class DiagStrat(bt.Strategy):
    def __init__(self):
        self.fast = bt.indicators.EMA(self.data.close, period=10)
        self.slow = bt.indicators.EMA(self.data.close, period=30)
        self.cross = bt.indicators.CrossOver(self.fast, self.slow)
        self.adx  = bt.indicators.AverageDirectionalMovementIndex(self.data, period=14)
        self.buys = []

    def next(self):
        p = self.data.close[0]
        adx = self.adx[0]
        slow = self.slow[0]
        if not self.position:
            if self.cross > 0 and adx > 22 and p > slow:
                self.order_target_percent(target=0.95)
                self.buys.append((str(self.data.datetime.date()), p, adx))
        else:
            if self.cross < 0:
                self.order_target_percent(target=0.0)

    def stop(self):
        print(f"买入次数: {len(self.buys)}")
        for b in self.buys:
            print(f"  {b[0]} price={b[1]:.1f} adx={b[2]:.1f}")

cerebro = bt.Cerebro()
cerebro.adddata(data_feed)
cerebro.broker.setcash(1000000)
cerebro.addstrategy(DiagStrat)
cerebro.run()
print(f"Final: {cerebro.broker.getvalue():.0f}")
