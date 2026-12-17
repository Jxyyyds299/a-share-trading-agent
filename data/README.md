# 数据目录

本目录的 CSV 来自 CUFEL-Q Star Agent 平台研究通道，属于课程受限数据，不随仓库公开，因此这里没有数据文件。

需要本地复现回测时，请通过平台研究通道拉取数据并放入本目录，文件名与 `backtest_full.py` 的读取规则保持一致：

- `bars_*.csv`：日线行情（symbol, trading_date, close）
- `factor_*.csv`：复权因子（symbol, trading_date, adjustment_factor）
- `securities.csv`：证券基本信息（symbol, exchange, name, listing_start_date, listing_end_date）
