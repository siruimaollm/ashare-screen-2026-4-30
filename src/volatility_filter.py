"""
Layer 1 — 波动率 + 流动性过滤（重构版）

设计目标：筛出「之前剧烈波动上涨，近期经历横盘整理回调」的股票。

过滤条件 (全部 AND)：
  0. 收盘价 ≥ min_close              (剔除暴雷/面值退市风险股)
  1. 5日均成交额 ≥ min_avg_amount    (流动性硬门槛)
  2. 30日最大振幅 ≥ 15%              (近期曾有弹性)
  3. ATR% 近5日最大值 > 90日均值×1.2  (活跃度验证)
  4. BB带宽近期收窄                  (整理/压缩中)
       - 近20日BB带宽峰值 > 90日均值（曾扩张）
       - 当前BB带宽 < 近20日峰值×0.75（正在收窄）
"""
import pandas as pd


def passes_volatility(df: pd.DataFrame,
                      amp30_min: float = 0.15,
                      atr_pct_ratio: float = 1.2,
                      bb_width_quantile: float = 0.65,   # 保留参数名兼容旧接口
                      lookback: int = 90,
                      min_close: float = 3.0,
                      min_avg_amount: float = 5e7) -> bool:
    """
    Check whether the LAST row of df passes all gates.
    df must already have indicator columns appended by add_all_indicators().
    """
    if len(df) < 30:
        return False

    last = df.iloc[-1]

    # 0. 价格门槛
    close = last.get("close")
    if pd.isna(close) or close < min_close:
        return False

    # 1. 流动性门槛
    amt_ma5 = last.get("amount_ma5")
    if pd.isna(amt_ma5) or amt_ma5 < min_avg_amount:
        return False

    # 2. 30日振幅 ≥ amp30_min（默认15%）
    amp30 = last.get("amp30")
    if pd.isna(amp30) or amp30 < amp30_min:
        return False

    # 3. ATR曾扩张：近5日ATR%最大值 > 90日均值 × ratio
    atr_max5 = last.get("atr_pct_max5")
    atr_ma = last.get("atr_pct_ma90")
    if pd.isna(atr_max5) or pd.isna(atr_ma) or atr_ma <= 0:
        return False
    if atr_max5 <= atr_ma * atr_pct_ratio:
        return False

    # 4. BB带宽近期收窄（整理形态）
    if "bb_width" not in df.columns:
        return False
    bw = df["bb_width"].dropna()
    if len(bw) < 20:
        return False

    bw_now = float(bw.iloc[-1])
    bw_max20 = float(bw.iloc[-20:].max())
    bw_mean90 = float(bw.iloc[-lookback:].mean()) if len(bw) >= lookback else float(bw.mean())

    if bw_max20 <= 0 or bw_mean90 <= 0:
        return False

    # 带宽近20日峰值须高于90日均值（曾经历扩张）
    was_expanded = bw_max20 > bw_mean90 * 1.05
    # 当前带宽须低于近20日峰值的75%（正在收窄）
    is_narrowing = bw_now < bw_max20 * 0.75

    if not (was_expanded and is_narrowing):
        return False

    return True


def filter_universe(stock_data: dict,
                    amp30_min: float = 0.15,
                    atr_pct_ratio: float = 1.2,
                    bb_width_quantile: float = 0.65,
                    lookback: int = 90,
                    min_close: float = 3.0,
                    min_avg_amount: float = 5e7) -> list:
    """Returns list of codes that pass volatility gate."""
    passed = []
    for code, df in stock_data.items():
        if passes_volatility(df, amp30_min, atr_pct_ratio, bb_width_quantile,
                             lookback, min_close, min_avg_amount):
            passed.append(code)
    return passed
