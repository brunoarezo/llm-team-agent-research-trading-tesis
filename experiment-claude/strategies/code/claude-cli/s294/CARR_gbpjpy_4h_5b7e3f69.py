import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_larga": (100, 300, "int"),
    "sma_corta": (10, 40, "int"),
    "atr_n": (7, 28, "int"),
    "vol_max": (1.1, 2.5, "float"),
    "hold_max": (10, 60, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, sma_larga, sma_corta, atr_n, vol_max, hold_max):
    close = df["close"]

    sma_larga_s = close.rolling(sma_larga, min_periods=sma_larga).mean()
    sma_corta_s = close.rolling(sma_corta, min_periods=sma_corta).mean()

    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_median = atr.rolling(100, min_periods=100).median()

    regime_up = close > sma_larga_s
    pullback = close < sma_corta_s
    pullback_recent = (
        pullback
        | pullback.shift(1).fillna(False)
        | pullback.shift(2).fillna(False)
    )
    vol_ok = atr < (vol_max * atr_median)

    out = pd.DataFrame(index=df.index)
    out["sma_larga"] = sma_larga_s
    out["sma_corta"] = sma_corta_s
    out["atr"] = atr
    out["atr_median"] = atr_median
    out["regime_up"] = regime_up
    out["pullback_recent"] = pullback_recent
    out["vol_ok"] = vol_ok
    return out


def generate_signals(df, sma_larga, sma_corta, atr_n, vol_max, hold_max):
    ind = indicators(df, sma_larga, sma_corta, atr_n, vol_max, hold_max)
    close = df["close"]

    entries_raw = ind["regime_up"] & ind["pullback_recent"] & ind["vol_ok"]
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0

    close_arr = close.values
    sma_corta_arr = ind["sma_corta"].values
    sma_larga_arr = ind["sma_larga"].values
    atr_arr = ind["atr"].values
    entries_raw_arr = entries_raw.values

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_raw_arr[i]:
                in_position = True
                entry_price = close_arr[i]
                entry_atr = atr_arr[i]
                bars_in_trade = 0
                entries_out[i] = True
        else:
            bars_in_trade += 1
            price = close_arr[i]
            sc = sma_corta_arr[i]
            sl = sma_larga_arr[i]

            profit_target_hit = (
                not np.isnan(sc)
                and not np.isnan(entry_atr)
                and price > sc
                and (price - entry_price) >= entry_atr
            )
            regime_stop = not np.isnan(sl) and price < sl
            time_stop = bars_in_trade >= hold_max

            if profit_target_hit or regime_stop or time_stop:
                exits_out[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits