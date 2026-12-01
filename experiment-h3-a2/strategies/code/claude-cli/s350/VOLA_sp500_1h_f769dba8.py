import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "rank_win": (30, 150, "int"),
    "regime_len": (50, 300, "int"),
    "stop_atr": (1.0, 4.0, "float"),
    "hold_bars": (5, 80, "int"),
}


def _atr(df, atr_len):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_len).mean()


def indicators(df, atr_len, rank_win, regime_len, stop_atr, hold_bars):
    atr = _atr(df, atr_len)
    rv = atr / df["close"]
    rv_quantile90 = rv.rolling(rank_win).quantile(0.90)
    sma20 = df["close"].rolling(20).mean()
    sma_regime = df["close"].rolling(regime_len).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["rv"] = rv
    out["rv_quantile90"] = rv_quantile90
    out["sma20"] = sma20
    out["sma_regime"] = sma_regime
    out["atr_contracting"] = atr < atr.shift(1)
    out["rv_spike_prev"] = rv.shift(1) >= rv_quantile90.shift(1)
    return out


def generate_signals(df, atr_len, rank_win, regime_len, stop_atr, hold_bars):
    atr = _atr(df, atr_len)
    rv = atr / df["close"]
    rv_quantile90 = rv.rolling(rank_win).quantile(0.90)
    sma20 = df["close"].rolling(20).mean()
    sma_regime = df["close"].rolling(regime_len).mean()

    spike_occurred = rv.shift(1) >= rv_quantile90.shift(1)
    contracting = atr < atr.shift(1)
    below_sma20 = df["close"] < sma20
    above_regime = df["close"] > sma_regime

    entries = (spike_occurred & contracting & below_sma20 & above_regime).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    close_arr = df["close"].to_numpy()
    sma20_arr = sma20.to_numpy()
    atr_arr = atr.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            stop_price = entry_price - stop_atr * entry_atr
            cond_normalized = close_arr[i] > sma20_arr[i]
            cond_stop = close_arr[i] < stop_price
            cond_time = bars_in_trade >= hold_bars

            if cond_normalized or cond_stop or cond_time:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_price = close_arr[i]
            entry_atr = atr_arr[i]
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits