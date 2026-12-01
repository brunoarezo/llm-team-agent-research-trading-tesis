import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "lookback": (40, 200, "int"),
    "compress_pct": (5.0, 30.0, "float"),
    "ma_long": (30, 150, "int"),
    "exp_mult": (1.2, 3.5, "float"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, atr_n, lookback, compress_pct, ma_long, exp_mult):
    atr = _atr(df, atr_n)

    # percentil rolling del ATR actual dentro de la ventana lookback,
    # usando solo datos hasta la barra actual (sin mirar al futuro)
    def _rolling_rank(s):
        if np.isnan(s[-1]):
            return np.nan
        valid = s[~np.isnan(s)]
        if len(valid) == 0:
            return np.nan
        return (valid <= s[-1]).sum() / len(valid) * 100.0

    atr_percentile = atr.rolling(lookback, min_periods=max(5, atr_n)).apply(
        _rolling_rank, raw=True
    )

    sma_long = df["close"].rolling(ma_long, min_periods=ma_long).mean()

    bar_range = df["high"] - df["low"]

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_percentile"] = atr_percentile
    out["sma_long"] = sma_long
    out["bar_range"] = bar_range
    out["bullish_regime"] = df["close"] > sma_long
    out["compressed"] = atr_percentile <= compress_pct
    return out


def generate_signals(df, atr_n, lookback, compress_pct, ma_long, exp_mult):
    ind = indicators(df, atr_n, lookback, compress_pct, ma_long, exp_mult)

    entries = (ind["compressed"] & ind["bullish_regime"]).fillna(False)

    atr = ind["atr"]
    bar_range = ind["bar_range"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    entry_atr = np.nan
    bars_in_pos = 0
    hold_max = max(int(round(lookback / 4)), atr_n * 2)

    entries_arr = entries.to_numpy()
    range_arr = bar_range.to_numpy()
    atr_arr = atr.to_numpy()

    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            expanded = (
                not np.isnan(entry_atr)
                and not np.isnan(range_arr[i])
                and range_arr[i] > exp_mult * entry_atr
            )
            timed_out = bars_in_pos >= hold_max
            if expanded or timed_out:
                exits.iloc[i] = True
                in_pos = False
                entry_atr = np.nan
                bars_in_pos = 0
        else:
            if entries_arr[i]:
                in_pos = True
                entry_atr = atr_arr[i]
                bars_in_pos = 0

    return entries, exits