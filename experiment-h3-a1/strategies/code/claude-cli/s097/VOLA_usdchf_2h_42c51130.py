import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "comp_n": (5, 25, "int"),
    "pct_umbral": (10.0, 40.0, "float"),
    "trend_n": (20, 100, "int"),
    "tp_atr": (1.0, 4.0, "float"),
    "hold_max": (10, 60, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, comp_n, pct_umbral, trend_n, tp_atr, hold_max):
    tr = _true_range(df)
    atr_comp = tr.rolling(comp_n).mean()

    # percentil rolling (no futuro): para cada barra, posicion del atr_comp
    # actual dentro de la distribucion de las ultimas 250 barras (incluida la actual)
    window = 250
    pct_rank = atr_comp.rolling(window, min_periods=max(comp_n * 2, 20)).apply(
        lambda x: 100.0 * (np.searchsorted(np.sort(x), x[-1], side="right") - 1) / max(len(x) - 1, 1),
        raw=True,
    )

    trend_ma = df["close"].rolling(trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["atr_comp"] = atr_comp
    out["pct_rank"] = pct_rank
    out["trend_ma"] = trend_ma
    out["compression"] = (pct_rank < pct_umbral).astype(float)
    out["above_trend"] = (df["close"] > trend_ma).astype(float)
    return out


def generate_signals(df, comp_n, pct_umbral, trend_n, tp_atr, hold_max):
    ind = indicators(df, comp_n, pct_umbral, trend_n, tp_atr, hold_max)

    compression = ind["pct_rank"] < pct_umbral
    above_trend = df["close"] > ind["trend_ma"]

    entries = (compression & above_trend).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    atr_vals = ind["atr_comp"].values
    entries_arr = entries.values

    in_pos = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_pos = 0

    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            tp_price = entry_price + tp_atr * entry_atr
            sl_price = entry_price - 1.0 * entry_atr

            hit_tp = high[i] >= tp_price
            hit_sl = low[i] <= sl_price
            hit_time = bars_in_pos >= hold_max

            if hit_tp or hit_sl or hit_time:
                exits.iloc[i] = True
                in_pos = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_pos = 0
                continue

        if not in_pos and entries_arr[i]:
            if not np.isnan(atr_vals[i]) and atr_vals[i] > 0:
                in_pos = True
                entry_price = close[i]
                entry_atr = atr_vals[i]
                bars_in_pos = 0
            else:
                entries_arr[i] = False

    entries = pd.Series(entries_arr, index=df.index)
    return entries, exits