import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (5, 40, "int"),
    "k_rango": (1.2, 3.5, "float"),
    "hold_bars": (2, 20, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, n_rango, k_rango, hold_bars, stop_atr):
    tr = _true_range(df)
    atr = tr.rolling(n_rango, min_periods=n_rango).mean()
    atr_prev = atr.shift(1)

    rango_barra = df["high"] - df["low"]
    rango_barra_safe = rango_barra.replace(0, np.nan)
    pos_cierre = (df["close"] - df["low"]) / rango_barra_safe

    panico = (rango_barra > k_rango * atr_prev) & (pos_cierre < 0.25)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["rango_barra"] = rango_barra
    out["pos_cierre"] = pos_cierre
    out["panico"] = panico.astype(float)
    return out


def generate_signals(df, n_rango, k_rango, hold_bars, stop_atr):
    ind = indicators(df, n_rango, k_rango, hold_bars, stop_atr)
    panico = ind["panico"].fillna(0).astype(bool)
    atr_prev = ind["atr_prev"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    low = df["low"].values
    panico_arr = panico.values
    atr_prev_arr = atr_prev.values

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    stop_price = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_stop = low[i] < stop_price
            hit_time = bars_held >= hold_bars
            if hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                stop_price = np.nan
                continue

        if not in_position and panico_arr[i] and not np.isnan(atr_prev_arr[i]):
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_price = close[i]
            stop_price = entry_price - stop_atr * atr_prev_arr[i]

    return entries, exits