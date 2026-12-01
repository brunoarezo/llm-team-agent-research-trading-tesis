import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (20, 120, "int"),
    "r": (2, 10, "int"),
    "p_bajo": (0.05, 0.35, "float"),
    "vol_k": (0.8, 2.5, "float"),
    "hold_bars": (2, 15, "int"),
}

STOP_K = 1.5


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n, r, p_bajo, vol_k, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    tr = _true_range(df)

    # Min/max de las ultimas n barras cerradas, excluyendo la actual
    min_n = low.rolling(n).min().shift(1)
    max_n = high.rolling(n).max().shift(1)
    rango_n = (max_n - min_n).replace(0, np.nan)

    pos = (close - min_n) / rango_n

    # Retorno acumulado de las ultimas r barras (incluye la actual, ya cerrada)
    ret_r = close.pct_change(r)

    # ATR de n barras (excluyendo la actual, para no mezclar con la barra de señal)
    atr_n = tr.rolling(n).mean().shift(1)

    # Rango verdadero medio de las ultimas r barras (incluye la actual)
    tr_mean_r = tr.rolling(r).mean()

    vol_ratio = tr_mean_r / atr_n.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["pos"] = pos
    out["min_n"] = min_n
    out["max_n"] = max_n
    out["ret_r"] = ret_r
    out["atr_n"] = atr_n
    out["tr_mean_r"] = tr_mean_r
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, n, r, p_bajo, vol_k, hold_bars):
    ind = indicators(df, n, r, p_bajo, vol_k, hold_bars)

    pos = ind["pos"]
    ret_r = ind["ret_r"]
    vol_ratio = ind["vol_ratio"]
    min_n = ind["min_n"]
    atr_n = ind["atr_n"]

    cond_pos = pos < p_bajo
    cond_flujo = ret_r < 0
    cond_vol = vol_ratio > vol_k

    entry_signal = (cond_pos & cond_flujo & cond_vol).fillna(False)

    n_rows = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    min_n_vals = min_n.values
    atr_n_vals = atr_n.values
    entry_signal_vals = entry_signal.values

    in_position = False
    entry_idx = -1
    stop_level = np.nan

    for i in range(n_rows):
        if in_position:
            bars_held = i - entry_idx
            stop_hit = (
                not np.isnan(stop_level) and close[i] < stop_level
            )
            time_exit = bars_held >= hold_bars
            if stop_hit or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                stop_level = np.nan
                continue

        if not in_position and entry_signal_vals[i]:
            if not np.isnan(min_n_vals[i]) and not np.isnan(atr_n_vals[i]):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                stop_level = min_n_vals[i] - STOP_K * atr_n_vals[i]

    return entries, exits