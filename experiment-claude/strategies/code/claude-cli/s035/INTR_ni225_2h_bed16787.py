import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "umbral_ret": (0.3, 3.0, "float"),
    "hold_bars": (2, 12, "int"),
    "tp_mult": (0.3, 3.0, "float"),
    "us_bars": (2, 6, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            (df["high"] - df["low"]),
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, atr_n, umbral_ret, hold_bars, tp_mult, us_bars):
    close = df["close"]
    atr = _atr(df, atr_n)

    # Retorno acumulado del bloque de barras de la sesión americana ya
    # cerrada (las us_bars barras previas a la barra actual), expresado
    # sin usar información de la barra actual ni futura.
    close_prev = close.shift(1)
    close_prev_block = close.shift(1 + us_bars)
    ret_us = (close_prev - close_prev_block) / close_prev_block

    ret_us_norm = ret_us / (atr.shift(1) / close_prev)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret_us"] = ret_us
    out["ret_us_norm"] = ret_us_norm
    out["umbral_ref"] = -umbral_ret
    return out


def generate_signals(df, atr_n, umbral_ret, hold_bars, tp_mult, us_bars):
    ind = indicators(df, atr_n, umbral_ret, hold_bars, tp_mult, us_bars)
    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    ret_norm = ind["ret_us_norm"].to_numpy()
    atr_vals = ind["atr"].to_numpy()
    close_vals = close.to_numpy()

    valid = ~np.isnan(ret_norm) & ~np.isnan(atr_vals)
    entry_signal = valid & (ret_norm < -umbral_ret)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_ref_price = np.nan
    tp_price = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_tp = close_vals[i] > tp_price
            hit_hold = bars_held >= hold_bars
            if hit_tp or hit_hold:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
            continue

        if entry_signal[i]:
            entries_arr[i] = True
            in_position = True
            entry_idx = i
            entry_ref_price = close_vals[i - 1] if i - 1 >= 0 else close_vals[i]
            tp_price = entry_ref_price + tp_mult * atr_vals[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits