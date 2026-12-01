import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (8, 30, "int"),      # periodo del ATR (barras)
    "k": (1.1, 3.0, "float"), # multiplicador de expansion de rango sobre ATR
    "m": (0.3, 3.0, "float"), # multiplicador de desviaciones tipicas del retorno de 2 barras
    "h": (5, 40, "int"),      # tope de barras en la operacion (salida por tiempo)
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, n, k, m, h):
    tr = _true_range(df)
    atr = tr.rolling(n, min_periods=n).mean()

    bar_range = df["high"] - df["low"]
    range_pos = (df["close"] - df["low"]) / bar_range.replace(0, np.nan)

    ret = df["close"].pct_change()
    cum_ret2 = df["close"].pct_change(periods=2)
    std50 = ret.rolling(50, min_periods=50).std()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["range_pos"] = range_pos
    out["cum_ret2"] = cum_ret2
    out["std50"] = std50
    out["tr_expansion_ratio"] = tr / atr
    out["ret_zscore"] = cum_ret2 / std50
    out["entry_threshold_atr"] = k * atr
    out["entry_threshold_ret"] = -m * std50
    return out


def generate_signals(df, n, k, m, h):
    ind = indicators(df, n, k, m, h)

    lower_third = ind["range_pos"] <= (1.0 / 3.0)
    tr_expansion = ind["tr"] > (k * ind["atr"])
    ret_extended = ind["cum_ret2"] < (-m * ind["std50"])

    entry_cond = (lower_third & tr_expansion & ret_extended).fillna(False).to_numpy()

    close = df["close"].to_numpy(dtype=float)
    tr_arr = ind["tr"].to_numpy(dtype=float)
    atr_arr = ind["atr"].to_numpy(dtype=float)

    n_bars = len(df)
    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    in_pos = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_held = 0

    for i in range(n_bars):
        if not in_pos:
            if entry_cond[i]:
                entries[i] = True
                in_pos = True
                entry_price = close[i]
                entry_atr = atr_arr[i]
                bars_held = 0
        else:
            bars_held += 1
            exit_now = False

            if not np.isnan(atr_arr[i]) and not np.isnan(tr_arr[i]) and tr_arr[i] < atr_arr[i]:
                exit_now = True

            if not np.isnan(entry_atr) and close[i] > entry_price + 0.5 * entry_atr:
                exit_now = True

            if bars_held >= h:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_pos = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s