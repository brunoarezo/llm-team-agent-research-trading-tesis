import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_corto": (3, 10, "int"),
    "n_largo": (30, 120, "int"),
    "pct": (10.0, 40.0, "float"),
    "streak": (2, 8, "int"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, n_corto, n_largo, pct, streak, hold_bars):
    volume = df["volume"]
    close = df["close"]

    act = volume.rolling(n_corto).mean()

    threshold = volume.rolling(n_largo).quantile(pct / 100.0)

    below_thr = (act < threshold).astype(int)
    consec_below = below_thr.groupby((below_thr != below_thr.shift()).cumsum()).cumsum()
    consec_below = consec_below.where(below_thr == 1, 0)

    ma_corto = close.rolling(n_corto).mean()
    ma_largo = close.rolling(n_largo).mean()

    out = pd.DataFrame(index=df.index)
    out["act"] = act
    out["threshold"] = threshold
    out["consec_below"] = consec_below
    out["ma_corto"] = ma_corto
    out["ma_largo"] = ma_largo
    out["close"] = close
    return out


def generate_signals(df, n_corto, n_largo, pct, streak, hold_bars):
    ind = indicators(df, n_corto, n_largo, pct, streak, hold_bars)

    consec_below = ind["consec_below"]
    close = ind["close"]
    ma_corto = ind["ma_corto"]
    ma_largo = ind["ma_largo"]

    contraccion_sostenida = consec_below >= streak
    inventario_vendedor = close < ma_corto

    entry_signal = (contraccion_sostenida & inventario_vendedor).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entry_vals = entry_signal.values
    close_vals = close.values
    ma_largo_vals = ma_largo.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            reversion = (not np.isnan(ma_largo_vals[i])) and (close_vals[i] > ma_largo_vals[i])
            time_exit = bars_in_trade >= hold_bars
            if reversion or time_exit:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits