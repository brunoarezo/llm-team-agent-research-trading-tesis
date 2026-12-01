import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 150, "int"),
    "vol_window": (10, 60, "int"),
    "vol_ratio": (0.5, 2.0, "float"),
    "hold_max": (8, 120, "int"),
}


def indicators(df, lookback, vol_window, vol_ratio, hold_max):
    close = df["close"]

    # retorno acumulado de 'lookback' barras, calculado sobre barras cerradas
    cum_return = close.pct_change(lookback)

    # retornos de 1 barra
    ret1 = close.pct_change(1)

    # desviación típica móvil de las últimas vol_window barras (volatilidad corta)
    vol_short = ret1.rolling(vol_window).std()

    # mediana móvil de esa volatilidad corta sobre una ventana larga (4x)
    vol_long_median = vol_short.rolling(4 * vol_window).median()

    # umbral de volatilidad: la vol corta debe estar por debajo de este nivel
    vol_threshold = vol_long_median * vol_ratio

    out = pd.DataFrame(index=df.index)
    out["cum_return"] = cum_return
    out["vol_short"] = vol_short
    out["vol_long_median"] = vol_long_median
    out["vol_threshold"] = vol_threshold
    return out


def generate_signals(df, lookback, vol_window, vol_ratio, hold_max):
    ind = indicators(df, lookback, vol_window, vol_ratio, hold_max)

    cum_return = ind["cum_return"]
    vol_short = ind["vol_short"]
    vol_threshold = ind["vol_threshold"]

    valid = cum_return.notna() & vol_short.notna() & vol_threshold.notna()

    entry_cond = valid & (cum_return > 0) & (vol_short < vol_threshold)
    exit_cond_signal = valid & (cum_return < 0)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entry_arr = entry_cond.to_numpy()
    exit_sig_arr = exit_cond_signal.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_sig_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits