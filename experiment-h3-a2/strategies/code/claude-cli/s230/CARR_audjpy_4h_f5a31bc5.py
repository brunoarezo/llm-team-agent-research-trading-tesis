import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_sma": (20, 100, "int"),        # media de medio plazo sobre el cierre
    "vol_n": (5, 40, "int"),          # ventana corta de volatilidad realizada
    "vol_mult": (0.4, 1.6, "float"),  # multiplicador sobre la mediana de volatilidad
    "vol_ref_n": (200, 800, "int"),   # ventana de referencia para la mediana de vol
    "hold_bars": (5, 60, "int"),      # barras de permanencia máxima en la posición
}


def indicators(df, n_sma, vol_n, vol_mult, vol_ref_n, hold_bars):
    close = df["close"]

    sma = close.rolling(n_sma, min_periods=n_sma).mean()
    ret = close.pct_change()
    vol = ret.rolling(vol_n, min_periods=vol_n).std()
    vol_median = vol.rolling(vol_ref_n, min_periods=vol_n).median()
    vol_threshold = vol_mult * vol_median

    out = pd.DataFrame(
        {
            "sma": sma,
            "ret": ret,
            "vol": vol,
            "vol_median": vol_median,
            "vol_threshold": vol_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_sma, vol_n, vol_mult, vol_ref_n, hold_bars):
    ind = indicators(df, n_sma, vol_n, vol_mult, vol_ref_n, hold_bars)
    close = df["close"]

    regime_up = (close > ind["sma"]).fillna(False)
    vol_ok = (ind["vol"] < ind["vol_threshold"]).fillna(False)
    condition = (regime_up & vol_ok)

    n = len(df)
    regime_arr = regime_up.to_numpy(copy=True)
    cond_arr = condition.to_numpy(copy=True)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if bars_held >= hold_bars or not regime_arr[i]:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if cond_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits