import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (5, 60, "int"),
    "entry_k": (0.5, 3.5, "float"),
    "pct_window": (20, 200, "int"),
    "squeeze_pct": (0.05, 0.5, "float"),
    "hold_max": (5, 150, "int"),
}


def _rolling_pct_rank(arr):
    # Percentil (0-1) del último valor de la ventana respecto a la propia
    # ventana (trailing, sin usar datos futuros).
    last = arr[-1]
    if np.isnan(last):
        return np.nan
    valid = arr[~np.isnan(arr)]
    if len(valid) == 0:
        return np.nan
    return (valid <= last).sum() / len(valid)


def indicators(df, ma_n, entry_k, pct_window, squeeze_pct, hold_max):
    close = df["close"]

    ma = close.rolling(ma_n, min_periods=ma_n).mean()
    sd = close.rolling(ma_n, min_periods=ma_n).std()

    ancho_banda = (2.0 * sd) / ma.replace(0.0, np.nan)

    banda_pct = ancho_banda.rolling(pct_window, min_periods=pct_window).apply(
        _rolling_pct_rank, raw=True
    )

    banda_pct_prev = banda_pct.shift(1)

    banda_inf_entrada = ma - entry_k * sd
    banda_inf_stop = ma - 2.0 * entry_k * sd

    out = pd.DataFrame(index=df.index)
    out["ma_n"] = ma
    out["sd_n"] = sd
    out["ancho_banda"] = ancho_banda
    out["banda_pct"] = banda_pct
    out["banda_pct_prev"] = banda_pct_prev
    out["banda_inf_entrada"] = banda_inf_entrada
    out["banda_inf_stop"] = banda_inf_stop
    return out


def generate_signals(df, ma_n, entry_k, pct_window, squeeze_pct, hold_max):
    ind = indicators(df, ma_n, entry_k, pct_window, squeeze_pct, hold_max)

    close = df["close"]
    open_ = df["open"]

    ma = ind["ma_n"]
    sd = ind["sd_n"]
    banda_pct_prev = ind["banda_pct_prev"]
    banda_inf_entrada = ind["banda_inf_entrada"]
    banda_inf_stop = ind["banda_inf_stop"]

    extension_baja = close < banda_inf_entrada
    regimen_comprimido_previo = banda_pct_prev < squeeze_pct
    giro_confirmado = close > open_

    raw_entries = (extension_baja & regimen_comprimido_previo & giro_confirmado).fillna(False)

    n = len(df)
    close_vals = close.to_numpy()
    ma_vals = ma.to_numpy()
    banda_inf_stop_vals = banda_inf_stop.to_numpy()
    raw_entries_vals = raw_entries.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1

            ma_i = ma_vals[i]
            stop_i = banda_inf_stop_vals[i]
            c_i = close_vals[i]

            mean_revert = (not np.isnan(ma_i)) and (c_i >= ma_i)
            stop_doble = (not np.isnan(stop_i)) and (c_i < stop_i)
            tiempo_max = bars_in_trade >= hold_max

            if mean_revert or stop_doble or tiempo_max:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
                continue

        if (not in_position) and raw_entries_vals[i]:
            entries[i] = True
            in_position = True
            bars_in_trade = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s