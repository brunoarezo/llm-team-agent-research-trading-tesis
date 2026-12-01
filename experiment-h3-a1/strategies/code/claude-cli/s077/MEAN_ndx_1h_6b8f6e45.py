import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (50, 200, "int"),
    "n_largo": (300, 800, "int"),
    "z_in": (1.2, 3.0, "float"),
    "z_out": (-0.5, 0.5, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, n, n_largo, z_in, z_out, hold_max):
    close = df["close"]
    open_ = df["open"]

    ma = close.rolling(window=n, min_periods=n).mean()
    sd = close.rolling(window=n, min_periods=n).std(ddof=0)
    z = (close - ma) / sd.replace(0.0, np.nan)

    ma_larga = close.rolling(window=n_largo, min_periods=n_largo).mean()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["z"] = z
    out["ma_larga"] = ma_larga
    out["tendencia_alcista"] = close > ma_larga
    out["vela_alcista"] = close > open_
    return out


def generate_signals(df, n, n_largo, z_in, z_out, hold_max):
    ind = indicators(df, n, n_largo, z_in, z_out, hold_max)
    z = ind["z"]
    tendencia_alcista = ind["tendencia_alcista"]
    vela_alcista = ind["vela_alcista"]
    close = df["close"]
    ma_larga = ind["ma_larga"]

    valid = z.notna() & ma_larga.notna()

    raw_entry = valid & tendencia_alcista & (z < -z_in) & vela_alcista

    n_bars = len(df)
    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    in_position = False
    bars_in_trade = 0

    z_vals = z.to_numpy()
    ma_larga_valid = ma_larga.notna().to_numpy()
    close_vals = close.to_numpy()
    ma_larga_vals = ma_larga.to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    for i in range(n_bars):
        if in_position:
            bars_in_trade += 1
            estructura_rota = ma_larga_valid[i] and (close_vals[i] < ma_larga_vals[i])
            retorno_media = (not math.isnan(z_vals[i])) and (z_vals[i] >= z_out)
            tiempo_agotado = bars_in_trade >= hold_max

            if retorno_media or tiempo_agotado or estructura_rota:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits