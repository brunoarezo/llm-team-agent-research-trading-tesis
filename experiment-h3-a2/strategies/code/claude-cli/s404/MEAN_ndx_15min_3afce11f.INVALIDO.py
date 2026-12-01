import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 60, "int"),
    "banda_baja": (0.05, 0.25, "float"),
    "mult_vol": (0.4, 1.0, "float"),
    "amplitud_min_bps": (10, 80, "float"),
    "ma_largo": (100, 900, "int"),
}


def indicators(df, lookback, banda_baja, mult_vol, amplitud_min_bps, ma_largo):
    low = df["low"]
    high = df["high"]
    close = df["close"]
    volume = df["volume"]

    lo = low.rolling(lookback).min()
    hi = high.rolling(lookback).max()
    rng = hi - lo

    rango_rel = (close - lo) / rng.replace(0, np.nan)
    vol_mediana = volume.rolling(200, min_periods=20).median()
    amplitud_bps = (rng / close.replace(0, np.nan)) * 10000.0
    ma = close.rolling(ma_largo).mean()

    out = pd.DataFrame(index=df.index)
    out["lo"] = lo
    out["hi"] = hi
    out["rango_rel"] = rango_rel
    out["vol_mediana"] = vol_mediana
    out["amplitud_bps"] = amplitud_bps
    out["ma_largo"] = ma
    out["volume"] = volume
    out["close"] = close
    return out


def generate_signals(df, lookback, banda_baja, mult_vol, amplitud_min_bps, ma_largo):
    ind = indicators(df, lookback, banda_baja, mult_vol, amplitud_min_bps, ma_largo)

    cond_rango_bajo = ind["rango_rel"] < banda_baja
    cond_vol_bajo = ind["volume"] < (mult_vol * ind["vol_mediana"])
    cond_amplitud = ind["amplitud_bps"] > amplitud_min_bps
    cond_regimen = ind["close"] > ind["ma_largo"]

    valid = ind["rango_rel"].notna() & ind["vol_mediana"].notna() & ind["amplitud_bps"].notna() & ind["ma_largo"].notna()

    entries = cond_rango_bajo & cond_vol_bajo & cond_amplitud & cond_regimen & valid
    entries = entries.fillna(False)

    # Salida: recuperación de la mitad del rango, o invalidación por rotura,
    # o tiempo máximo en posición. Se gestiona con estado explícito porque
    # el stop y el hold_max dependen de los valores vigentes en la ENTRADA,
    # no de la ventana recalculada en cada barra.
    stop_frac = 0.5  # fijo: no es parámetro libre, ver nota abajo
    hold_max = 16

    n = len(df)
    entries_arr = entries.to_numpy()
    rango_rel_arr = ind["rango_rel"].to_numpy()
    lo_arr = ind["lo"].to_numpy()
    hi_arr = ind["hi"].to_numpy()
    close_arr = ind["close"].to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_pos = False
    entry_lo = np.nan
    entry_hi = np.nan
    bars_in_pos = 0

    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            rango_entry = entry_hi - entry_lo
            stop_level = entry_lo - stop_frac * rango_entry if rango_entry > 0 else -np.inf

            take_profit = (not np.isnan(rango_rel_arr[i])) and rango_rel_arr[i] > 0.5
            stop_hit = close_arr[i] < stop_level
            time_out = bars_in_pos >= hold_max

            if take_profit or stop_hit or time_out:
                exits_arr[i] = True
                in_pos = False
            continue

        if entries_arr[i]:
            in_pos = True
            entry_lo = lo_arr[i]
            entry_hi = hi_arr[i]
            bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)
    entries = pd.Series(entries_arr, index=df.index)

    return entries, exits