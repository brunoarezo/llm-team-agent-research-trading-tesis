import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_lookback": (10, 60, "int"),
    "vol_quantile_mult": (0.3, 1.0, "float"),
    "ma_n": (10, 100, "int"),
    "hold_bars": (5, 60, "int"),
    "vol_exit_mult": (1.0, 3.0, "float"),
}


def indicators(df, vol_lookback, vol_quantile_mult, ma_n, hold_bars, vol_exit_mult):
    volume = df["volume"].astype(float)
    close = df["close"].astype(float)

    vol_prev1 = volume.shift(1)
    vol_prev2 = volume.shift(2)

    # mediana móvil de actividad (tics), usando solo información hasta la barra actual
    vol_median = volume.rolling(window=vol_lookback, min_periods=vol_lookback).median()

    # ratio continuo entre volumen actual y su mediana reciente
    vol_ratio = volume / vol_median

    # media móvil de cierre para el filtro de tendencia / devengo de carry
    ma_close = close.rolling(window=ma_n, min_periods=ma_n).mean()
    close_minus_ma = close - ma_close

    # diferencias consecutivas de actividad (contracción = ambas negativas)
    vol_diff_curr = volume - vol_prev1
    vol_diff_prev = vol_prev1 - vol_prev2

    out = pd.DataFrame(index=df.index)
    out["volume"] = volume
    out["vol_prev1"] = vol_prev1
    out["vol_prev2"] = vol_prev2
    out["vol_median"] = vol_median
    out["vol_ratio"] = vol_ratio
    out["ma_close"] = ma_close
    out["close_minus_ma"] = close_minus_ma
    out["vol_diff_curr"] = vol_diff_curr
    out["vol_diff_prev"] = vol_diff_prev

    return out


def generate_signals(df, vol_lookback, vol_quantile_mult, ma_n, hold_bars, vol_exit_mult):
    ind = indicators(df, vol_lookback, vol_quantile_mult, ma_n, hold_bars, vol_exit_mult)

    close = df["close"].astype(float)

    # --- condición de entrada ---
    contraccion_doble = (ind["vol_diff_curr"] < 0) & (ind["vol_diff_prev"] < 0)
    volumen_bajo = ind["volume"] < (ind["vol_median"] * vol_quantile_mult)
    carry_a_favor = close > ind["ma_close"]

    entry_raw = contraccion_doble & volumen_bajo & carry_a_favor
    entry_raw = entry_raw.fillna(False)

    # --- condiciones de salida "de mercado" (no dependen del tiempo en posición) ---
    actividad_ha_vuelto = ind["volume"] > (ind["vol_median"] * vol_exit_mult)
    carry_en_contra = close < ind["ma_close"]

    market_exit_raw = (actividad_ha_vuelto | carry_en_contra).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_arr = entry_raw.to_numpy()
    market_exit_arr = market_exit_raw.to_numpy()

    in_position = False
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            time_exit = bars_since_entry >= hold_bars
            if market_exit_arr[i] or time_exit:
                exits[i] = True
                in_position = False
                bars_since_entry = 0
            # no se permiten nuevas entradas mientras hay posición abierta
            continue

        if entry_arr[i]:
            entries[i] = True
            in_position = True
            bars_since_entry = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits