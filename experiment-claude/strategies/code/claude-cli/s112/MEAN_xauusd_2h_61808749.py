import numpy as np
import pandas as pd

PARAM_SPACE = {
    "trend_n": (20, 120, "int"),
    "vol_n": (10, 60, "int"),
    "pull_z": (0.5, 3.0, "float"),
    "recov_n": (2, 15, "int"),
    "hold_max": (2, 12, "int"),
}

# Franja horaria de baja liquidez (sesión asiática previa a la apertura de
# Londres). Fijo porque describe un hecho de mercado (horario de sesiones),
# no un parámetro a optimizar.
HOURS_LOW = (0, 1, 2, 3, 4, 5, 6)


def indicators(df, trend_n, vol_n, pull_z, recov_n, hold_max):
    close = df["close"]
    open_ = df["open"]

    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()
    uptrend = close > sma_trend

    log_ret_2h = np.log(close / open_)
    vol = log_ret_2h.rolling(vol_n, min_periods=vol_n).std()
    rz = log_ret_2h / vol

    hour = df.index.hour
    in_low_liq = pd.Series(np.isin(hour, HOURS_LOW), index=df.index)

    pullback = in_low_liq & (rz < -pull_z)

    recov_high = close.rolling(recov_n, min_periods=recov_n).max()

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["uptrend"] = uptrend.astype(float)
    out["log_ret_2h"] = log_ret_2h
    out["vol_2h"] = vol
    out["rz"] = rz
    out["in_low_liq"] = in_low_liq.astype(float)
    out["pullback"] = pullback.astype(float)
    out["recov_high_prev"] = recov_high
    return out


def generate_signals(df, trend_n, vol_n, pull_z, recov_n, hold_max):
    close = df["close"]
    ind = indicators(df, trend_n, vol_n, pull_z, recov_n, hold_max)

    uptrend = ind["uptrend"] > 0.5
    pullback = ind["pullback"] > 0.5

    # Señal de entrada mecánica: barra cerrada cumple tendencia + retroceso.
    # Se entra en la apertura de la barra siguiente, así que desplazamos
    # la condición un paso hacia delante (usa solo información ya cerrada).
    setup = (uptrend & pullback).shift(1).fillna(False)

    # Máximo de recov_n barras previas a la entrada (excluye la barra de
    # entrada misma, se calcula sobre el histórico ya cerrado antes de ella).
    recov_high_at_entry = ind["recov_high_prev"].shift(1)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    setup_vals = setup.values
    recov_vals = recov_high_at_entry.values

    in_position = False
    entry_idx = -1

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            recovered = (not np.isnan(recov_vals[entry_idx])) and (
                close_vals[i] > recov_vals[entry_idx]
            )
            if bars_held >= hold_max or recovered:
                exits[i] = True
                in_position = False
                entry_idx = -1
            continue

        if setup_vals[i]:
            entries[i] = True
            in_position = True
            entry_idx = i

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits