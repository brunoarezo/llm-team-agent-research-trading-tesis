import pandas as pd
import numpy as np

PARAM_SPACE = {
    "tramo": (3, 6, "int"),
    "caida_sigma": (1.5, 2.5, "float"),
    "rechazo": (0.3, 0.5, "float"),
    "hold_bars": (6, 14, "int"),
}


def indicators(df, tramo, caida_sigma, rechazo, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret = close.pct_change()
    tramo_ret = close.pct_change(periods=tramo)
    tramo_vol = ret.rolling(500, min_periods=50).std() * np.sqrt(tramo)

    rango = (high - low)
    rango_prev1 = rango.shift(1)
    rango_prev2 = rango.shift(2)

    aceleracion = (rango > rango_prev1) & (rango_prev1 > rango_prev2)

    rango_actual = (high - low).replace(0, np.nan)
    rechazo_frac = (close - low) / rango_actual

    caida_umbral = -caida_sigma * tramo_vol

    out = pd.DataFrame(index=df.index)
    out["tramo_ret"] = tramo_ret
    out["tramo_vol"] = tramo_vol
    out["caida_umbral"] = caida_umbral
    out["rango_actual"] = rango
    out["rango_prev1"] = rango_prev1
    out["rango_prev2"] = rango_prev2
    out["aceleracion"] = aceleracion.astype(float)
    out["rechazo_frac"] = rechazo_frac
    out["nivel_inicio_tramo"] = close.shift(tramo)
    return out


def generate_signals(df, tramo, caida_sigma, rechazo, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, tramo, caida_sigma, rechazo, hold_bars)

    cond_caida = ind["tramo_ret"] < ind["caida_umbral"]
    cond_aceleracion = ind["aceleracion"].astype(bool)
    cond_rechazo = ind["rechazo_frac"] > rechazo

    entry_cond = cond_caida & cond_aceleracion & cond_rechazo
    entry_cond = entry_cond.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    nivel_recuperacion = np.nan

    close_vals = close.values
    entry_cond_vals = entry_cond.values
    nivel_inicio_vals = ind["nivel_inicio_tramo"].values

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                nivel_recuperacion = nivel_inicio_vals[i]
        else:
            bars_held = i - entry_idx
            recuperado = (
                not np.isnan(nivel_recuperacion)
                and close_vals[i] > nivel_recuperacion
            )
            if bars_held >= hold_bars or recuperado:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                nivel_recuperacion = np.nan

    return entries, exits