import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_rango": (20, 80, "int"),
    "mult_rango": (1.3, 3.0, "float"),
    "cierre_bajo": (0.15, 0.45, "float"),
    "hold_max": (2, 8, "int"),
}


def indicators(df, ventana_rango, mult_rango, cierre_bajo, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = high - low
    rango_medio = rango.rolling(ventana_rango, min_periods=ventana_rango).mean().shift(1)

    denom = (high - low).replace(0, np.nan)
    posicion_cierre = (close - low) / denom

    bajista = close < close.shift(1)

    es_capitulacion = (
        (rango > mult_rango * rango_medio)
        & (posicion_cierre < cierre_bajo)
        & bajista
    ).fillna(False)

    recuperacion_confirmada = (close > close.shift(1).where(es_capitulacion.shift(1).fillna(False), np.nan))

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_medio"] = rango_medio
    out["posicion_cierre"] = posicion_cierre
    out["bajista"] = bajista
    out["es_capitulacion"] = es_capitulacion
    out["cap_high"] = high.where(es_capitulacion)
    out["cap_low"] = low.where(es_capitulacion)
    out["cap_close"] = close.where(es_capitulacion)
    return out


def generate_signals(df, ventana_rango, mult_rango, cierre_bajo, hold_max):
    ind = indicators(df, ventana_rango, mult_rango, cierre_bajo, hold_max)
    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    es_capitulacion = ind["es_capitulacion"].to_numpy()
    cap_high_arr = ind["cap_high"].to_numpy()
    cap_low_arr = ind["cap_low"].to_numpy()
    cap_close_arr = ind["cap_close"].to_numpy()
    close_arr = close.to_numpy()

    in_position = False
    entry_idx = -1
    ref_high = np.nan
    ref_low = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            exit_now = False
            if close_arr[i] > ref_high:
                exit_now = True
            elif close_arr[i] < ref_low:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                ref_high = np.nan
                ref_low = np.nan
            continue

        if i == 0:
            continue

        prev_is_cap = es_capitulacion[i - 1]
        if not prev_is_cap:
            continue

        prev_cap_close = cap_close_arr[i - 1]
        if np.isnan(prev_cap_close):
            continue

        if close_arr[i] > prev_cap_close:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            ref_high = cap_high_arr[i - 1]
            ref_low = cap_low_arr[i - 1]

    return entries, exits