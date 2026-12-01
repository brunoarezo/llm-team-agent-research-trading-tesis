import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (12, 20, "int"),
    "mecha_min": (0.35, 0.65, "float"),
    "hold_bars": (3, 8, "int"),
    "hora_inicio": (20, 26, "int"),
}


def _session_hours(hora_inicio):
    inicio = hora_inicio % 24
    horas = [(inicio + i) % 24 for i in range(7)]
    return set(horas)


def indicators(df, lookback, mecha_min, hold_bars, hora_inicio):
    low = df["low"]
    high = df["high"]
    close = df["close"]

    min_prev = low.shift(1).rolling(window=lookback, min_periods=lookback).min()
    max_prev = high.shift(1).rolling(window=lookback, min_periods=lookback).max()

    rango = (high - low).replace(0, np.nan)
    posicion_cierre = (close - low) / rango

    horas_validas = _session_hours(hora_inicio)
    en_sesion = df.index.to_series().dt.hour.isin(horas_validas)
    en_sesion = pd.Series(en_sesion.values, index=df.index)

    barrido = (low < min_prev).astype(float)
    recuperacion = (close > min_prev).astype(float)

    out = pd.DataFrame(index=df.index)
    out["min_prev"] = min_prev
    out["max_prev"] = max_prev
    out["posicion_cierre"] = posicion_cierre
    out["en_sesion"] = en_sesion.astype(float)
    out["barrido"] = barrido
    out["recuperacion"] = recuperacion

    return out


def generate_signals(df, lookback, mecha_min, hold_bars, hora_inicio):
    ind = indicators(df, lookback, mecha_min, hold_bars, hora_inicio)

    low = df["low"]
    close = df["close"]

    condicion_barrido = low < ind["min_prev"]
    condicion_recuperacion = close > ind["min_prev"]
    condicion_mecha = ind["posicion_cierre"] > mecha_min
    condicion_sesion = ind["en_sesion"] > 0.5
    datos_validos = ind["min_prev"].notna() & ind["max_prev"].notna()

    entries = (
        condicion_barrido
        & condicion_recuperacion
        & condicion_mecha
        & condicion_sesion
        & datos_validos
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    max_prev_vals = ind["max_prev"].to_numpy()
    close_vals = close.to_numpy()

    for i in entry_idx:
        objetivo = max_prev_vals[i]
        limite_tiempo = min(i + hold_bars, n - 1)

        salida_idx = None
        if not np.isnan(objetivo):
            for j in range(i + 1, limite_tiempo + 1):
                if close_vals[j] > objetivo:
                    salida_idx = j
                    break

        if salida_idx is None:
            salida_idx = limite_tiempo

        exits.iloc[salida_idx] = True

    return entries, exits