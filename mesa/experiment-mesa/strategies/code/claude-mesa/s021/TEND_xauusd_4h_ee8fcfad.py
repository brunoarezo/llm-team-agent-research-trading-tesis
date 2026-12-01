import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (5, 30, "int"),
    "a": (0.3, 1.6, "float"),
    "hold_mult": (2.0, 4.5, "float"),
}


def _atr(df, length=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=length, min_periods=length).mean()
    return atr


def indicators(df, k, a, hold_mult):
    high = df["high"]

    # Bloque reciente: max de high en las ultimas k barras (incluye t)
    h_k = high.rolling(window=k, min_periods=k).max()

    # Bloque previo DISJUNTO: max de high en las k barras anteriores a ese bloque
    h_prev = h_k.shift(k)

    # Desplazamiento del techo
    s = h_k - h_prev

    # ATR14 calculado con datos cerrados, y usado con rezago de k barras
    # (A(t-k): solo informacion disponible hasta t-k)
    atr14 = _atr(df, 14)
    a_lag = atr14.shift(k)

    unidad_riesgo = a_lag * np.sqrt(k)
    umbral = a * unidad_riesgo

    cond = s >= umbral

    out = pd.DataFrame(index=df.index)
    out["h_k"] = h_k
    out["h_prev"] = h_prev
    out["s"] = s
    out["atr14"] = atr14
    out["a_lag"] = a_lag
    out["unidad_riesgo"] = unidad_riesgo
    out["umbral"] = umbral
    out["cond"] = cond.astype(float)
    return out


def generate_signals(df, k, a, hold_mult):
    n = len(df)
    ind = indicators(df, k, a, hold_mult)
    cond = ind["cond"].fillna(0).astype(bool)

    cond_prev = cond.shift(1).fillna(False)
    cruce = cond & (~cond_prev)

    # Guarda de medianoche: descartar senales de entrada en la barra 00:00
    try:
        hours = df.index.hour
        is_midnight = pd.Series(hours == 0, index=df.index)
    except Exception:
        is_midnight = pd.Series(False, index=df.index)

    cruce = cruce & (~is_midnight)

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    atr14 = ind["atr14"].to_numpy()
    cruce_arr = cruce.to_numpy()
    midnight_arr = is_midnight.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    hold_cap = int(round(hold_mult * k))
    stop_mult = 2.5

    in_position = False
    p0 = np.nan
    a0 = np.nan
    entry_idx = -1

    for t in range(n):
        if not in_position:
            if cruce_arr[t] and not np.isnan(atr14[t]):
                entries[t] = True
                in_position = True
                p0 = close[t]
                a0 = atr14[t]
                entry_idx = t
        else:
            bars_held = t - entry_idx
            stop_hit = low[t] <= (p0 - stop_mult * a0)
            time_hit = bars_held >= hold_cap

            if stop_hit or time_hit:
                if midnight_arr[t]:
                    # trasladar la salida a la siguiente barra operable
                    continue
                exits[t] = True
                in_position = False
                p0 = np.nan
                a0 = np.nan
                entry_idx = -1

    # Si quedo una posicion abierta sin salida trasladada, no forzamos cierre
    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s