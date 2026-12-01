import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "max_rango": (1.0, 4.0, "float"),
    "hold_max": (2, 12, "int"),
}


def indicators(df, atr_n, max_rango, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    rango_barra = high - low
    rango_vs_atr = rango_barra / atr

    dow = df.index.dayofweek  # lunes=0 ... domingo=6

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["rango_barra"] = rango_barra
    out["rango_vs_atr"] = rango_vs_atr
    out["dow"] = dow
    return out


def generate_signals(df, atr_n, max_rango, hold_max):
    ind = indicators(df, atr_n, max_rango, hold_max)

    dow = pd.Series(ind["dow"].values, index=df.index)
    dias_activos = {1, 2, 3}  # martes, miércoles, jueves
    es_dia_activo = dow.isin(dias_activos)

    rango_ok = ind["rango_vs_atr"] <= max_rango
    atr_valido = ind["atr"].notna()

    entries = es_dia_activo & rango_ok & atr_valido
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.values)
    in_position = False
    entry_pos = -1

    for i in range(n):
        if in_position:
            barras_transcurridas = i - entry_pos
            dia_cambio = dow.iloc[i] != dow.iloc[entry_pos] if i > entry_pos else False
            if dia_cambio or barras_transcurridas >= hold_max:
                exits.iloc[i] = True
                in_position = False

        if not in_position and entries.iloc[i]:
            in_position = True
            entry_pos = i

    entries = entries & (~exits)

    return entries, exits