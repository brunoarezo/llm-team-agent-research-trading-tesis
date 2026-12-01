import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre_uk": (14, 17, "int"),
    "hold_barras": (4, 30, "int"),
    "barras_stop": (2, 10, "int"),
    "ret_min_neg": (0.0005, 0.01, "float"),
}


def indicators(df, hora_cierre_uk, hold_barras, barras_stop, ret_min_neg):
    idx = df.index
    hora = idx.hour
    dow = idx.dayofweek  # lunes=0 ... viernes=4

    # Retorno de la sesión en curso hasta la barra actual (ya cerrada),
    # tomando como referencia la apertura del primer registro del día calendario.
    dia = idx.normalize()
    open_dia = df.groupby(dia)["open"].transform("first")
    retorno_sesion = (df["close"] - open_dia) / open_dia

    es_hora_cierre = (hora == hora_cierre_uk).astype(int)
    es_jueves_viernes = dow.isin([3, 4]).astype(int)

    minimo_previo = df["low"].shift(1).rolling(window=barras_stop, min_periods=barras_stop).min()

    out = pd.DataFrame(index=idx)
    out["retorno_sesion"] = retorno_sesion
    out["es_hora_cierre"] = es_hora_cierre
    out["es_jueves_viernes"] = es_jueves_viernes
    out["minimo_previo"] = minimo_previo
    return out


def generate_signals(df, hora_cierre_uk, hold_barras, barras_stop, ret_min_neg):
    ind = indicators(df, hora_cierre_uk, hold_barras, barras_stop, ret_min_neg)

    condicion_temporal = (ind["es_hora_cierre"] == 1) & (ind["es_jueves_viernes"] == 1)
    condicion_cesion = ind["retorno_sesion"] <= -ret_min_neg
    condicion_stop_valido = ind["minimo_previo"].notna()

    entries = (condicion_temporal & condicion_cesion & condicion_stop_valido).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.to_numpy())
    low = df["low"].to_numpy()
    minimo_previo_arr = ind["minimo_previo"].to_numpy()

    exit_positions = set()
    for pos in entry_positions:
        stop_level = minimo_previo_arr[pos]
        limite = min(pos + hold_barras, n - 1)
        salida_asignada = None
        for j in range(pos + 1, limite + 1):
            if not np.isnan(stop_level) and low[j] <= stop_level:
                salida_asignada = j
                break
        if salida_asignada is None:
            salida_asignada = limite
        exit_positions.add(salida_asignada)

    if exit_positions:
        exits.iloc[list(exit_positions)] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits