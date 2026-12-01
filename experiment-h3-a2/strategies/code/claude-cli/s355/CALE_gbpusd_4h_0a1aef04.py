import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 3, "int"),
    "dia_salida": (2, 4, "int"),
    "filtro_ma": (10, 80, "int"),
    "atr_periodo": (5, 30, "int"),
    "vol_max": (1.2, 3.0, "float"),
}


def indicators(df, dia_entrada, dia_salida, filtro_ma, atr_periodo, vol_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma_filtro = close.rolling(filtro_ma, min_periods=filtro_ma).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(atr_periodo, min_periods=atr_periodo).mean()
    atr_mediana = atr.rolling(120, min_periods=120).median()

    dow = df.index.dayofweek

    out = pd.DataFrame(index=df.index)
    out["ma_filtro"] = ma_filtro
    out["atr"] = atr
    out["atr_mediana"] = atr_mediana
    out["dow"] = dow
    return out


def generate_signals(df, dia_entrada, dia_salida, filtro_ma, atr_periodo, vol_max):
    ind = indicators(df, dia_entrada, dia_salida, filtro_ma, atr_periodo, vol_max)
    close = df["close"]
    dow = ind["dow"]

    es_dia_entrada = dow == dia_entrada
    sobre_ma = close > ind["ma_filtro"]
    vol_ok = ind["atr"] <= vol_max * ind["atr_mediana"]

    entries = es_dia_entrada & sobre_ma & vol_ok
    entries = entries.fillna(False)

    es_dia_salida = dow == dia_salida

    # Identificar la última barra de cada día de salida: el día de salida
    # cambia en la barra siguiente (o es la última barra de la serie).
    next_dow = dow.shift(-1)
    # No usamos shift(-1) de datos de decisión de entrada; esto es solo para
    # marcar el fin del bloque de "día de salida" en función de información
    # ya observada en el día (el cambio ocurre al cerrar ese mismo día).
    ultima_barra_dia_salida = es_dia_salida & (next_dow != dia_salida)
    ultima_barra_dia_salida = ultima_barra_dia_salida.fillna(False)

    exits = ultima_barra_dia_salida.copy()

    # Salida forzada por tiempo máximo en barras desde la entrada (protección
    # por festivos). Se calcula barra a barra sin mirar al futuro.
    entry_idx = np.where(entries.values)[0]
    n = len(df)
    exit_arr = exits.values.copy()

    in_pos = False
    bars_in_pos = 0
    entries_arr = entries.values
    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            if bars_in_pos > 12:
                exit_arr[i] = True
        if exit_arr[i] and in_pos:
            in_pos = False
            bars_in_pos = 0
        if entries_arr[i] and not in_pos:
            in_pos = True
            bars_in_pos = 0

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits