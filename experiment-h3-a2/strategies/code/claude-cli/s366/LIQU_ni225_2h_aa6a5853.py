import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vent_rango": (100, 400, "int"),
    "percentil_rango": (85.0, 99.0, "float"),
    "vent_tendencia": (50, 300, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, vent_rango, percentil_rango, vent_tendencia, hold_max):
    rango = df["high"] - df["low"]

    umbral_rango = rango.shift(1).rolling(vent_rango, min_periods=vent_rango).quantile(
        percentil_rango / 100.0
    )

    rango_safe = rango.replace(0, np.nan)
    posicion_cierre = (df["close"] - df["low"]) / rango_safe

    retorno_barra = df["close"] - df["open"]

    media_tendencia = df["close"].rolling(vent_tendencia, min_periods=vent_tendencia).mean()

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["umbral_rango"] = umbral_rango
    out["posicion_cierre"] = posicion_cierre
    out["retorno_barra"] = retorno_barra
    out["media_tendencia"] = media_tendencia
    return out


def generate_signals(df, vent_rango, percentil_rango, vent_tendencia, hold_max):
    ind = indicators(df, vent_rango, percentil_rango, vent_tendencia, hold_max)

    cond_rango_extremo = ind["rango"] > ind["umbral_rango"]
    cond_cierre_bajo = ind["posicion_cierre"] < (1.0 / 3.0)
    cond_retorno_negativo = ind["retorno_barra"] < 0
    cond_tendencia_intacta = df["close"] > ind["media_tendencia"]

    entries = (
        cond_rango_extremo
        & cond_cierre_bajo
        & cond_retorno_negativo
        & cond_tendencia_intacta
    )
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0
    high_entrada = np.nan

    entries_arr = entries.to_numpy()
    high_arr = df["high"].to_numpy()
    close_arr = df["close"].to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            condicion_precio = close_arr[i] > high_entrada
            condicion_tiempo = barras_en_posicion >= hold_max
            if condicion_precio or condicion_tiempo:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
                high_entrada = np.nan
                continue

        if (not en_posicion) and entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0
            high_entrada = high_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits