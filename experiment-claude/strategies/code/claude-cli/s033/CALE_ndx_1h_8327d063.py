import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_rango": (10, 60, "int"),
    "hora_entrada": (10, 22, "int"),
    "hold_bars": (3, 15, "int"),
    "umbral_tercio": (0.15, 0.5, "float"),
}


def indicators(df, n_rango, hora_entrada, hold_bars, umbral_tercio):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    dow = df.index.dayofweek
    hour = df.index.hour
    es_viernes = pd.Series(dow == 4, index=df.index)
    es_hora_entrada = pd.Series(hour == hora_entrada, index=df.index)

    # Retorno acumulado dentro de la sesion del viernes hasta la barra actual
    # (usa solo el primer close del dia de esa sesion, calculado con datos ya conocidos)
    dia_id = df.index.normalize()
    primer_close_dia = close.groupby(dia_id).transform("first")
    retorno_intradia = (close - primer_close_dia) / primer_close_dia

    # Rango de las n_rango barras previas (excluye la barra actual, sin mirar futuro)
    max_prev = high.shift(1).rolling(window=n_rango, min_periods=n_rango).max()
    min_prev = low.shift(1).rolling(window=n_rango, min_periods=n_rango).min()
    rango_prev = max_prev - min_prev
    posicion_en_rango = (close - min_prev) / rango_prev.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["retorno_intradia_viernes"] = retorno_intradia
    out["max_prev_n"] = max_prev
    out["min_prev_n"] = min_prev
    out["posicion_en_rango"] = posicion_en_rango
    out["es_viernes"] = es_viernes.astype(int)
    out["es_hora_entrada"] = es_hora_entrada.astype(int)
    return out


def generate_signals(df, n_rango, hora_entrada, hold_bars, umbral_tercio):
    ind = indicators(df, n_rango, hora_entrada, hold_bars, umbral_tercio)

    close = df["close"]
    high = df["high"]

    cierre_debil = (ind["retorno_intradia_viernes"] < 0) | (
        ind["posicion_en_rango"] <= umbral_tercio
    )

    condicion_entrada = (
        (ind["es_viernes"] == 1)
        & (ind["es_hora_entrada"] == 1)
        & cierre_debil
        & ind["max_prev_n"].notna()
    )

    entries = condicion_entrada.fillna(False)

    n = len(df)
    idx_pos = np.arange(n)
    entry_positions = idx_pos[entries.values]

    salida = np.zeros(n, dtype=bool)

    max_prev_arr = ind["max_prev_n"].values
    close_arr = close.values
    high_arr = high.values

    for pos in entry_positions:
        nivel_max_prev = max_prev_arr[pos]
        salida_temporal = pos + hold_bars
        limite = min(salida_temporal, n - 1)

        salida_anticipada_pos = None
        for j in range(pos + 1, limite + 1):
            if not np.isnan(nivel_max_prev) and high_arr[j] > nivel_max_prev:
                salida_anticipada_pos = j
                break

        if salida_anticipada_pos is not None:
            salida[salida_anticipada_pos] = True
        elif salida_temporal < n:
            salida[salida_temporal] = True
        else:
            salida[n - 1] = True

    exits = pd.Series(salida, index=df.index)

    return entries, exits