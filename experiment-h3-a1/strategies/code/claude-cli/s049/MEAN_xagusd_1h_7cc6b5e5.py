import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (13, 23, "int"),        # hora del día (en el índice de datos) de la barra que cubre el cierre del Comex
    "k": (1.2, 3.5, "float"),               # multiplicador sobre la mediana de rango de esa hora
    "n": (5, 40, "int"),                    # nº de ocurrencias pasadas de esa hora usadas para la mediana de rango
    "m": (2, 24, "int"),                    # nº máximo de barras de 1h en posición (salida por tiempo)
    "frac_recuperacion": (0.3, 0.7, "float"),  # fracción del rango de la barra señal que dispara salida anticipada
}


def indicators(df, hora_cierre, k, n, m, frac_recuperacion):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = high - low
    hora = df.index.hour
    es_hora_cierre = pd.Series(hora == hora_cierre, index=df.index)

    # Mediana móvil del rango restringida a las barras de esa misma hora,
    # usando solo observaciones pasadas de ese subconjunto (shift(1) evita
    # incluir la barra actual, min_periods=n evita ventanas incompletas).
    rango_hora = rango.where(es_hora_cierre).dropna()
    mediana_sub = rango_hora.rolling(window=n, min_periods=n).median().shift(1)
    mediana_rango_hora = mediana_sub.reindex(df.index)

    punto_medio = (high + low) / 2.0
    close_pos = (close - low) / rango.replace(0, np.nan)
    close_prev = close.shift(1)

    return pd.DataFrame(
        {
            "rango": rango,
            "mediana_rango_hora": mediana_rango_hora,
            "close_pos": close_pos,
            "punto_medio": punto_medio,
            "close_prev": close_prev,
        },
        index=df.index,
    )


def generate_signals(df, hora_cierre, k, n, m, frac_recuperacion):
    ind = indicators(df, hora_cierre, k, n, m, frac_recuperacion)

    high = df["high"]
    low = df["low"]
    close = df["close"]
    hora = df.index.hour
    es_hora_cierre = hora == hora_cierre

    condicion_rango = ind["rango"] > (k * ind["mediana_rango_hora"])
    condicion_tercio_inferior = ind["close_pos"] <= (1.0 / 3.0)
    condicion_baja = close < ind["close_prev"]

    senal_barra = (
        pd.Series(es_hora_cierre, index=df.index)
        & condicion_rango.fillna(False)
        & condicion_tercio_inferior.fillna(False)
        & condicion_baja.fillna(False)
    )

    # La entrada se ejecuta en la apertura de la barra siguiente a la señal.
    candidato_entrada = senal_barra.shift(1).fillna(False)

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    low_vals = low.values
    high_vals = high.values
    cand_vals = candidato_entrada.values

    en_posicion = False
    entrada_idx = -1
    stop_nivel = np.nan
    objetivo_recuperacion = np.nan

    for i in range(n_bars):
        if en_posicion:
            barras_transcurridas = i - entrada_idx
            recuperado = close_vals[i] >= objetivo_recuperacion
            stop_hit = close_vals[i] < stop_nivel
            tiempo_agotado = barras_transcurridas >= m
            if recuperado or stop_hit or tiempo_agotado:
                exits.iloc[i] = True
                en_posicion = False
        else:
            if cand_vals[i] and i > 0:
                entries.iloc[i] = True
                en_posicion = True
                entrada_idx = i
                signal_low = low_vals[i - 1]
                signal_high = high_vals[i - 1]
                stop_nivel = signal_low
                objetivo_recuperacion = signal_low + frac_recuperacion * (signal_high - signal_low)

    return entries, exits