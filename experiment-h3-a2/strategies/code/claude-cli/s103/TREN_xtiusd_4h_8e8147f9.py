import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (20, 100, "int"),
    "n_tendencia": (30, 150, "int"),
    "n_salida": (10, 60, "int"),
    "stop_atr": (1.5, 6.0, "float"),
}


def indicators(df, n_entrada, n_tendencia, n_salida, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)

    # Canal de entrada: máximo de las n_entrada barras anteriores (excluye la actual)
    canal_entrada = high.shift(1).rolling(window=n_entrada, min_periods=n_entrada).max()

    # Filtro de tendencia: media móvil de n_tendencia barras, calculada sobre barras cerradas
    media_tendencia = close.shift(1).rolling(window=n_tendencia, min_periods=n_tendencia).mean()

    # Canal de salida (opuesto, más corto): mínimo de las n_salida barras anteriores
    canal_salida = low.shift(1).rolling(window=n_salida, min_periods=n_salida).min()

    # ATR de 24 barras (Wilder simplificado con media móvil simple), sobre datos ya cerrados
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr24 = tr.rolling(window=24, min_periods=24).mean()

    out = pd.DataFrame(
        {
            "canal_entrada": canal_entrada,
            "media_tendencia": media_tendencia,
            "canal_salida": canal_salida,
            "atr24": atr24,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_entrada, n_tendencia, n_salida, stop_atr):
    close = df["close"]
    ind = indicators(df, n_entrada, n_tendencia, n_salida, stop_atr)

    canal_entrada = ind["canal_entrada"]
    media_tendencia = ind["media_tendencia"]
    canal_salida = ind["canal_salida"]
    atr24 = ind["atr24"]

    ruptura_alcista = close > canal_entrada
    filtro_tendencia = close > media_tendencia

    entradas = (ruptura_alcista & filtro_tendencia).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy()
    canal_salida_vals = canal_salida.to_numpy()
    atr_vals = atr24.to_numpy()
    entradas_vals = entradas.to_numpy()

    en_posicion = False
    max_desde_entrada = -np.inf

    for i in range(n):
        c = close_vals[i]

        if en_posicion:
            if c > max_desde_entrada:
                max_desde_entrada = c

            salida_canal = (
                not np.isnan(canal_salida_vals[i]) and c < canal_salida_vals[i]
            )
            atr_actual = atr_vals[i]
            salida_stop = (
                not np.isnan(atr_actual)
                and c < (max_desde_entrada - stop_atr * atr_actual)
            )

            if salida_canal or salida_stop:
                exits[i] = True
                en_posicion = False
                max_desde_entrada = -np.inf
                continue

        if (not en_posicion) and entradas_vals[i]:
            entries[i] = True
            en_posicion = True
            max_desde_entrada = c

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits