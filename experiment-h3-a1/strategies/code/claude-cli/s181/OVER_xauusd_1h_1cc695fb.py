import pandas as pd
import numpy as np

PARAM_SPACE = {
    "barras_rango": (2, 8, "int"),
    "ventana_norma": (10, 60, "int"),
    "factor_rango": (0.5, 1.5, "float"),
    "hora_entrada": (19, 23, "int"),
    "hora_salida": (5, 9, "int"),
}

# Protección fija contra huecos de calendario/festivos: máximo de barras en
# posición antes de forzar la salida si nunca llega la hora_salida declarada.
HOLD_MAX_BARRAS = 48


def indicators(df, barras_rango, ventana_norma, factor_rango, hora_entrada, hora_salida):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # Rango verdadero por barra (solo con datos ya conocidos hasta t).
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Rango agregado de las últimas barras_rango barras terminadas (ventana
    # hacia atrás, sin centrar).
    rango_agregado = tr.rolling(window=barras_rango, min_periods=barras_rango).sum()

    # Mediana de ese rango agregado sobre ventana_norma barras, y media móvil
    # del cierre sobre la misma ventana (ambas alineadas a la derecha, sin
    # mirar al futuro).
    mediana_rango = rango_agregado.rolling(window=ventana_norma, min_periods=ventana_norma).median()
    sma_cierre = close.rolling(window=ventana_norma, min_periods=ventana_norma).mean()

    ratio_rango = rango_agregado / mediana_rango

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["rango_agregado"] = rango_agregado
    out["mediana_rango"] = mediana_rango
    out["sma_cierre"] = sma_cierre
    out["ratio_rango"] = ratio_rango
    return out


def generate_signals(df, barras_rango, ventana_norma, factor_rango, hora_entrada, hora_salida):
    ind = indicators(df, barras_rango, ventana_norma, factor_rango, hora_entrada, hora_salida)

    horas = df.index.hour

    filtro_rango = ind["rango_agregado"] < (factor_rango * ind["mediana_rango"])
    filtro_tendencia = df["close"] > ind["sma_cierre"]
    es_hora_entrada = pd.Series(horas == hora_entrada, index=df.index)

    entradas_candidatas = (es_hora_entrada & filtro_rango & filtro_tendencia).fillna(False)

    n = len(df)
    candidatas = entradas_candidatas.to_numpy()
    horas_arr = horas.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    idx_entrada = -1

    for i in range(n):
        if en_posicion:
            barras_transcurridas = i - idx_entrada
            if horas_arr[i] == hora_salida or barras_transcurridas >= HOLD_MAX_BARRAS:
                exits[i] = True
                en_posicion = False
                continue

        if not en_posicion and candidatas[i]:
            entries[i] = True
            en_posicion = True
            idx_entrada = i

    entries_ser = pd.Series(entries, index=df.index)
    exits_ser = pd.Series(exits, index=df.index)
    return entries_ser, exits_ser