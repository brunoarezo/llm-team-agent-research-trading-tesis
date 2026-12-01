import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (10, 60, "int"),
    "pct_bajo": (0.05, 0.35, "float"),
    "pct_salida": (0.35, 0.75, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, n_rango, pct_bajo, pct_salida, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango_max = high.rolling(n_rango).max()
    rango_min = low.rolling(n_rango).min()
    amplitud = rango_max - rango_min

    pos_relativa = (close - rango_min) / amplitud.replace(0, np.nan)
    retorno_barra = close.pct_change()

    out = pd.DataFrame(index=df.index)
    out["rango_max"] = rango_max
    out["rango_min"] = rango_min
    out["amplitud"] = amplitud
    out["pos_relativa"] = pos_relativa
    out["retorno_barra"] = retorno_barra
    return out


def generate_signals(df, n_rango, pct_bajo, pct_salida, hold_bars):
    ind = indicators(df, n_rango, pct_bajo, pct_salida, hold_bars)

    pos_relativa = ind["pos_relativa"]
    retorno_barra = ind["retorno_barra"]

    # Usar solo información de barras ya cerradas: la posición relativa y el
    # retorno de la barra anterior (evita usar el cierre de la barra actual
    # como si ya estuviera confirmado en el momento de decidir).
    pos_relativa_cerrada = pos_relativa.shift(1)
    retorno_cerrado = retorno_barra.shift(1)

    condicion_extremo = pos_relativa_cerrada < pct_bajo
    condicion_negativa = retorno_cerrado < 0

    entries = (condicion_extremo & condicion_negativa).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    barras_en_posicion = 0
    en_posicion = False

    pos_rel_values = pos_relativa_cerrada.values
    entries_values = entries.values

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            valor = pos_rel_values[i]
            salida_por_nivel = (not np.isnan(valor)) and (valor >= pct_salida)
            salida_por_tiempo = barras_en_posicion >= hold_bars
            if salida_por_nivel or salida_por_tiempo:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

        if not en_posicion and entries_values[i]:
            en_posicion = True
            barras_en_posicion = 0

    return entries, exits