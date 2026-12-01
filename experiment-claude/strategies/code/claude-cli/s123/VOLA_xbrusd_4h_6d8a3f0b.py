import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_bajas": (2, 6, "int"),
    "frac_contrac": (0.3, 0.95, "float"),
    "umbral_caida": (0.005, 0.04, "float"),
    "hold_bars": (2, 15, "int"),
}


def indicators(df, n_bajas, frac_contrac, umbral_caida, hold_bars):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = high - low

    # Media del rango de las n_bajas barras previas a la última barra cerrada
    # (excluye la barra actual, que es la que se evalúa por contracción)
    media_rango_prev = rango.shift(1).rolling(window=n_bajas, min_periods=n_bajas).mean()

    # Contracción: rango de la última barra cerrada frente a esa media
    contrac_ratio = rango / media_rango_prev

    # Caída: todas las n_bajas últimas barras cerradas (incluyendo la actual)
    # tienen close < open
    es_bajista = (close < open_).astype(int)
    n_bajistas_seguidas = es_bajista.rolling(window=n_bajas, min_periods=n_bajas).sum()

    # Retorno acumulado de las n_bajas barras (close actual vs close n_bajas
    # barras atrás)
    ret_acumulado = close / close.shift(n_bajas) - 1.0

    # High máximo de las n_bajas barras de la caída (para el objetivo de
    # salida), calculado sobre barras ya cerradas hasta la actual
    high_max_caida = high.rolling(window=n_bajas, min_periods=n_bajas).max()

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["media_rango_prev"] = media_rango_prev
    out["contrac_ratio"] = contrac_ratio
    out["n_bajistas_seguidas"] = n_bajistas_seguidas
    out["ret_acumulado"] = ret_acumulado
    out["high_max_caida"] = high_max_caida
    return out


def generate_signals(df, n_bajas, frac_contrac, umbral_caida, hold_bars):
    ind = indicators(df, n_bajas, frac_contrac, umbral_caida, hold_bars)
    close = df["close"]
    high = df["high"]

    cond_caida = ind["n_bajistas_seguidas"] >= n_bajas
    cond_contrac = ind["contrac_ratio"] < frac_contrac
    cond_profundidad = ind["ret_acumulado"] < -umbral_caida

    entries_raw = (cond_caida & cond_contrac & cond_profundidad).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    high_max_caida = ind["high_max_caida"]

    in_position = False
    entry_idx = -1
    objetivo = np.nan

    idx = df.index
    for i in range(n):
        if not in_position:
            if entries_raw.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                objetivo = high_max_caida.iloc[i]
        else:
            barras_transcurridas = i - entry_idx
            salir_por_tiempo = barras_transcurridas >= hold_bars
            salir_por_objetivo = (not np.isnan(objetivo)) and (close.iloc[i] > objetivo)

            if salir_por_tiempo or salir_por_objetivo:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                objetivo = np.nan

    return entries, exits