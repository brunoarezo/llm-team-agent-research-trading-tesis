import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_larga": (20, 100, "int"),
    "pend_n": (5, 30, "int"),
    "ma_corta": (5, 40, "int"),
    "k_sigma": (0.5, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_larga, pend_n, ma_corta, k_sigma, hold_max):
    close = df["close"]

    # Tendencia de fondo: media larga y su pendiente sobre pend_n barras
    sma_larga = close.rolling(window=ma_larga, min_periods=ma_larga).mean()
    pendiente_larga = sma_larga - sma_larga.shift(pend_n)

    # Banda inferior de volatilidad sobre la media corta
    sma_corta = close.rolling(window=ma_corta, min_periods=ma_corta).mean()
    std_corta = close.rolling(window=ma_corta, min_periods=ma_corta).std()
    banda_inferior = sma_corta - k_sigma * std_corta

    out = pd.DataFrame(index=df.index)
    out["sma_larga"] = sma_larga
    out["pendiente_larga"] = pendiente_larga
    out["sma_corta"] = sma_corta
    out["std_corta"] = std_corta
    out["banda_inferior"] = banda_inferior
    # hold_max no genera una serie continua propia: solo fija el límite
    # temporal de la salida, aplicado en generate_signals.
    return out


def generate_signals(df, ma_larga, pend_n, ma_corta, k_sigma, hold_max):
    ind = indicators(df, ma_larga, pend_n, ma_corta, k_sigma, hold_max)
    close = df["close"]

    tendencia_alcista = (close > ind["sma_larga"]) & (ind["pendiente_larga"] > 0)
    retroceso_banda = close < ind["banda_inferior"]
    condicion_entrada = (tendencia_alcista & retroceso_banda).fillna(False)

    close_arr = close.to_numpy()
    sma_corta_arr = ind["sma_corta"].to_numpy()
    cond_arr = condicion_entrada.to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            recupera_media = (
                not np.isnan(sma_corta_arr[i]) and close_arr[i] > sma_corta_arr[i]
            )
            salida_por_tiempo = barras_en_posicion >= hold_max
            if recupera_media or salida_por_tiempo:
                exits[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if cond_arr[i]:
                entries[i] = True
                en_posicion = True
                barras_en_posicion = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits