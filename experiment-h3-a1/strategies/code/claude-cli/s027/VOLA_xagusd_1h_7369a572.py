import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lag": (1, 12, "int"),
    "p_tics": (0.75, 0.98, "float"),
    "n_ventana": (20, 100, "int"),
    "k_contrac": (0.3, 1.2, "float"),
    "hold_bars": (3, 40, "int"),
}


def indicators(df, lag, p_tics, n_ventana, k_contrac, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_ventana).mean()

    vol_percentil = volume.rolling(n_ventana).quantile(p_tics)
    vol_pico_lag = volume.shift(lag)
    umbral_pico_lag = vol_percentil.shift(lag)

    rango_actual = high - low
    ratio_contraccion = rango_actual / atr

    cierre_pico = close.shift(lag)
    distancia_precio = close - cierre_pico

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["vol_percentil"] = vol_percentil
    out["vol_pico_lag"] = vol_pico_lag
    out["umbral_pico_lag"] = umbral_pico_lag
    out["rango_actual"] = rango_actual
    out["ratio_contraccion"] = ratio_contraccion
    out["cierre_pico"] = cierre_pico
    out["distancia_precio"] = distancia_precio
    return out


def generate_signals(df, lag, p_tics, n_ventana, k_contrac, hold_bars):
    ind = indicators(df, lag, p_tics, n_ventana, k_contrac, hold_bars)
    close = df["close"]

    hubo_pico_en_lag = ind["vol_pico_lag"] > ind["umbral_pico_lag"]
    contraccion_rango = ind["rango_actual"] < (k_contrac * ind["atr"])
    precio_bajo_pico = close < ind["cierre_pico"]

    señal_entrada = (
        hubo_pico_en_lag.fillna(False)
        & contraccion_rango.fillna(False)
        & precio_bajo_pico.fillna(False)
    )

    cierre_pico = ind["cierre_pico"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0
    referencia_cierre_pico = np.nan

    close_vals = close.values
    señal_vals = señal_entrada.values
    pico_ref_vals = cierre_pico.values

    for i in range(len(df)):
        if not en_posicion:
            if señal_vals[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
                referencia_cierre_pico = pico_ref_vals[i]
        else:
            barras_en_posicion += 1
            recupero_pico = (
                not np.isnan(referencia_cierre_pico)
                and close_vals[i] >= referencia_cierre_pico
            )
            if recupero_pico or barras_en_posicion >= hold_bars:
                exits.iloc[i] = True
                en_posicion = False
                referencia_cierre_pico = np.nan

    return entries, exits