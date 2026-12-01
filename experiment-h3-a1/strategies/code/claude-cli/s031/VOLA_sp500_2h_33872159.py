import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (5, 30, "int"),      # ventana para volatilidad realizada y minimo de referencia
    "m": (10, 60, "int"),     # ventana para la media de la volatilidad realizada
    "k": (1.0, 3.0, "float"), # multiplicador de umbral de volatilidad elevada
    "h": (3, 20, "int"),      # barras maximas en posicion (salida por tiempo)
}


def indicators(df, n, m, k, h):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)

    # Rango verdadero (true range), sin usar informacion futura
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    # Volatilidad realizada: desviacion estandar de retornos log sobre n barras
    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(n).std()

    # Media de largo plazo de esa volatilidad realizada, sobre m barras
    vol_mean = realized_vol.rolling(m).mean()

    # Ratio de volatilidad actual respecto a su media
    vol_ratio = realized_vol / vol_mean

    # Minimo de las n barras previas (excluyendo la barra actual)
    rolling_min_prev = low.shift(1).rolling(n).min()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["realized_vol"] = realized_vol
    out["vol_mean"] = vol_mean
    out["vol_ratio"] = vol_ratio
    out["rolling_min_prev"] = rolling_min_prev
    out["threshold"] = k * vol_mean

    return out


def generate_signals(df, n, m, k, h):
    ind = indicators(df, n, m, k, h)
    close = df["close"]
    true_range = ind["true_range"]
    realized_vol = ind["realized_vol"]
    vol_mean = ind["vol_mean"]
    rolling_min_prev = ind["rolling_min_prev"]

    # (a) volatilidad realizada todavia elevada respecto a su media de largo plazo
    cond_vol_elevada = realized_vol > (k * vol_mean)

    # (b) contraccion: el rango verdadero decrece durante dos barras consecutivas
    #     tr[t] < tr[t-1] < tr[t-2]
    cond_contraccion = (true_range < true_range.shift(1)) & (
        true_range.shift(1) < true_range.shift(2)
    )

    # (c) el cierre actual esta por encima del minimo de las n barras previas
    cond_sobre_minimo = close > rolling_min_prev

    entries = cond_vol_elevada & cond_contraccion & cond_sobre_minimo
    entries = entries.fillna(False)

    # Salida por reversion: la volatilidad realizada cae por debajo de su media
    vol_exit = (realized_vol < vol_mean).fillna(False)

    # Salida por tiempo: h barras despues de cada entrada
    time_exit = entries.shift(h, fill_value=False)

    exits = (vol_exit | time_exit).fillna(False)

    return entries, exits