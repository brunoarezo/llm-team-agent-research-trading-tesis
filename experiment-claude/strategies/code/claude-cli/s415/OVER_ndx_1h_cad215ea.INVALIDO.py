import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_dias": (10, 80, "int"),
    "umbral_tics": (0.5, 1.2, "float"),
    "k_barras": (1, 5, "int"),
    "max_tension": (0.003, 0.03, "float"),
}


def _session_last_bar_mask(df):
    # Identifica la última barra de cada sesión: la próxima barra pertenece
    # a una fecha distinta (nuevo día) o es el final de la serie.
    dates = df.index.date
    next_date = np.roll(dates, -1)
    is_last = dates != next_date
    is_last[-1] = True
    return pd.Series(is_last, index=df.index)


def indicators(df, n_dias, umbral_tics, k_barras, max_tension):
    close = df["close"]
    volume = df["volume"]

    is_last_bar = _session_last_bar_mask(df)

    # Volumen de la última barra de cada sesión, propagado hacia adelante
    # usando solo barras ya cerradas (sin mirar al futuro).
    last_bar_volume = volume.where(is_last_bar)
    last_bar_volume_known = last_bar_volume.ffill()

    # Mediana histórica del volumen de la última barra de las n_dias
    # sesiones previas (excluyendo la sesión actual, usando shift(1) sobre
    # la serie de "últimas barras conocidas").
    median_last_vol = last_bar_volume_known.shift(1).rolling(
        window=n_dias, min_periods=max(5, n_dias // 2)
    ).median()

    # Ratio de volumen de la barra actual respecto a esa mediana histórica.
    vol_ratio = volume / median_last_vol

    # Retorno acumulado de las últimas k_barras barras ya cerradas
    # (incluye la barra actual como última barra del tramo).
    tramo_return = close / close.shift(k_barras) - 1.0

    out = pd.DataFrame(index=df.index)
    out["is_last_bar"] = is_last_bar.astype(float)
    out["vol_ratio"] = vol_ratio
    out["tramo_return"] = tramo_return
    out["median_last_vol"] = median_last_vol
    return out


def generate_signals(df, n_dias, umbral_tics, k_barras, max_tension):
    ind = indicators(df, n_dias, umbral_tics, k_barras, max_tension)

    is_last_bar = ind["is_last_bar"] > 0.5
    vol_ratio = ind["vol_ratio"]
    tramo_return = ind["tramo_return"]

    volumen_bajo = vol_ratio < umbral_tics
    sin_panico = tramo_return >= -max_tension

    entries = (is_last_bar & volumen_bajo & sin_panico).fillna(False)

    # Salida: primera barra de la sesión siguiente, es decir, la barra
    # inmediatamente posterior a cualquier última barra de sesión (no solo
    # a las que generaron entrada), capturando el tramo close-to-open
    # íntegro para toda posición abierta.
    is_last_bar_prev = is_last_bar.shift(1).fillna(False)
    exits = is_last_bar_prev

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits