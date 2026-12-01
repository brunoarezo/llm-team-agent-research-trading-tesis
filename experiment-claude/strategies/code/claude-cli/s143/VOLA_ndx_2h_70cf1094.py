import pandas as pd
import numpy as np

PARAM_SPACE = {
    "nr_n": (3, 15, "int"),        # nº de barras para definir contracción de rango y nivel de ruptura
    "vol_n": (5, 40, "int"),       # nº de barras para la media de volumen (tics) de referencia
    "mult_tics": (1.0, 3.0, "float"),  # múltiplo de la media de volumen exigido en la barra de ruptura
    "hold_bars": (2, 20, "int"),   # nº de barras que se mantiene la posición como máximo
}


def indicators(df, nr_n, vol_n, mult_tics, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango = high - low

    # Mínimo del rango en la ventana de nr_n barras (incluye la barra actual: es información
    # ya disponible al cierre de esa barra, no futura).
    rango_min_nr_n = rango.rolling(nr_n, min_periods=nr_n).min()

    # La barra actual es la de contracción si su rango es (esencialmente) el mínimo de la ventana.
    eps = 1e-9
    contraccion = (rango <= rango_min_nr_n + eps).astype(float)

    # Máximo de high y media de volumen en ventana de nr_n / vol_n barras (incluyendo la barra
    # actual); se exponen como valores continuos. El desfase para evitar mirar la propia barra
    # de ruptura se aplica en generate_signals.
    high_max_nr_n = high.rolling(nr_n, min_periods=nr_n).max()
    vol_media_vol_n = volume.rolling(vol_n, min_periods=vol_n).mean()

    # Nivel de invalidación: low de la barra inmediatamente anterior, útil solo cuando esa
    # barra fue de contracción (se filtra en generate_signals).
    low_prev = low.shift(1)

    ratio_vol = volume / vol_media_vol_n

    out = pd.DataFrame(
        {
            "rango": rango,
            "rango_min_nr_n": rango_min_nr_n,
            "contraccion": contraccion,
            "high_max_nr_n": high_max_nr_n,
            "vol_media_vol_n": vol_media_vol_n,
            "ratio_vol": ratio_vol,
            "low_prev": low_prev,
        },
        index=df.index,
    )
    return out


def generate_signals(df, nr_n, vol_n, mult_tics, hold_bars):
    ind = indicators(df, nr_n, vol_n, mult_tics, hold_bars)

    close = df["close"]
    volume = df["volume"]

    # La barra ANTERIOR fue la barra de contracción.
    contraccion_prev = ind["contraccion"].shift(1).fillna(0).astype(bool)

    # Nivel de ruptura y de volumen de referencia calculados HASTA la barra anterior
    # (excluyendo la barra de ruptura), para no comparar el close/volumen de una barra
    # contra un máximo/media que la incluye a sí misma.
    high_max_prev = ind["high_max_nr_n"].shift(1)
    vol_media_prev = ind["vol_media_vol_n"].shift(1)

    ruptura_precio = close > high_max_prev
    expansion_tics = volume > (mult_tics * vol_media_prev)

    entradas_raw = (contraccion_prev & ruptura_precio & expansion_tics).fillna(False)

    # Nivel de invalidación asociado a cada posible entrada: low de la barra de contracción,
    # que es justo la barra anterior a la de ruptura.
    nivel_invalidacion = df["low"].shift(1)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0
    invalidacion_actual = None

    close_vals = close.values
    entradas_vals = entradas_raw.values
    nivel_vals = nivel_invalidacion.values

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            c = close_vals[i]
            invalido = (invalidacion_actual is not None) and (not np.isnan(invalidacion_actual)) and (c < invalidacion_actual)
            if invalido or barras_en_posicion >= hold_bars:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
                invalidacion_actual = None

        if (not en_posicion) and entradas_vals[i]:
            entries.iloc[i] = True
            en_posicion = True
            barras_en_posicion = 0
            invalidacion_actual = nivel_vals[i]

    return entries, exits