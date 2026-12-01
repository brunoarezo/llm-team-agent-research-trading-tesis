import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (0.5, 4.0, "float"),
    "atr_n": (5, 30, "int"),
    "vol_mult": (1.2, 4.0, "float"),
    "vol_n": (3, 20, "int"),
}


def _session_markers(df):
    """Para cada fila, indica si es la primera o la última barra de 1h
    de su sesión (día calendario), usando solo información disponible
    dentro de ese mismo día (sin mirar hacia adelante entre días)."""
    day = pd.Series(df.index.date, index=df.index)
    is_last_bar = day.ne(day.shift(-1))   # última fila de cada día
    is_first_bar = day.ne(day.shift(1))   # primera fila de cada día
    is_last_bar.iloc[-1] = True
    is_first_bar.iloc[0] = True
    return is_first_bar.fillna(True), is_last_bar.fillna(True)


def indicators(df, k, atr_n, vol_mult, vol_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)

    is_first_bar, is_last_bar = _session_markers(df)

    # Retorno de la barra (solo usa close actual y close anterior, cerrados)
    r = close / prev_close - 1.0

    # ATR clásico calculado únicamente con barras ya cerradas
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=int(atr_n), min_periods=int(atr_n)).mean()

    # Umbral de caída expresado como retorno (ATR relativo al precio)
    threshold_return = -k * (atr / close)

    # Volumen medio de las últimas `vol_n` barras de ÚLTIMA HORA (hora contra
    # hora). Se construye la serie de volumen solo en barras de última hora,
    # se promedia con rolling y se desplaza una posición para no usar la
    # barra actual, y luego se propaga (ffill) al resto de filas.
    last_hour_volume = volume.where(is_last_bar)
    last_hour_volume_compact = last_hour_volume.dropna()
    avg_vol_last_hour_compact = (
        last_hour_volume_compact.rolling(window=int(vol_n), min_periods=int(vol_n))
        .mean()
        .shift(1)
    )
    avg_vol_last_hour = avg_vol_last_hour_compact.reindex(df.index).ffill()

    volume_ratio = volume / avg_vol_last_hour

    out = pd.DataFrame(
        {
            "return_r": r,
            "atr": atr,
            "threshold_return": threshold_return,
            "avg_vol_last_hour": avg_vol_last_hour,
            "volume_ratio": volume_ratio,
            "is_first_bar": is_first_bar.astype(float),
            "is_last_bar": is_last_bar.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, k, atr_n, vol_mult, vol_n):
    ind = indicators(df, k, atr_n, vol_mult, vol_n)

    is_last_bar = ind["is_last_bar"] > 0.5
    is_first_bar = ind["is_first_bar"] > 0.5

    drop_condition = ind["return_r"] < ind["threshold_return"]
    volume_condition = ind["volume_ratio"] > vol_mult

    entries = is_last_bar & drop_condition & volume_condition
    entries = entries.fillna(False)

    # Salida incondicional en la primera barra de cada sesión (cierra
    # cualquier posición abierta la barra anterior, sin stop ni objetivo).
    exits = is_first_bar.fillna(False)

    return entries, exits