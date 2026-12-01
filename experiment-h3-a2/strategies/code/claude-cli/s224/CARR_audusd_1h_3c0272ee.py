import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (14, 23, "int"),
    "atr_n": (5, 30, "int"),
    "umbral_contraccion": (0.3, 1.0, "float"),
    "ma_lenta": (20, 200, "int"),
    "hold_bars": (4, 24, "int"),
}


def indicators(df, hora_entrada, atr_n, umbral_contraccion, ma_lenta, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Rango verdadero medio de las últimas atr_n barras, usando solo barras
    # ya cerradas antes de la barra de entrada (shift(1)).
    atr_avg = tr.rolling(atr_n).mean()
    atr_avg_closed = atr_avg.shift(1)

    # Mediana de las últimas 100 observaciones de ese ATR medio (también
    # referida a barras ya cerradas).
    atr_median_100 = atr_avg_closed.rolling(100).median()

    # Ratio de contracción: <1 => rango actual por debajo de su mediana.
    ratio_contraccion = atr_avg_closed / atr_median_100

    ma_slow = close.rolling(ma_lenta).mean()
    ma_slow_closed = ma_slow.shift(1)
    close_closed = close.shift(1)
    dist_close_ma = close_closed - ma_slow_closed

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr_avg_closed": atr_avg_closed,
            "atr_median_100": atr_median_100,
            "ratio_contraccion": ratio_contraccion,
            "umbral_contraccion_nivel": pd.Series(umbral_contraccion, index=df.index),
            "ma_slow_closed": ma_slow_closed,
            "close_closed": close_closed,
            "dist_close_ma": dist_close_ma,
            "hour": hour,
            "hora_entrada_nivel": pd.Series(hora_entrada, index=df.index),
            "hold_bars_nivel": pd.Series(hold_bars, index=df.index),
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, atr_n, umbral_contraccion, ma_lenta, hold_bars):
    ind = indicators(
        df,
        hora_entrada=hora_entrada,
        atr_n=atr_n,
        umbral_contraccion=umbral_contraccion,
        ma_lenta=ma_lenta,
        hold_bars=hold_bars,
    )

    is_entry_hour = ind["hour"] == hora_entrada
    contraccion = ind["atr_avg_closed"] < (ind["atr_median_100"] * umbral_contraccion)
    tendencia_alcista = ind["close_closed"] > ind["ma_slow_closed"]

    entries = (is_entry_hour & contraccion & tendencia_alcista).fillna(False).astype(bool)

    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits