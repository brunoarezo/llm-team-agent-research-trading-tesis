import pandas as pd
import numpy as np

PARAM_SPACE = {
    "squeeze_n": (5, 40, "int"),      # nro de barras que definen el rango de compresion / nivel de ruptura
    "comp_mult": (0.3, 1.2, "float"), # multiplo de la mediana de rango (200 barras) que define "comprimido"
    "exit_ma": (5, 50, "int"),        # periodo de la media movil de salida
    "hold_max": (5, 80, "int"),       # maximo de barras en la posicion antes de salir por tiempo
}


def indicators(df, squeeze_n, comp_mult, exit_ma, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Rango de las ultimas squeeze_n barras (incluye la barra actual, ya cerrada)
    range_win = high.rolling(squeeze_n).max() - low.rolling(squeeze_n).min()

    # Mediana de ese mismo rango sobre 200 barras (solo pasado, min_periods evita ventana llena obligatoria)
    median_range = range_win.rolling(200, min_periods=squeeze_n * 2).median()

    # Ratio de compresion: < comp_mult implica squeeze
    comp_ratio = range_win / median_range

    # Nivel de ruptura: maximo de high de las squeeze_n barras PREVIAS a la actual (sin la barra actual)
    breakout_level = high.shift(1).rolling(squeeze_n).max()

    # Media movil de salida
    sma_exit = close.rolling(exit_ma).mean()

    out = pd.DataFrame(
        {
            "range_win": range_win,
            "median_range": median_range,
            "comp_ratio": comp_ratio,
            "breakout_level": breakout_level,
            "sma_exit": sma_exit,
        },
        index=df.index,
    )
    return out


def generate_signals(df, squeeze_n, comp_mult, exit_ma, hold_max):
    ind = indicators(df, squeeze_n, comp_mult, exit_ma, hold_max)
    close = df["close"]

    # Estado de compresion en cada barra cerrada
    compressed = ind["comp_ratio"] < comp_mult
    compressed = compressed.fillna(False)

    # La barra previa debe haber estado comprimida (squeeze confirmado antes de la ruptura)
    was_compressed = compressed.shift(1).fillna(False)

    # Ruptura confirmada por CIERRE por encima del maximo de las squeeze_n barras previas
    breakout = close > ind["breakout_level"]
    breakout = breakout.fillna(False)

    entries = (was_compressed & breakout).fillna(False)
    entries = entries.astype(bool)

    # Barras transcurridas desde la ultima entrada (para la salida por tiempo maximo)
    entry_group = entries.cumsum()
    bars_since_entry = df.groupby(entry_group).cumcount()

    hold_exit = bars_since_entry >= hold_max
    ma_exit = (close < ind["sma_exit"]).fillna(False)

    exits = (ma_exit | hold_exit).astype(bool)

    return entries, exits