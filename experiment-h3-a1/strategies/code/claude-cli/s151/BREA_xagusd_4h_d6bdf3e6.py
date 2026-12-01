import pandas as pd
import numpy as np

PARAM_SPACE = {
    "break_n": (10, 80, "int"),
    "comp_q": (0.3, 1.0, "float"),
    "exit_ma": (5, 60, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def indicators(df, break_n, comp_q, exit_ma, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Máximo de sesión de las últimas break_n barras, excluyendo la barra actual.
    breakout_level = high.rolling(break_n).max().shift(1)

    # Compresión de volatilidad: std de retornos log de 30 barras vs su mediana de 250 barras.
    log_ret = np.log(close / close.shift(1))
    vol_30 = log_ret.rolling(30).std()
    vol_median_250 = vol_30.rolling(250).median()
    compression_threshold = comp_q * vol_median_250

    # ATR de 14 barras (causal, sin adelantar información).
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    # Media móvil de salida.
    exit_ma_series = close.rolling(exit_ma).mean()

    out = pd.DataFrame(
        {
            "breakout_level": breakout_level,
            "vol_30": vol_30,
            "vol_median_250": vol_median_250,
            "compression_threshold": compression_threshold,
            "atr14": atr14,
            "exit_ma": exit_ma_series,
        },
        index=df.index,
    )
    return out


def generate_signals(df, break_n, comp_q, exit_ma, stop_atr):
    ind = indicators(df, break_n, comp_q, exit_ma, stop_atr)
    close = df["close"]

    # La compresión se mide en la barra anterior a la ruptura.
    vol_prev = ind["vol_30"].shift(1)
    threshold_prev = ind["compression_threshold"].shift(1)

    entries = (close > ind["breakout_level"]) & (vol_prev < threshold_prev)
    entries = entries.fillna(False)

    # Precio de entrada causal: último cierre en el que hubo señal de entrada.
    entry_price = close.where(entries).ffill()
    stop_level = entry_price - stop_atr * ind["atr14"]

    exits = (close < ind["exit_ma"]) | (close < stop_level)
    exits = exits.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits