import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "atr_n": (7, 30, "int"),
    "range_mult": (0.8, 2.5, "float"),
    "exit_n": (5, 30, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, donchian_n, atr_n, range_mult, exit_n, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr = _true_range(df)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    # Máximo de las N barras previas, excluyendo la barra en curso
    donchian_high = high.shift(1).rolling(window=donchian_n, min_periods=donchian_n).max()
    # Mínimo de las exit_n barras previas para la salida, excluyendo la barra en curso
    donchian_low_exit = low.shift(1).rolling(window=exit_n, min_periods=exit_n).min()

    atr_prev = atr.shift(1)
    range_threshold = range_mult * atr_prev

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["range_threshold"] = range_threshold
    out["stop_level"] = close - stop_atr * atr_prev
    return out


def generate_signals(df, donchian_n, atr_n, range_mult, exit_n, stop_atr):
    ind = indicators(df, donchian_n, atr_n, range_mult, exit_n, stop_atr)

    close = df["close"]

    breakout_cond = close > ind["donchian_high"]
    expansion_cond = ind["true_range"] > ind["range_threshold"]

    entries = (breakout_cond & expansion_cond).fillna(False)

    donchian_exit_cond = close < ind["donchian_low_exit"]

    # Stop de volatilidad: se calcula sobre el precio de entrada real,
    # rastreando la última entrada activa (sin usar información futura).
    entry_price = pd.Series(np.where(entries, close, np.nan), index=df.index).ffill()
    atr_at_entry = pd.Series(np.where(entries, ind["atr_prev"], np.nan), index=df.index).ffill()
    stop_level = entry_price - stop_atr * atr_at_entry
    stop_cond = (close < stop_level).fillna(False)

    exits = (donchian_exit_cond.fillna(False) | stop_cond).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits