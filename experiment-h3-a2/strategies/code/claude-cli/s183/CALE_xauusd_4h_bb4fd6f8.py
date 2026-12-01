import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_n": (10, 80, "int"),
    "atr_n": (5, 30, "int"),
    "atr_mult": (1.0, 3.0, "float"),
    "hold_bars": (3, 9, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}


def indicators(df, sma_n, atr_n, atr_mult, hold_bars, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_median100 = atr.rolling(100, min_periods=20).median()
    atr_ratio = atr / atr_median100
    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    # Rejilla horaria de las barras de 4h detectada a partir de los propios
    # timestamps (metadato de calendario, no precio): la hora mas tardia del
    # ciclo diario es la ultima barra completa del dia.
    hours = np.sort(pd.unique(df.index.hour))
    last_hour = hours[-1]
    is_last_bar_of_day = df.index.hour == last_hour

    is_thursday_last = pd.Series(is_last_bar_of_day & (df.index.dayofweek == 3), index=df.index)
    is_friday_last = pd.Series(is_last_bar_of_day & (df.index.dayofweek == 4), index=df.index)

    entry_flag = (is_thursday_last & (close > sma) & (atr_ratio <= atr_mult)).fillna(False)

    # Ventana de posicion abierta: desde la barra de entrada hasta hold_bars
    # barras despues (solo mira hacia atras, sin fuga de futuro).
    in_window = (
        entry_flag.astype(int).rolling(hold_bars + 1, min_periods=1).max().astype(bool)
    )
    post_entry = in_window & ~entry_flag

    entry_price = pd.Series(np.where(entry_flag, close, np.nan), index=df.index).ffill().where(in_window)
    entry_atr = pd.Series(np.where(entry_flag, atr, np.nan), index=df.index).ffill().where(in_window)
    stop_level = entry_price - stop_atr * entry_atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_median100"] = atr_median100
    out["atr_ratio"] = atr_ratio
    out["sma"] = sma
    out["is_thursday_last"] = is_thursday_last
    out["is_friday_last"] = is_friday_last
    out["entry_flag"] = entry_flag
    out["in_window"] = in_window
    out["post_entry"] = post_entry
    out["entry_price"] = entry_price
    out["stop_level"] = stop_level
    return out


def generate_signals(df, sma_n, atr_n, atr_mult, hold_bars, stop_atr):
    ind = indicators(df, sma_n, atr_n, atr_mult, hold_bars, stop_atr)

    entries = ind["entry_flag"].fillna(False).astype(bool)

    time_exit = entries.shift(hold_bars, fill_value=False)
    friday_exit = (ind["is_friday_last"] & ind["post_entry"]).fillna(False)
    stop_triggered = (ind["post_entry"] & (df["low"] < ind["stop_level"])).fillna(False)

    exits = (time_exit | friday_exit | stop_triggered).fillna(False)

    return entries, exits