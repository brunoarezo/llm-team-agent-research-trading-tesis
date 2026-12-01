import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (5, 30, "int"),
    "atr_n": (5, 30, "int"),
    "buffer_atr": (0.0, 2.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, donchian_n, atr_n, buffer_atr, hold_max):
    donchian_low = df["low"].rolling(donchian_n, min_periods=donchian_n).min()
    atr = _atr(df, atr_n)
    floor_level = donchian_low + buffer_atr * atr
    low_delta = df["low"] - df["low"].shift(1)
    close_vs_floor = df["close"] - floor_level
    donchian_low_prev = donchian_low.shift(1)
    close_vs_prev_floor = df["close"] - donchian_low_prev

    out = pd.DataFrame(index=df.index)
    out["donchian_low"] = donchian_low
    out["atr"] = atr
    out["floor_level"] = floor_level
    out["low_delta"] = low_delta
    out["close_vs_floor"] = close_vs_floor
    out["donchian_low_prev"] = donchian_low_prev
    out["close_vs_prev_floor"] = close_vs_prev_floor
    return out


def generate_signals(df, donchian_n, atr_n, buffer_atr, hold_max):
    ind = indicators(df, donchian_n, atr_n, buffer_atr, hold_max)

    # Entrada: precio despegado del suelo del canal (Donchian low + buffer ATR)
    # y estructura de mínimos ascendente, todo con datos de la barra ya cerrada.
    above_floor = df["close"] > ind["floor_level"]
    rising_low = df["low"] > df["low"].shift(1)
    entries = (above_floor & rising_low).fillna(False)

    # Salida por ruptura de estructura: close por debajo del mínimo de las
    # últimas donchian_n barras, desplazado una barra (no usa la barra actual
    # en el propio umbral de ruptura).
    structure_break = (df["close"] < ind["donchian_low_prev"]).fillna(False)

    # Salida por tiempo máximo en posición: se cuenta el número de barras
    # desde la última entrada usando solo información pasada/presente.
    n = len(df)
    entry_positions = np.where(entries.values, np.arange(n), np.nan)
    last_entry_idx = pd.Series(entry_positions, index=df.index).ffill()
    bars_since_entry = np.arange(n) - last_entry_idx.values
    time_exit = pd.Series(
        (bars_since_entry >= hold_max) & last_entry_idx.notna().values,
        index=df.index,
    )

    exits = (structure_break | time_exit).fillna(False)

    return entries, exits