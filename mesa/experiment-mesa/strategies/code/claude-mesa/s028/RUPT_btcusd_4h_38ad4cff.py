import pandas as pd
import numpy as np

PARAM_SPACE = {
    "b": (0.05, 0.6, "float"),
    "c": (3.0, 12.0, "float"),
    "hold": (6, 30, "int"),
}

_WINDOW = 30
_ATR_PERIOD = 20


def indicators(df, b, c, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Techo/suelo de las 30 barras CERRADAS que terminan en t-1 (no incluyen t)
    prev_high30 = high.shift(1).rolling(_WINDOW).max()
    prev_low30 = low.shift(1).rolling(_WINDOW).min()

    # ATR20 de las 20 barras anteriores a t (ventana que termina en t-1)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(_ATR_PERIOD).mean()
    atr20_prev = atr20.shift(1)

    # Umbral de conquista del techo con colchon en ATR
    breakout_level = prev_high30 + b * atr20_prev
    conquest = close >= breakout_level

    # Guarda de cruce: la condicion debia ser falsa en t-1
    conquest_prev = conquest.shift(1).fillna(False).astype(bool)
    cross_guard = conquest & (~conquest_prev)

    # Compresion previa del rango, medida como multiplo del ATR
    compression_ratio = (prev_high30 - prev_low30) / atr20_prev
    compressed = compression_ratio <= c

    breakout_signal = cross_guard & compressed

    out = pd.DataFrame(
        {
            "prev_high30": prev_high30,
            "prev_low30": prev_low30,
            "atr20_prev": atr20_prev,
            "breakout_level": breakout_level,
            "compression_ratio": compression_ratio,
            "conquest": conquest.astype(float),
            "cross_guard": cross_guard.astype(float),
            "breakout_signal": breakout_signal.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, b, c, hold):
    ind = indicators(df, b, c, hold)
    close = df["close"]

    entries = ind["breakout_signal"].fillna(0).astype(bool)

    n = len(df)
    idx_arr = np.arange(n)

    # Indice de la ultima barra de entrada, propagado hacia adelante
    entry_idx_series = pd.Series(
        np.where(entries.values, idx_arr, np.nan), index=df.index
    ).ffill()
    has_entry = entry_idx_series.notna().values
    bars_since_entry = idx_arr - entry_idx_series.values

    # Niveles congelados en la barra de entrada (techo conquistado, precio y ATR de entrada)
    entry_h30 = ind["prev_high30"].where(entries).ffill()
    entry_price = close.where(entries).ffill()
    entry_atr = ind["atr20_prev"].where(entries).ffill()

    # (a) el techo conquistado se devuelve
    exit_a = (close.values < entry_h30.values) & has_entry

    # (b) se agotan las barras de tenencia
    exit_b = (bars_since_entry >= hold) & has_entry

    # (c) stop en 2.0 * ATR20 de entrada
    exit_c = (close.values < (entry_price.values - 2.0 * entry_atr.values)) & has_entry

    exits_mask = exit_a | exit_b | exit_c
    exits = pd.Series(exits_mask, index=df.index).fillna(False)

    entries = entries.fillna(False)

    return entries, exits