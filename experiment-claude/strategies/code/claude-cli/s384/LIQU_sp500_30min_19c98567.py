import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_barras": (5, 30, "int"),
    "vol_mult": (1.2, 3.0, "float"),
    "vol_ventana": (10, 40, "int"),
    "ma_estructura": (30, 150, "int"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, rango_barras, vol_mult, vol_ventana, ma_estructura, hold_bars):
    low = df["low"]
    high = df["high"]
    close = df["close"]
    volume = df["volume"]

    # Minimo del rango previo (excluye la barra actual)
    rolling_min_prev = low.shift(1).rolling(rango_barras).min()

    # Media de volumen previa (excluye la barra actual)
    vol_media_prev = volume.shift(1).rolling(vol_ventana).mean()

    # Punto medio de la barra actual
    midpoint = (high + low) / 2.0

    # SMA de estructura
    sma_estructura = close.rolling(ma_estructura).mean()

    # ATR(14)
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()

    sweep = (low < rolling_min_prev).astype(float)
    vol_ratio = volume / vol_media_prev
    absorption = (close > midpoint).astype(float)
    bullish_structure = (close > sma_estructura).astype(float)

    out = pd.DataFrame({
        "rolling_min_prev": rolling_min_prev,
        "vol_media_prev": vol_media_prev,
        "vol_ratio": vol_ratio,
        "midpoint": midpoint,
        "sma_estructura": sma_estructura,
        "atr14": atr14,
        "sweep": sweep,
        "absorption": absorption,
        "bullish_structure": bullish_structure,
    }, index=df.index)

    return out


def generate_signals(df, rango_barras, vol_mult, vol_ventana, ma_estructura, hold_bars):
    ind = indicators(df, rango_barras, vol_mult, vol_ventana, ma_estructura, hold_bars)

    low = df["low"]
    high = df["high"]
    close = df["close"]

    sweep = low < ind["rolling_min_prev"]
    vol_expansion = ind["vol_ratio"] > vol_mult
    absorption = close > ind["midpoint"]
    bullish_structure = close > ind["sma_estructura"]

    valid = ind["rolling_min_prev"].notna() & ind["vol_media_prev"].notna() & ind["sma_estructura"].notna() & ind["atr14"].notna()

    entries_raw = sweep & vol_expansion & absorption & bullish_structure & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_high = np.nan
    entry_low = np.nan
    atr_at_entry = np.nan

    entries_arr = entries_raw.values
    close_arr = close.values
    high_arr = high.values
    low_arr = low.values
    atr_arr = ind["atr14"].values

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                entry_idx = i
                entry_high = high_arr[i]
                entry_low = low_arr[i]
                atr_at_entry = atr_arr[i]
                entries_out[i] = True
        else:
            bars_held = i - entry_idx
            stop_level = entry_low - 0.5 * atr_at_entry if not np.isnan(atr_at_entry) else -np.inf
            take_profit = close_arr[i] > entry_high
            time_exit = bars_held >= hold_bars
            stop_hit = close_arr[i] < stop_level

            if take_profit or time_exit or stop_hit:
                exits_out[i] = True
                in_position = False
                entry_idx = -1
                entry_high = np.nan
                entry_low = np.nan
                atr_at_entry = np.nan

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits