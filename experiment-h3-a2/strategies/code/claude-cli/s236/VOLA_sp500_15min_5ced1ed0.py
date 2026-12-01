import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (50, 150, "int"),
    "vol_ratio": (0.3, 0.9, "float"),
    "compress_bars": (2, 8, "int"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, lookback, vol_ratio, compress_bars, hold_bars):
    volume = df["volume"]

    median_vol = volume.rolling(lookback, min_periods=lookback).median()
    is_low_vol = volume < (vol_ratio * median_vol)

    # Cuenta de barras consecutivas de baja actividad terminando en la barra actual
    grp = (~is_low_vol).cumsum()
    consec_low_vol = is_low_vol.groupby(grp).cumcount() + 1
    consec_low_vol = consec_low_vol.where(is_low_vol, 0)

    # ¿La barra actual cierra un bloque de compresión de al menos compress_bars barras?
    block_end = consec_low_vol >= compress_bars

    # Máximo del bloque de compresión (las ultimas compress_bars barras) cuando termina el bloque
    rolling_high = df["high"].rolling(compress_bars, min_periods=compress_bars).max()
    compression_high = rolling_high.where(block_end)
    # Propagar hacia adelante el último máximo de compresión detectado hasta que se invalide/rompa
    compression_high = compression_high.ffill()

    out = pd.DataFrame(index=df.index)
    out["median_vol"] = median_vol
    out["consec_low_vol"] = consec_low_vol
    out["block_end"] = block_end.astype(float)
    out["compression_high"] = compression_high
    return out


def generate_signals(df, lookback, vol_ratio, compress_bars, hold_bars):
    ind = indicators(df, lookback, vol_ratio, compress_bars, hold_bars)
    close = df["close"]
    compression_high = ind["compression_high"]

    # Ruptura: cierre actual supera el máximo del rango de compresión,
    # y el cierre anterior NO lo superaba (evita reentradas continuas en la misma ruptura)
    prev_close = close.shift(1)
    valid_level = compression_high.notna()

    breakout = valid_level & (close > compression_high) & ~(prev_close > compression_high.shift(1).fillna(-np.inf))

    entries = breakout.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()
    level_arr = compression_high.to_numpy()

    in_position = False
    exit_at = -1
    entry_level = np.nan

    exit_flags = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            failed_breakout = close_arr[i] < entry_level
            if i >= exit_at or failed_breakout:
                exit_flags[i] = True
                in_position = False

        if entries.iloc[i] and not in_position:
            in_position = True
            entry_level = level_arr[i]
            exit_at = i + hold_bars

    exits = pd.Series(exit_flags, index=df.index)

    return entries, exits