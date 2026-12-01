import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "lookback_n": (20, 150, "int"),
    "compr_pct": (0.05, 0.5, "float"),
    "breakout_n": (5, 40, "int"),
    "vol_mult": (1.0, 3.0, "float"),
}


def indicators(df, atr_n, lookback_n, compr_pct, breakout_n, vol_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n).mean()

    # Umbral de compresión: percentil compr_pct del ATR de las lookback_n
    # barras PREVIAS (excluye la barra actual mediante shift(1)).
    atr_threshold = atr.shift(1).rolling(lookback_n).quantile(compr_pct)
    compression = (atr < atr_threshold).astype(float)

    # Canal de ruptura calculado con las breakout_n barras previas.
    breakout_high = high.shift(1).rolling(breakout_n).max()
    breakout_low = low.shift(1).rolling(breakout_n).min()

    # Media de volumen de tics de las lookback_n barras previas.
    vol_ma = volume.shift(1).rolling(lookback_n).mean()
    vol_ratio = volume / vol_ma

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_threshold"] = atr_threshold
    out["compression"] = compression
    out["breakout_high"] = breakout_high
    out["breakout_low"] = breakout_low
    out["vol_ma"] = vol_ma
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, atr_n, lookback_n, compr_pct, breakout_n, vol_mult):
    ind = indicators(df, atr_n, lookback_n, compr_pct, breakout_n, vol_mult)
    close = df["close"]
    volume = df["volume"]

    # La compresión debe estar presente en la barra ANTERIOR a la ruptura.
    compression_prev = ind["compression"].shift(1)

    raw_entry = (
        (close > ind["breakout_high"])
        & (compression_prev == 1.0)
        & (volume > vol_mult * ind["vol_ma"])
        & ind["breakout_high"].notna()
        & ind["vol_ma"].notna()
        & compression_prev.notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    breakout_low_vals = ind["breakout_low"].to_numpy()
    raw_entry_vals = raw_entry.to_numpy()
    close_vals = close.to_numpy()

    max_hold = 60
    in_position = False
    entry_i = -1

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_i = i
        else:
            bl = breakout_low_vals[i]
            timeout = (i - entry_i) >= max_hold
            channel_stop = (not np.isnan(bl)) and (close_vals[i] < bl)
            if channel_stop or timeout:
                exits.iloc[i] = True
                in_position = False
                entry_i = -1

    return entries, exits