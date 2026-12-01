import pandas as pd
import numpy as np

PARAM_SPACE = {
    "comp_n": (10, 60, "int"),
    "comp_umbral": (0.15, 0.9, "float"),
    "atr_n": (50, 200, "int"),
    "stop_atr": (1.0, 6.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, comp_n, comp_umbral, atr_n, stop_atr, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    atr_long = _atr(df, atr_n)
    atr_short = _atr(df, 20)

    range_n = high.rolling(comp_n, min_periods=comp_n).max() - low.rolling(comp_n, min_periods=comp_n).min()
    compression_ratio = range_n / atr_long

    is_compressed = compression_ratio < comp_umbral

    # Máximo de las comp_n barras PREVIAS a la barra actual (excluye la actual)
    prior_high = high.shift(1).rolling(comp_n, min_periods=comp_n).max()

    out = pd.DataFrame(index=df.index)
    out["atr_long"] = atr_long
    out["atr_short"] = atr_short
    out["range_n"] = range_n
    out["compression_ratio"] = compression_ratio
    out["is_compressed"] = is_compressed.astype(float)
    out["prior_high"] = prior_high
    out["close"] = close
    return out


def generate_signals(df, comp_n, comp_umbral, atr_n, stop_atr, hold_max):
    ind = indicators(df, comp_n, comp_umbral, atr_n, stop_atr, hold_max)

    close = df["close"]
    # Compresión activa en la barra cerrada anterior (dato ya conocido al abrir la actual)
    compressed_prev = ind["is_compressed"].shift(1).fillna(0).astype(bool)
    breakout = close > ind["prior_high"]

    entries = compressed_prev & breakout
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    entry_idx = -1
    trail_max = np.nan

    close_vals = close.values
    high_vals = df["high"].values
    atr_short_vals = ind["atr_short"].values
    entries_vals = entries.values

    for i in range(n):
        if in_pos:
            # actualizar máximo alcanzado desde la entrada (incluyendo la barra actual)
            if np.isnan(trail_max):
                trail_max = high_vals[i]
            else:
                trail_max = max(trail_max, high_vals[i])

            atr_val = atr_short_vals[i]
            stop_hit = False
            if not np.isnan(atr_val):
                stop_level = trail_max - stop_atr * atr_val
                if close_vals[i] < stop_level:
                    stop_hit = True

            time_hit = (i - entry_idx) >= hold_max

            if stop_hit or time_hit:
                exits.iloc[i] = True
                in_pos = False
                entry_idx = -1
                trail_max = np.nan
                continue

        if (not in_pos) and entries_vals[i]:
            in_pos = True
            entry_idx = i
            trail_max = high_vals[i]

    return entries, exits