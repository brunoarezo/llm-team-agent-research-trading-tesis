import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_rango": (1.2, 3.0, "float"),
    "rango_n": (5, 30, "int"),
    "frac_mecha": (0.3, 0.9, "float"),
    "k_vol": (1.1, 3.0, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, k_rango, rango_n, frac_mecha, k_vol, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rng = high - low
    avg_rng = rng.rolling(window=rango_n, min_periods=rango_n).mean()
    avg_vol = volume.rolling(window=rango_n, min_periods=rango_n).mean()

    range_ratio = rng / avg_rng.replace(0, np.nan)
    volume_ratio = volume / avg_vol.replace(0, np.nan)

    rng_safe = rng.replace(0, np.nan)
    recovery_frac = (close - low) / rng_safe

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["avg_range"] = avg_rng
    out["range_ratio"] = range_ratio
    out["avg_volume"] = avg_vol
    out["volume_ratio"] = volume_ratio
    out["recovery_frac"] = recovery_frac
    return out


def generate_signals(df, k_rango, rango_n, frac_mecha, k_vol, hold_bars):
    ind = indicators(df, k_rango, rango_n, frac_mecha, k_vol, hold_bars)

    expansion = (ind["range_ratio"] > k_rango).fillna(False)
    bearish = df["close"] < df["open"]
    recovered = (ind["recovery_frac"] > frac_mecha).fillna(False)
    vol_spike = (ind["volume_ratio"] > k_vol).fillna(False)

    raw_signal = (expansion & bearish & recovered & vol_spike).values

    high = df["high"].values
    close = df["close"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    signal_high = np.nan
    bars_held = 0
    hold_bars_int = int(hold_bars)

    for i in range(n):
        if in_position:
            bars_held += 1
            if close[i] > signal_high or bars_held >= hold_bars_int:
                exits[i] = True
                in_position = False
        else:
            if i > 0 and raw_signal[i - 1]:
                entries[i] = True
                in_position = True
                signal_high = high[i - 1]
                bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s