import pandas as pd
import numpy as np

PARAM_SPACE = {
    "c": (2, 8, "int"),
    "f": (0.3, 1.2, "float"),
    "n": (10, 60, "int"),
    "n_ma": (10, 80, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, c, f, n, n_ma, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    down_close = (close < close.shift(1)).astype(int)
    # número de cierres bajistas consecutivos terminando en la barra actual
    consec_down = down_close.groupby(
        (down_close != down_close.shift(1)).cumsum()
    ).cumsum()
    consec_down = consec_down.where(down_close == 1, 0)

    rng = high - low
    median_rng = rng.rolling(n, min_periods=n).median()
    median_vol = volume.rolling(n, min_periods=n).median()

    ma_close = close.rolling(n_ma, min_periods=n_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["consec_down"] = consec_down
    out["range"] = rng
    out["median_range"] = median_rng
    out["range_ratio"] = rng / median_rng
    out["volume"] = volume
    out["median_volume"] = median_vol
    out["ma_close"] = ma_close
    return out


def generate_signals(df, c, f, n, n_ma, hold_max):
    ind = indicators(df, c, f, n, n_ma, hold_max)
    close = df["close"]

    cascade = ind["consec_down"] >= c
    tight_range = ind["range"] < f * ind["median_range"]
    low_volume = ind["volume"] < ind["median_volume"]

    entries = cascade & tight_range & low_volume
    entries = entries.fillna(False)

    n_bars = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    for i in range(n_bars):
        if not in_position:
            if entries.iloc[i]:
                in_position = True
                entry_idx = i
        else:
            ma_val = ind["ma_close"].iloc[i]
            time_exit = (i - entry_idx) >= hold_max
            ma_exit = (not np.isnan(ma_val)) and (close.iloc[i] > ma_val)
            if ma_exit or time_exit:
                exits.iloc[i] = True
                in_position = False
                # evitar entrada y salida en la misma barra
                entries.iloc[i] = False

    return entries, exits