import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_med": (10, 60, "int"),
    "k_rng": (1.2, 3.0, "float"),
    "t_max": (0.3, 0.9, "float"),
    "hold_max": (2, 20, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def indicators(df, n_med, k_rng, t_max, hold_max, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    min_p = max(3, n_med // 3)

    rango_rel = (high - low) / close

    # referencia histórica (excluye la barra actual) para no autocontaminar la mediana
    ref_rango_med = rango_rel.shift(1).rolling(window=n_med, min_periods=min_p).median()
    ref_vol_med = volume.shift(1).rolling(window=n_med, min_periods=min_p).median()

    act_rel = volume / ref_vol_med.replace(0, np.nan)

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=14, min_periods=7).mean()

    rng_threshold = k_rng * ref_rango_med
    stop_level = low - stop_atr * atr

    out = pd.DataFrame(
        {
            "rango_rel": rango_rel,
            "ref_rango_med": ref_rango_med,
            "rng_threshold": rng_threshold,
            "act_rel": act_rel,
            "ref_vol_med": ref_vol_med,
            "close_pos": close_pos,
            "atr": atr,
            "stop_level": stop_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_med, k_rng, t_max, hold_max, stop_atr):
    ind = indicators(df, n_med, k_rng, t_max, hold_max, stop_atr)

    high = df["high"].values
    low = df["low"].values
    atr = ind["atr"].values

    rango_ok = ind["rango_rel"] > (k_rng * ind["ref_rango_med"])
    act_ok = ind["act_rel"] < t_max
    close_ok = ind["close_pos"] < 0.25

    raw_entry = (rango_ok & act_ok & close_ok).fillna(False).values

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    i = 0
    while i < n:
        if raw_entry[i] and not np.isnan(atr[i]) and i < n - 1:
            entries.iloc[i] = True

            mid = (high[i] + low[i]) / 2.0
            stop_level = low[i] - stop_atr * atr[i]
            hold_end = min(i + hold_max, n - 1)

            j = i + 1
            while j < hold_end:
                if low[j] <= mid or low[j] < stop_level:
                    break
                j += 1

            exits.iloc[j] = True
            i = j + 1
        else:
            i += 1

    return entries, exits