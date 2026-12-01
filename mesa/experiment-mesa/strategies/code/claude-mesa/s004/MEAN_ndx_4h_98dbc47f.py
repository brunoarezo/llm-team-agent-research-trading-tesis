import pandas as pd
import numpy as np

PARAM_SPACE = {
    "tight_mult": (1.0, 6.0, "float"),
    "exit_frac": (0.1, 1.5, "float"),
    "hold_max": (5, 80, "int"),
}

_BAND_LEN = 20
_RANGE_MED_LEN = 50
_LOWER_FRAC = 0.15


def indicators(df, tight_mult, exit_frac, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    # Banda de las 20 barras PREVIAS (no incluye la actual) -> shift(1) antes del rolling
    hh = high.shift(1).rolling(_BAND_LEN, min_periods=_BAND_LEN).max()
    ll = low.shift(1).rolling(_BAND_LEN, min_periods=_BAND_LEN).min()
    W = hh - ll

    rng = high - low
    # mediana del rango de las ultimas 50 barras, sin incluir la actual
    m = rng.shift(1).rolling(_RANGE_MED_LEN, min_periods=_RANGE_MED_LEN).median()

    is_compressed = (W <= tight_mult * m).astype(float)
    lower_threshold = ll + _LOWER_FRAC * W
    in_lower_zone = (close <= lower_threshold).astype(float)
    not_shock = (rng <= m).astype(float)
    not_down_streak = ((close > open_) | (close >= close.shift(1))).astype(float)

    hour = pd.Series(df.index.hour, index=df.index)
    not_midnight = (hour != 0).astype(float)

    raw_signal = (
        (is_compressed > 0)
        & (in_lower_zone > 0)
        & (not_shock > 0)
        & (not_down_streak > 0)
        & (not_midnight > 0)
    ).astype(float)

    out = pd.DataFrame(
        {
            "hh": hh,
            "ll": ll,
            "W": W,
            "m": m,
            "rng": rng,
            "lower_threshold": lower_threshold,
            "is_compressed": is_compressed,
            "in_lower_zone": in_lower_zone,
            "not_shock": not_shock,
            "not_down_streak": not_down_streak,
            "not_midnight": not_midnight,
            "raw_signal": raw_signal,
        },
        index=df.index,
    )
    return out


def generate_signals(df, tight_mult, exit_frac, hold_max):
    ind = indicators(df, tight_mult, exit_frac, hold_max)

    n = len(df)
    close = df["close"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    hour = df.index.hour.to_numpy()
    cond_entry = ind["raw_signal"].to_numpy(dtype=float) > 0
    W_vals = ind["W"].to_numpy(dtype=float)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    pending_exit = False
    entry_idx = -1
    entry_price = np.nan
    entry_low = np.nan
    W_frozen = np.nan

    for i in range(n):
        if in_pos:
            if pending_exit:
                exits[i] = True
                in_pos = False
                pending_exit = False
            else:
                bars_held = i - entry_idx
                stop_hit = close[i] < entry_low
                target_hit = close[i] >= entry_price + exit_frac * W_frozen
                time_hit = bars_held >= hold_max

                if stop_hit or target_hit or time_hit:
                    if hour[i] == 0:
                        pending_exit = True
                    else:
                        exits[i] = True
                        in_pos = False

        if (not in_pos) and (not exits[i]) and cond_entry[i] and not np.isnan(W_vals[i]):
            entries[i] = True
            in_pos = True
            entry_idx = i
            entry_price = close[i]
            entry_low = low[i]
            W_frozen = W_vals[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s