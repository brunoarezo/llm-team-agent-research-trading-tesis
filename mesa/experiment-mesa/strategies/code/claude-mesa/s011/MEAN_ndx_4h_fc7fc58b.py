import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w_level": (2, 14, "int"),
    "depth_atr": (0.05, 0.75, "float"),
    "target_atr": (0.4, 1.7, "float"),
    "hold_max": (4, 20, "int"),
}


def _subserie_mask(df):
    hours = df.index.hour
    return (hours == 12) | (hours == 16) | (hours == 20)


def indicators(df, w_level, depth_atr, target_atr, hold_max):
    mask = _subserie_mask(df)
    sub = df.loc[mask]

    low_sub = sub["low"]
    high_sub = sub["high"]
    range_sub = high_sub - low_sub

    # level_t y scale_t usan SOLO las w_level barras de la subserie ANTERIORES a t:
    # rolling(w_level) incluye la barra actual; el shift(1) la excluye.
    level_sub = low_sub.rolling(window=w_level, min_periods=w_level).min().shift(1)
    scale_sub = range_sub.rolling(window=w_level, min_periods=w_level).mean().shift(1)

    threshold_sub = level_sub - depth_atr * scale_sub
    breach_sub = threshold_sub - low_sub  # >=0 significa perforacion del suelo

    valid_sub = scale_sub.notna() & (scale_sub > 0) & level_sub.notna()
    breach_sub = breach_sub.where(valid_sub, np.nan)

    level = level_sub.reindex(df.index)
    scale = scale_sub.reindex(df.index)
    threshold = threshold_sub.reindex(df.index)
    breach = breach_sub.reindex(df.index)

    out = pd.DataFrame(
        {
            "level": level,
            "scale": scale,
            "threshold": threshold,
            "breach": breach,
        },
        index=df.index,
    )
    return out


def generate_signals(df, w_level, depth_atr, target_atr, hold_max):
    ind = indicators(df, w_level, depth_atr, target_atr, hold_max)

    n = len(df)
    hours = df.index.hour.values
    close = df["close"].values

    breach = ind["breach"].values
    scale_vals = ind["scale"].values

    raw_signal = np.where(np.isnan(breach), False, breach >= 0.0)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    entry_u = 0.0
    bars_held = 0
    pending_exit = False

    for i in range(n):
        if in_position:
            bars_held += 1
            c = close[i]
            cond_a = c >= entry_price + target_atr * entry_u
            cond_b = bars_held >= hold_max
            cond_c = c <= entry_price - 1.5 * entry_u

            if pending_exit or cond_a or cond_b or cond_c:
                if hours[i] == 0:
                    # la barra de 00:00 no es operable: se traslada la liquidacion
                    pending_exit = True
                else:
                    exits[i] = True
                    in_position = False
                    pending_exit = False
                    entry_price = 0.0
                    entry_u = 0.0
                    bars_held = 0
        else:
            if raw_signal[i] and not math.isnan(scale_vals[i]) and scale_vals[i] > 0:
                entries[i] = True
                in_position = True
                entry_price = close[i]
                entry_u = scale_vals[i]
                bars_held = 0
                pending_exit = False

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s