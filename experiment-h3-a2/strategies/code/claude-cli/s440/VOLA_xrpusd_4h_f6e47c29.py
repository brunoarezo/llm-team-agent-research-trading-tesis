import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_len": (10, 80, "int"),
    "entry_z": (1.0, 4.0, "float"),
    "vol_mult": (0.8, 3.0, "float"),
    "trail_sigma": (0.5, 4.0, "float"),
    "max_bars": (4, 60, "int"),
}


def indicators(df, vol_len, entry_z, vol_mult, trail_sigma, max_bars):
    close = df["close"]
    volume = df["volume"]

    log_ret = np.log(close / close.shift(1))

    # Volatilidad realizada (sigma) usando retornos pasados hasta la barra cerrada
    # (sigma de la barra actual calculada con datos previos a esta barra, shift(1))
    sigma = log_ret.shift(1).rolling(window=vol_len, min_periods=vol_len).std()

    vol_avg = volume.shift(1).rolling(window=vol_len, min_periods=vol_len).mean()

    z_score = log_ret / sigma
    vol_ratio = volume / vol_avg

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["sigma"] = sigma
    out["vol_avg"] = vol_avg
    out["z_score"] = z_score
    out["vol_ratio"] = vol_ratio
    out["entry_z_thresh"] = entry_z
    out["vol_mult_thresh"] = vol_mult
    out["trail_sigma"] = trail_sigma
    out["max_bars"] = max_bars
    return out


def generate_signals(df, vol_len, entry_z, vol_mult, trail_sigma, max_bars):
    close = df["close"]
    volume = df["volume"]
    n = len(df)

    log_ret = np.log(close / close.shift(1))
    sigma = log_ret.shift(1).rolling(window=vol_len, min_periods=vol_len).std()
    vol_avg = volume.shift(1).rolling(window=vol_len, min_periods=vol_len).mean()

    shock_cond = (log_ret > entry_z * sigma) & (volume > vol_mult * vol_avg)
    shock_cond = shock_cond.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    sigma_vals = sigma.values
    shock_vals = shock_cond.values

    in_position = False
    entry_idx = -1
    running_max_close = -np.inf

    for i in range(n):
        if in_position:
            # Actualizar máximo de cierres desde la entrada (inclusive barra actual)
            if close_vals[i] > running_max_close:
                running_max_close = close_vals[i]

            cur_sigma = sigma_vals[i]
            trail_hit = False
            if not np.isnan(cur_sigma):
                trail_level = running_max_close * math.exp(-trail_sigma * cur_sigma)
                if close_vals[i] < trail_level:
                    trail_hit = True

            bars_held = i - entry_idx
            time_hit = bars_held >= max_bars

            if trail_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                running_max_close = -np.inf
            continue

        # No en posición: evaluar entrada en esta barra
        if shock_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            running_max_close = close_vals[i]

    return entries, exits