import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),
    "k_drop": (1.0, 4.0, "float"),
    "q_tick": (1.0, 3.0, "float"),
    "hold_max": (3, 48, "int"),
    "recovery_frac": (0.2, 0.8, "float"),
}


def indicators(df, n_vol, k_drop, q_tick, hold_max, recovery_frac):
    close = df["close"]
    volume = df["volume"]

    ret = close.pct_change()

    # sigma calculada sobre las n_vol barras previas, desplazada una barra
    # para no usar la barra actual en su propio cálculo
    sigma = ret.rolling(window=n_vol, min_periods=n_vol).std().shift(1)

    # volumen medio de las n_vol barras previas, desplazado una barra
    vol_mean = volume.rolling(window=n_vol, min_periods=n_vol).mean().shift(1)

    drop_threshold = -k_drop * sigma
    volume_threshold = q_tick * vol_mean

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["sigma"] = sigma
    out["drop_threshold"] = drop_threshold
    out["vol_mean"] = vol_mean
    out["volume_threshold"] = volume_threshold
    out["volume"] = volume
    return out


def generate_signals(df, n_vol, k_drop, q_tick, hold_max, recovery_frac):
    close = df["close"]
    ind = indicators(df, n_vol, k_drop, q_tick, hold_max, recovery_frac)

    ret = ind["ret"]
    sigma = ind["sigma"]

    valid = sigma.notna() & ind["vol_mean"].notna()

    drop_cond = ret <= (-k_drop * sigma)
    volume_cond = ind["volume"] > (q_tick * ind["vol_mean"])

    entries_raw = (drop_cond & volume_cond & valid).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_close = np.nan
    entry_sigma = np.nan

    close_vals = close.values
    sigma_vals = sigma.values
    entries_raw_vals = entries_raw.values

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                in_position = True
                entry_idx = i
                entry_close = close_vals[i]
                entry_sigma = sigma_vals[i]
                entries.iloc[i] = True
        else:
            bars_since_entry = i - entry_idx
            recovery_level = entry_close + recovery_frac * k_drop * entry_sigma
            recovered = (not np.isnan(recovery_level)) and (close_vals[i] > recovery_level)
            timed_out = bars_since_entry >= hold_max

            if recovered or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_close = np.nan
                entry_sigma = np.nan

    return entries, exits