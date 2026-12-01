import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_sigma": (1.5, 4.0, "float"),
    "vol_n": (10, 60, "int"),
    "vol_mult": (1.3, 4.0, "float"),
    "sma_largo": (50, 300, "int"),
    "hold_max": (3, 48, "int"),
}


def indicators(df, k_sigma, vol_n, vol_mult, sma_largo, hold_max):
    close = df["close"]
    volume = df["volume"]

    ret = close.pct_change()
    ret_std = ret.rolling(vol_n, min_periods=vol_n).std()
    vol_mean = volume.rolling(vol_n, min_periods=vol_n).mean()
    sma_long = close.rolling(sma_largo, min_periods=sma_largo).mean()

    drop_threshold = -k_sigma * ret_std
    vol_threshold = vol_mult * vol_mean

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["drop_threshold"] = drop_threshold
    out["vol_mean"] = vol_mean
    out["vol_threshold"] = vol_threshold
    out["sma_long"] = sma_long
    out["bull_regime"] = (close > sma_long).astype(float)
    out["cascade_signature"] = (
        (ret < drop_threshold) & (volume > vol_threshold)
    ).astype(float)
    return out


def generate_signals(df, k_sigma, vol_n, vol_mult, sma_largo, hold_max):
    close = df["close"]
    volume = df["volume"]
    n = len(df)

    ret = close.pct_change()
    ret_std = ret.rolling(vol_n, min_periods=vol_n).std()
    vol_mean = volume.rolling(vol_n, min_periods=vol_n).mean()
    sma_long = close.rolling(sma_largo, min_periods=sma_largo).mean()

    raw_signal = (
        (ret < -k_sigma * ret_std)
        & (volume > vol_mult * vol_mean)
        & (close > sma_long)
    ).fillna(False).to_numpy()

    close_vals = close.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    ref_close = np.nan
    bars_held = 0

    for i in range(n):
        if not in_position:
            if raw_signal[i]:
                entries[i] = True
                in_position = True
                # close de la barra anterior a la entrada (referencia de salida)
                ref_close = close_vals[i - 1] if i > 0 else close_vals[i]
                bars_held = 0
        else:
            bars_held += 1
            recovered = close_vals[i] >= ref_close
            timed_out = bars_held >= hold_max
            if recovered or timed_out:
                exits[i] = True
                in_position = False
                ref_close = np.nan
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits