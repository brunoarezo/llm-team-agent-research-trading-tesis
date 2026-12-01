import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_low": (5, 60, "int"),
    "mult_rng": (1.0, 4.0, "float"),
    "mult_vol": (1.0, 4.0, "float"),
    "hold_max": (3, 60, "int"),
    "close_frac": (0.4, 0.8, "float"),
}


def indicators(df, n_low, mult_rng, mult_vol, hold_max, close_frac):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    vol_ma50 = volume.rolling(50, min_periods=50).mean()
    rolling_low = low.rolling(n_low, min_periods=n_low).min()
    rng = high - low
    close_pos = (close - low) / rng.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["rng"] = rng
    out["atr"] = atr
    out["vol_ma50"] = vol_ma50
    out["rolling_low"] = rolling_low
    out["close_pos"] = close_pos

    # Vista de la barra de señal (la barra anterior a la barra de entrada actual)
    out["low_sig"] = low.shift(1)
    out["high_sig"] = high.shift(1)
    out["close_sig"] = close.shift(1)
    out["rng_sig"] = rng.shift(1)
    out["vol_sig"] = volume.shift(1)
    out["rolling_low_sig"] = rolling_low.shift(1)
    # ATR y volumen medio "dos barras atrás" respecto de la barra de señal
    # (= tres barras atrás respecto de la barra actual, que es donde se entra)
    out["atr_ref"] = atr.shift(3)
    out["volma_ref"] = vol_ma50.shift(3)

    return out


def generate_signals(df, n_low, mult_rng, mult_vol, hold_max, close_frac):
    ind = indicators(df, n_low, mult_rng, mult_vol, hold_max, close_frac)

    low_sig = ind["low_sig"]
    high_sig = ind["high_sig"]
    close_sig = ind["close_sig"]
    rng_sig = ind["rng_sig"]
    vol_sig = ind["vol_sig"]
    rolling_low_sig = ind["rolling_low_sig"]
    atr_ref = ind["atr_ref"]
    volma_ref = ind["volma_ref"]

    cond_new_low = low_sig <= rolling_low_sig
    cond_wide_range = rng_sig > (mult_rng * atr_ref)
    cond_high_volume = vol_sig > (mult_vol * volma_ref)
    cond_absorbed = close_sig > (low_sig + close_frac * rng_sig)

    raw_entries = (cond_new_low & cond_wide_range & cond_high_volume & cond_absorbed).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_arr = raw_entries.to_numpy()
    high_sig_arr = high_sig.to_numpy()
    low_sig_arr = low_sig.to_numpy()
    close_arr = df["close"].to_numpy()

    in_position = False
    bars_held = 0
    sig_high = np.nan
    sig_low = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            price_recovered = close_arr[i] > sig_high
            cascade_continues = close_arr[i] < sig_low
            timed_out = bars_held >= hold_max
            if price_recovered or cascade_continues or timed_out:
                exits[i] = True
                in_position = False

        if (not in_position) and raw_arr[i]:
            entries[i] = True
            in_position = True
            bars_held = 0
            sig_high = high_sig_arr[i]
            sig_low = low_sig_arr[i]

    return pd.Series(entries, index=df.index), pd.Series(exits, index=df.index)