import pandas as pd
import numpy as np

PARAM_SPACE = {
    "decline_atr": (1.0, 4.0, "float"),
    "decline_bars": (2, 6, "int"),
    "vol_mult": (1.2, 4.0, "float"),
    "hold_bars": (2, 16, "int"),
    "exit_ma": (5, 40, "int"),
}


def indicators(df, decline_atr, decline_bars, vol_mult, hold_bars, exit_ma):
    decline_bars = int(round(decline_bars))
    hold_bars = int(round(hold_bars))
    exit_ma = int(round(exit_ma))

    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]
    eps = 1e-12

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(30, min_periods=30).mean()

    # (a) caída acumulada usando SOLO barras ya cerradas (shift(1) = última cerrada)
    close_closed = close.shift(1)
    close_ref = close.shift(1 + decline_bars)
    decline_threshold = close_ref - decline_atr * atr.shift(1)
    decline_cond_level = close_closed - decline_threshold  # >0 => caida suficiente

    # Ventana de las ultimas decline_bars barras CERRADAS (excluyendo la actual en formacion)
    vol_closed = volume.shift(1)
    vol_window_max = vol_closed.rolling(decline_bars, min_periods=decline_bars).max()
    vol_avg60 = vol_closed.rolling(60, min_periods=60).mean()
    vol_peak_ratio = vol_window_max / (vol_mult * vol_avg60 + eps)

    # (c) agotamiento: volumen de la ULTIMA barra cerrada vs el maximo de la ventana
    last_vol = vol_closed
    exhaustion_ratio = last_vol / (vol_window_max + eps)  # <1 => agotamiento

    last_high = high.shift(1)
    last_low = low.shift(1)
    last_close_pos = (close_closed - last_low) / (last_high - last_low + eps)

    sma_exit = close.rolling(exit_ma, min_periods=exit_ma).mean()

    cascade_low = low.shift(1).rolling(decline_bars, min_periods=decline_bars).min()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["decline_cond_level"] = decline_cond_level
    out["vol_peak_ratio"] = vol_peak_ratio
    out["exhaustion_ratio"] = exhaustion_ratio
    out["last_close_pos"] = last_close_pos
    out["sma_exit"] = sma_exit
    out["cascade_low"] = cascade_low
    out["close_closed"] = close_closed
    return out


def generate_signals(df, decline_atr, decline_bars, vol_mult, hold_bars, exit_ma):
    decline_bars = int(round(decline_bars))
    hold_bars = int(round(hold_bars))
    exit_ma = int(round(exit_ma))

    ind = indicators(
        df,
        decline_atr=decline_atr,
        decline_bars=decline_bars,
        vol_mult=vol_mult,
        hold_bars=hold_bars,
        exit_ma=exit_ma,
    )

    close = df["close"]

    cond_decline = ind["decline_cond_level"] > 0
    cond_vol_peak = ind["vol_peak_ratio"] >= 1.0
    cond_exhaustion = (ind["exhaustion_ratio"] < 1.0) & (ind["last_close_pos"] > 0.5)

    raw_entry = cond_decline & cond_vol_peak & cond_exhaustion
    entries = raw_entry.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_values = entries.values
    close_values = close.values
    sma_exit_values = ind["sma_exit"].values
    cascade_low_values = ind["cascade_low"].values
    atr_values = ind["atr"].values
    exits_values = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            exit_signal = False

            if not np.isnan(sma_exit_values[i]) and close_values[i] > sma_exit_values[i]:
                exit_signal = True

            if bars_held >= hold_bars:
                exit_signal = True

            invalidation_level = cascade_low_values[entry_idx] - 0.5 * atr_values[entry_idx] \
                if not (np.isnan(cascade_low_values[entry_idx]) or np.isnan(atr_values[entry_idx])) \
                else np.nan
            if not np.isnan(invalidation_level) and close_values[i] < invalidation_level:
                exit_signal = True

            if exit_signal:
                exits_values[i] = True
                in_position = False
                entry_idx = -1
                continue

        if (not in_position) and entry_values[i]:
            in_position = True
            entry_idx = i

    exits = pd.Series(exits_values, index=df.index)
    entries = entries & (~exits)

    return entries, exits