import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_n": (10, 60, "int"),
    "vol_pct": (70.0, 95.0, "float"),
    "close_pos": (0.5, 0.9, "float"),
    "hold_max": (5, 40, "int"),
    "vol_lookback": (100, 300, "int"),
}


def indicators(df, range_n, vol_pct, close_pos, hold_max, vol_lookback):
    low = df["low"]
    high = df["high"]
    close = df["close"]
    volume = df["volume"]

    prev_range_min = low.shift(1).rolling(window=range_n, min_periods=range_n).min()

    bar_range = (high - low).replace(0, np.nan)
    close_position_in_range = (close - low) / bar_range

    vol_threshold = volume.rolling(
        window=vol_lookback, min_periods=vol_lookback
    ).quantile(vol_pct / 100.0)

    sweep = (low < prev_range_min).astype(float)
    recovered = (close > prev_range_min).astype(float)
    strong_close = (close_position_in_range > close_pos).astype(float)
    high_volume = (volume > vol_threshold).astype(float)

    out = pd.DataFrame(index=df.index)
    out["prev_range_min"] = prev_range_min
    out["close_position_in_range"] = close_position_in_range
    out["vol_threshold"] = vol_threshold
    out["sweep"] = sweep
    out["recovered"] = recovered
    out["strong_close"] = strong_close
    out["high_volume"] = high_volume
    out["pre_sweep_close"] = close.shift(range_n + 1)

    return out


def generate_signals(df, range_n, vol_pct, close_pos, hold_max, vol_lookback):
    close = df["close"]
    ind = indicators(df, range_n, vol_pct, close_pos, hold_max, vol_lookback)

    setup = (
        (ind["sweep"] == 1.0)
        & (ind["recovered"] == 1.0)
        & (ind["strong_close"] == 1.0)
        & (ind["high_volume"] == 1.0)
    ).fillna(False)

    entries = setup.shift(1).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    target_close = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    pre_sweep_close_arr = ind["pre_sweep_close"].to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_target = (not np.isnan(target_close)) and (close_arr[i] > target_close)
            timed_out = bars_held >= hold_max
            if hit_target or timed_out:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                target_close = np.nan
        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            # target: close previo a la barra de barrido, calculado en la barra
            # de señal (i-1), disponible en indicators sin fuga de datos
            target_close = pre_sweep_close_arr[i - 1] if i - 1 >= 0 else np.nan

    exits = pd.Series(exits_arr, index=df.index)

    return entries.astype(bool), exits.astype(bool)