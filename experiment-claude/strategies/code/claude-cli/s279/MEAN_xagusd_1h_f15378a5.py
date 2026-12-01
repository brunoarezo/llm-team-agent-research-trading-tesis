import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (2, 6, "int"),
    "n": (10, 40, "int"),
    "d": (1.0, 3.0, "float"),
    "v": (0.3, 1.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, k, n, d, v, hold_max):
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    bearish = close < open_
    reset_groups = (~bearish).cumsum()
    streak = bearish.groupby(reset_groups).cumcount() + 1
    streak = streak.where(bearish, 0).astype(float)

    close_mean = close.rolling(n, min_periods=n).mean()
    close_std = close.rolling(n, min_periods=n).std()
    lower_band = close_mean - d * close_std

    vol_mean = volume.rolling(n, min_periods=n).mean()
    vol_first_of_seq = volume.shift(k - 1)

    out = pd.DataFrame(index=df.index)
    out["bearish_streak"] = streak
    out["close_mean"] = close_mean
    out["close_std"] = close_std
    out["lower_band"] = lower_band
    out["vol_mean"] = vol_mean
    out["vol_first_of_seq"] = vol_first_of_seq
    out["vol_ratio_to_mean"] = volume / vol_mean
    out["vol_ratio_to_first"] = volume / vol_first_of_seq
    return out


def generate_signals(df, k, n, d, v, hold_max):
    ind = indicators(df, k, n, d, v, hold_max)
    close = df["close"]
    volume = df["volume"]

    cond_streak = ind["bearish_streak"] >= k
    cond_vol_decline = volume < ind["vol_first_of_seq"]
    cond_vol_low = volume < v * ind["vol_mean"]
    cond_band = close < ind["lower_band"]

    raw_signal = cond_streak & cond_vol_decline & cond_vol_low & cond_band
    raw_signal = raw_signal.fillna(False).astype(bool)

    # La entrada se ejecuta en la apertura de la barra siguiente a la
    # secuencia bajista ya confirmada (shift(1): usa solo información pasada).
    entries = raw_signal.shift(1)
    entries = entries.fillna(False).astype(bool)

    # Salida por cruce alcista de close sobre la media móvil.
    mean_n = ind["close_mean"]
    prev_close = close.shift(1)
    prev_mean = mean_n.shift(1)
    cross_up = (close > mean_n) & (prev_close <= prev_mean)
    cross_up = cross_up.fillna(False).astype(bool)

    # Salida por tiempo máximo en la posición (hold_max barras desde la
    # última entrada), calculada solo con información pasada (ffill causal).
    n_bars = len(df)
    idx_arr = np.arange(n_bars)
    entry_positions = pd.Series(
        np.where(entries.values, idx_arr, np.nan), index=df.index
    )
    last_entry_idx = entry_positions.ffill()
    bars_since_entry = idx_arr - last_entry_idx.values
    time_exit = pd.Series(bars_since_entry >= hold_max, index=df.index)
    time_exit = time_exit & last_entry_idx.notna()
    time_exit = time_exit.fillna(False).astype(bool)

    exits = cross_up | time_exit
    exits = exits.fillna(False).astype(bool)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits