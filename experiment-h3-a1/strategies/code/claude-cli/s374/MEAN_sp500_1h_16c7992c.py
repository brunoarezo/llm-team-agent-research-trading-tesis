import pandas as pd
import numpy as np

PARAM_SPACE = {
    "slow_ma": (50, 150, "int"),
    "n_down": (2, 6, "int"),
    "rsi_window": (7, 21, "int"),
    "rsi_thresh": (25.0, 45.0, "float"),
    "hold_max": (5, 30, "int"),
}


def _rsi(close, window):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    rsi = rsi.where(~((avg_loss == 0.0) & (avg_gain == 0.0)), 50.0)
    return rsi


def indicators(df, slow_ma, n_down, rsi_window, rsi_thresh, hold_max):
    close = df["close"]

    sma_slow = close.rolling(slow_ma, min_periods=slow_ma).mean()
    rsi = _rsi(close, rsi_window)

    diff = close.diff()
    is_down = diff < 0.0

    # Cuenta de cierres descendentes consecutivos (incluyendo la barra actual)
    down_run = is_down.astype(int)
    group = (~is_down).cumsum()
    down_streak = down_run.groupby(group).cumsum()

    structure_intact = close > sma_slow
    sequence_ready = down_streak >= n_down
    oversold = rsi < rsi_thresh

    out = pd.DataFrame(index=df.index)
    out["sma_slow"] = sma_slow
    out["rsi"] = rsi
    out["down_streak"] = down_streak
    out["structure_intact"] = structure_intact.astype(float)
    out["sequence_ready"] = sequence_ready.astype(float)
    out["oversold"] = oversold.astype(float)

    # Máximo de referencia de las n_down barras previas a la posible entrada,
    # usado también para la condición de salida.
    ref_high = close.rolling(n_down, min_periods=n_down).max()
    out["ref_high"] = ref_high

    return out

def generate_signals(df, slow_ma, n_down, rsi_window, rsi_thresh, hold_max):
    close = df["close"]
    n = len(df)

    ind = indicators(df, slow_ma, n_down, rsi_window, rsi_thresh, hold_max)

    structure_intact = ind["structure_intact"] > 0.5
    sequence_ready = ind["sequence_ready"] > 0.5
    oversold = ind["oversold"] > 0.5
    sma_slow = ind["sma_slow"]
    ref_high = ind["ref_high"]

    raw_entry = structure_intact & sequence_ready & oversold
    raw_entry = raw_entry.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    sma_vals = sma_slow.to_numpy()
    ref_high_vals = ref_high.to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0
    target_high = np.nan

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            cond_breakout = close_vals[i] > target_high if not np.isnan(target_high) else False
            cond_structure = (close_vals[i] < sma_vals[i]) if not np.isnan(sma_vals[i]) else False
            cond_time = bars_in_pos >= hold_max

            if cond_breakout or cond_structure or cond_time:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
                target_high = np.nan
            continue

        if raw_entry_vals[i] and not np.isnan(ref_high_vals[i]):
            entries_arr[i] = True
            in_position = True
            bars_in_pos = 0
            target_high = ref_high_vals[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits