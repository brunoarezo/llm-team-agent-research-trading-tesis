import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_n": (20, 200, "int"),
    "act_n": (1, 10, "int"),
    "act_pct": (0.30, 0.70, "float"),
    "exit_pct": (0.85, 0.99, "float"),
    "hold_max": (20, 400, "int"),
}


def indicators(df, sma_n, act_n, act_pct, exit_pct, hold_max):
    close = df["close"]
    volume = df["volume"]

    sma = close.rolling(sma_n, min_periods=sma_n).mean()

    act_avg = volume.rolling(act_n, min_periods=act_n).mean()

    # Ventana móvil larga y cerrada (desplazada 1 barra) para calcular percentiles
    # de actividad de tics, evitando cualquier fuga de información futura.
    roll_window = 500
    vol_shifted = volume.shift(1)

    entry_threshold = vol_shifted.rolling(roll_window, min_periods=roll_window).quantile(act_pct)
    exit_threshold = vol_shifted.rolling(roll_window, min_periods=roll_window).quantile(exit_pct)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["act_avg"] = act_avg
    out["entry_threshold"] = entry_threshold
    out["exit_threshold"] = exit_threshold
    out["above_sma"] = (close > sma).astype(float)
    out["activity_shock"] = (volume > exit_threshold).astype(float)
    return out


def generate_signals(df, sma_n, act_n, act_pct, exit_pct, hold_max):
    close = df["close"]
    volume = df["volume"]

    ind = indicators(df, sma_n, act_n, act_pct, exit_pct, hold_max)

    above_sma = close > ind["sma"]
    low_activity = ind["act_avg"] < ind["entry_threshold"]
    activity_shock = volume > ind["exit_threshold"]

    valid = ind["sma"].notna() & ind["act_avg"].notna() & ind["entry_threshold"].notna()

    entry_raw = above_sma & low_activity & valid
    exit_sma = (~above_sma) & ind["sma"].notna()
    exit_shock = activity_shock & ind["exit_threshold"].notna()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_raw_arr = entry_raw.to_numpy()
    exit_sma_arr = exit_sma.to_numpy()
    exit_shock_arr = exit_shock.to_numpy()

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if not in_position:
            if entry_raw_arr[i]:
                entries[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            time_exit = bars_in_pos >= hold_max
            if exit_sma_arr[i] or exit_shock_arr[i] or time_exit:
                exits[i] = True
                in_position = False
                bars_in_pos = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits