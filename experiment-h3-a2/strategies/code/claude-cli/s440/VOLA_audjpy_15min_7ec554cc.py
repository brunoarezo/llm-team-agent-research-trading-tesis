import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_window": (10, 80, "int"),
    "ref_window": (150, 1000, "int"),
    "entry_ratio": (0.3, 0.9, "float"),
    "spike_ratio": (1.2, 2.2, "float"),
    "exit_ratio": (0.9, 1.6, "float"),
}


def indicators(df, vol_window, ref_window, entry_ratio, spike_ratio, exit_ratio):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    # varianza realizada reciente sobre vol_window barras
    v = log_ret.rolling(window=vol_window, min_periods=vol_window).var()

    # referencia: media de v sobre las ultimas ref_window barras
    V = v.rolling(window=ref_window, min_periods=ref_window).mean()

    # ventana corta para detectar el "susto" reciente: ref_window/4 barras
    spike_window = max(2, int(ref_window // 4))
    v_recent_max = v.rolling(window=spike_window, min_periods=spike_window).max()

    v_prev = v.shift(1)

    ratio_v_V = v / V
    ratio_spike = v_recent_max / V

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["v"] = v
    out["V"] = V
    out["v_recent_max"] = v_recent_max
    out["v_prev"] = v_prev
    out["ratio_v_V"] = ratio_v_V
    out["ratio_spike"] = ratio_spike
    return out


def generate_signals(df, vol_window, ref_window, entry_ratio, spike_ratio, exit_ratio):
    ind = indicators(df, vol_window, ref_window, entry_ratio, spike_ratio, exit_ratio)

    v = ind["v"]
    V = ind["V"]
    v_recent_max = ind["v_recent_max"]
    v_prev = ind["v_prev"]

    valid = v.notna() & V.notna() & v_recent_max.notna() & v_prev.notna() & (V > 0)

    had_spike = v_recent_max > (spike_ratio * V)
    normalizing = (v < (entry_ratio * V)) & (v < v_prev)

    entries = valid & had_spike & normalizing

    reexpansion = valid & (v > (exit_ratio * V))
    exits = reexpansion

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits