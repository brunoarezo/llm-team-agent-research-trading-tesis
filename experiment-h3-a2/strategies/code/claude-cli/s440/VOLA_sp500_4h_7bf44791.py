import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_len": (10, 30, "int"),
    "ref_len": (120, 400, "int"),
    "spike_look": (12, 40, "int"),
    "spike_mult": (1.6, 3.0, "float"),
    "entry_ratio": (0.5, 0.9, "float"),
}


def indicators(df, vol_len, ref_len, spike_look, spike_mult, entry_ratio):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    v = log_ret.rolling(vol_len).var()
    V = v.rolling(ref_len).median()

    spike_max = v.rolling(spike_look).max()
    spike_prev = spike_max.shift(1)

    trend_len = 80
    ema_trend = close.ewm(span=trend_len, adjust=False).mean()

    exit_ratio = entry_ratio + 0.6

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["v"] = v
    out["V_ref"] = V
    out["spike_max_prev"] = spike_prev
    out["ema_trend"] = ema_trend
    out["ratio"] = v / V
    out["entry_threshold"] = entry_ratio * V
    out["exit_threshold"] = exit_ratio * V
    out["spike_threshold"] = spike_mult * V
    return out


def generate_signals(df, vol_len, ref_len, spike_look, spike_mult, entry_ratio):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    v = log_ret.rolling(vol_len).var()
    V = v.rolling(ref_len).median()

    # susto previo: usa el max de spike_look barras HASTA la barra anterior
    # (shift(1) para no incluir la barra actual en la ventana de detección del susto)
    spike_max_prev = v.rolling(spike_look).max().shift(1)

    trend_len = 80
    ema_trend = close.ewm(span=trend_len, adjust=False).mean()

    exit_ratio = entry_ratio + 0.6

    had_spike = spike_max_prev > (spike_mult * V)
    normalizing = (v < (entry_ratio * V)) & (v < v.shift(1))
    stabilized = close > ema_trend

    entries = had_spike & normalizing & stabilized
    entries = entries.fillna(False)

    vol_reexpand = v > (exit_ratio * V)
    trend_broken = close < ema_trend

    exits = (vol_reexpand | trend_broken).fillna(False)

    valid = v.notna() & V.notna() & spike_max_prev.notna() & ema_trend.notna()
    entries = entries & valid
    exits = exits & valid

    return entries.astype(bool), exits.astype(bool)