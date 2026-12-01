import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vwap_window": (40, 260, "int"),
    "slope_window": (4, 30, "int"),
    "entry_buffer": (0.0, 0.03, "float"),
    "exit_buffer": (0.0, 0.015, "float"),
}


def indicators(df, vwap_window, slope_window, entry_buffer, exit_buffer):
    close = df["close"]
    volume = df["volume"]

    pv = close * volume
    sum_pv = pv.rolling(vwap_window, min_periods=vwap_window).sum()
    sum_v = volume.rolling(vwap_window, min_periods=vwap_window).sum()
    vwap_raw = sum_pv / sum_v

    # Usar solo datos cerrados hasta t-1: desplazamos el vwap una barra.
    vwap = vwap_raw.shift(1)

    vwap_prev = vwap.shift(slope_window)
    vwap_slope_up = vwap > vwap_prev

    vol_median = volume.rolling(vwap_window, min_periods=vwap_window).median().shift(1)

    entry_threshold = vwap * (1.0 + entry_buffer)
    exit_threshold = vwap * (1.0 - exit_buffer)

    out = pd.DataFrame(index=df.index)
    out["vwap"] = vwap
    out["vwap_prev"] = vwap_prev
    out["vwap_slope_up"] = vwap_slope_up.astype(float)
    out["vol_median"] = vol_median
    out["entry_threshold"] = entry_threshold
    out["exit_threshold"] = exit_threshold
    out["close"] = close
    out["volume"] = volume
    return out


def generate_signals(df, vwap_window, slope_window, entry_buffer, exit_buffer):
    ind = indicators(df, vwap_window, slope_window, entry_buffer, exit_buffer)

    close = df["close"]
    volume = df["volume"]

    valid = ind["vwap"].notna() & ind["vwap_prev"].notna() & ind["vol_median"].notna()

    above_entry = close > ind["entry_threshold"]
    slope_up = ind["vwap_slope_up"] > 0.5
    vol_ok = volume > ind["vol_median"]

    entries = valid & above_entry & slope_up & vol_ok

    below_exit = close < ind["exit_threshold"]
    exits = valid & below_exit

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits