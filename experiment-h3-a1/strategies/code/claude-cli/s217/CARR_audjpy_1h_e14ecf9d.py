import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_largo": (100, 300, "int"),
    "ma_corto": (10, 40, "int"),
    "lookback_retroceso": (3, 15, "int"),
    "prof_max": (0.3, 2.0, "float"),
    "hold_bars": (10, 80, "int"),
}


def indicators(df, ma_largo, ma_corto, lookback_retroceso, prof_max, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    sma_largo = close.rolling(ma_largo).mean()
    sma_corto = close.rolling(ma_corto).mean()

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(ma_corto).mean()

    max_high_lb = high.rolling(lookback_retroceso).max()
    retroceso_atr = (max_high_lb - close) / atr

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["sma_corto"] = sma_corto
    out["atr"] = atr
    out["max_high_lb"] = max_high_lb
    out["retroceso_atr"] = retroceso_atr
    return out


def generate_signals(df, ma_largo, ma_corto, lookback_retroceso, prof_max, hold_bars):
    ind = indicators(df, ma_largo, ma_corto, lookback_retroceso, prof_max, hold_bars)

    close = df["close"]

    estructura_intacta = close > ind["sma_largo"]
    retroceso_somero = (close < ind["sma_corto"]) & (ind["retroceso_atr"] < prof_max)

    entries = (estructura_intacta & retroceso_somero).fillna(False)

    estructura_rota = (close < ind["sma_largo"]).fillna(False)

    entry_idx = pd.Series(np.arange(len(df)), index=df.index)
    bars_since_entry = pd.Series(np.nan, index=df.index)
    last_entry_pos = -10**9
    positions = entry_idx.values
    entries_arr = entries.values
    bars_since_arr = np.full(len(df), np.nan)
    for i in range(len(df)):
        if entries_arr[i]:
            last_entry_pos = positions[i]
        if last_entry_pos > -10**9:
            bars_since_arr[i] = positions[i] - last_entry_pos
    bars_since_entry = pd.Series(bars_since_arr, index=df.index)

    salida_tiempo = bars_since_entry >= hold_bars

    exits = (salida_tiempo | estructura_rota).fillna(False)
    exits = exits & (~entries)

    return entries, exits