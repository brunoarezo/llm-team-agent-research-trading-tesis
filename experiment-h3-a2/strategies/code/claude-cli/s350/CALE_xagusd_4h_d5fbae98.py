import pandas as pd
import numpy as np

PARAM_SPACE = {
    "barras_rango": (10, 60, "int"),
    "hold_bars": (1, 10, "int"),
    "take_atr": (0.5, 4.0, "float"),
    "hora_cierre": (16, 22, "int"),
}


def _session_hour(idx):
    if hasattr(idx, "hour"):
        return idx.hour
    return pd.Series(idx).dt.hour.values


def indicators(df, barras_rango, hold_bars, take_atr, hora_cierre):
    high_n = df["high"].rolling(barras_rango, min_periods=barras_rango).max()
    low_n = df["low"].rolling(barras_rango, min_periods=barras_rango).min()
    mid_n = low_n + 0.5 * (high_n - low_n)

    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(barras_rango, min_periods=barras_rango).mean()

    dow = df.index.dayofweek
    hour = _session_hour(df.index)
    is_friday_close = pd.Series(
        (dow == 4) & (hour >= hora_cierre), index=df.index
    )

    out = pd.DataFrame(index=df.index)
    out["high_n"] = high_n
    out["low_n"] = low_n
    out["mid_n"] = mid_n
    out["atr"] = atr
    out["close"] = df["close"]
    out["is_friday_close"] = is_friday_close.astype(float)
    out["weak_close"] = (df["close"] <= mid_n).astype(float)
    return out


def generate_signals(df, barras_rango, hold_bars, take_atr, hora_cierre):
    ind = indicators(df, barras_rango, hold_bars, take_atr, hora_cierre)
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_signal = (ind["is_friday_close"] > 0.5) & (ind["weak_close"] > 0.5)

    close = df["close"].values
    atr = ind["atr"].values
    entry_sig = entry_signal.values

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_since_entry = 0

    for i in range(n):
        if not in_position:
            if entry_sig[i] and not np.isnan(atr[i]):
                entries.iloc[i] = True
                in_position = True
                entry_price = close[i]
                entry_atr = atr[i]
                bars_since_entry = 0
        else:
            bars_since_entry += 1
            take_profit_hit = (not np.isnan(entry_atr)) and (
                close[i] >= entry_price + take_atr * entry_atr
            )
            time_exit = bars_since_entry >= hold_bars
            if take_profit_hit or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_since_entry = 0

    return entries, exits