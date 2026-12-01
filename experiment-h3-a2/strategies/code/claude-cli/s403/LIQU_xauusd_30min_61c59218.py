import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_ini": (18, 23, "int"),
    "ventana_fin": (4, 9, "int"),
    "n_barras": (6, 24, "int"),
    "hold_bars": (2, 12, "int"),
    "stop_atr": (0.5, 2.5, "float"),
}


def _hour_in_window(idx_hour, ventana_ini, ventana_fin):
    ventana_ini = int(round(ventana_ini))
    ventana_fin = int(round(ventana_fin))
    if ventana_ini == ventana_fin:
        return pd.Series(True, index=idx_hour.index)
    if ventana_ini < ventana_fin:
        return (idx_hour >= ventana_ini) & (idx_hour < ventana_fin)
    else:
        return (idx_hour >= ventana_ini) | (idx_hour < ventana_fin)


def indicators(df, ventana_ini, ventana_fin, n_barras, hold_bars, stop_atr):
    n_barras = int(round(n_barras))

    prev_low_min = df["low"].shift(1).rolling(window=n_barras, min_periods=n_barras).min()

    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    close_pos_in_range = (df["close"] - df["low"]) / bar_range

    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr20 = tr.rolling(window=20, min_periods=20).mean()

    hour = df.index.hour
    in_window = _hour_in_window(pd.Series(hour, index=df.index), ventana_ini, ventana_fin)

    swept_below = df["low"] < prev_low_min
    recovered_above = df["close"] > prev_low_min
    upper_third = close_pos_in_range >= (2.0 / 3.0)

    sweep_recovery_score = (prev_low_min - df["low"]) / bar_range

    out = pd.DataFrame(index=df.index)
    out["prev_low_min"] = prev_low_min
    out["close_pos_in_range"] = close_pos_in_range
    out["atr20"] = atr20
    out["in_window"] = in_window.astype(float)
    out["swept_below"] = swept_below.astype(float)
    out["recovered_above"] = recovered_above.astype(float)
    out["upper_third"] = upper_third.astype(float)
    out["sweep_recovery_score"] = sweep_recovery_score
    return out


def generate_signals(df, ventana_ini, ventana_fin, n_barras, hold_bars, stop_atr):
    hold_bars = int(round(hold_bars))

    ind = indicators(df, ventana_ini, ventana_fin, n_barras, hold_bars, stop_atr)

    valid = ind["prev_low_min"].notna() & ind["atr20"].notna() & (df["high"] - df["low"] != 0)

    entry_condition = (
        valid
        & (ind["in_window"] > 0.5)
        & (ind["swept_below"] > 0.5)
        & (ind["recovered_above"] > 0.5)
        & (ind["upper_third"] > 0.5)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    low = df["low"].values
    high = df["high"].values
    atr_vals = ind["atr20"].values
    entry_cond_vals = entry_condition.values

    in_position = False
    bars_in_trade = 0
    entry_bar_high = np.nan
    entry_bar_low = np.nan
    entry_atr = np.nan

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
                entry_bar_high = high[i]
                entry_bar_low = low[i]
                entry_atr = atr_vals[i]
        else:
            bars_in_trade += 1
            stop_level = entry_bar_low - stop_atr * entry_atr if not math.isnan(entry_atr) else -np.inf

            exit_now = False
            if close[i] > entry_bar_high:
                exit_now = True
            elif bars_in_trade >= hold_bars:
                exit_now = True
            elif close[i] < stop_level:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                entry_bar_high = np.nan
                entry_bar_low = np.nan
                entry_atr = np.nan

    return entries, exits