import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "caida_n": (2, 12, "int"),
    "k_atr": (0.5, 3.0, "float"),
    "ma_larga": (50, 300, "int"),
    "stop_atr": (1.0, 5.0, "float"),
    "hold_max": (4, 30, "int"),
}

HORA_LUNES = 8  # hora (UTC) de la barra de 4h en la que se asume reapertura institucional del lunes


def indicators(df, caida_n, k_atr, ma_larga, stop_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()
    atr_pct = (atr / close) * 100.0

    ret_n = (close - close.shift(caida_n)) / close.shift(caida_n) * 100.0

    sma_larga = close.rolling(ma_larga, min_periods=ma_larga).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    is_weekend = ((dow == 5) | (dow == 6)).astype(float)
    trend_ok = (close > sma_larga).astype(float)

    caida_normalizada = ret_n / atr_pct.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_pct": atr_pct,
            "ret_n": ret_n,
            "caida_normalizada": caida_normalizada,
            "sma_larga": sma_larga,
            "is_weekend": is_weekend,
            "trend_ok": trend_ok,
        },
        index=df.index,
    )
    return out


def generate_signals(df, caida_n, k_atr, ma_larga, stop_atr, hold_max):
    ind = indicators(df, caida_n, k_atr, ma_larga, stop_atr, hold_max)

    close = df["close"]
    atr = ind["atr"]
    atr_pct = ind["atr_pct"]
    ret_n = ind["ret_n"]
    sma_larga = ind["sma_larga"]

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)
    is_weekend = (dow == 5) | (dow == 6)
    is_monday_exit_bar = (dow == 0) & (hour == HORA_LUNES)

    valid = atr.notna() & atr_pct.notna() & sma_larga.notna() & ret_n.notna()

    crash_signal = (
        is_weekend
        & valid
        & (ret_n < (-k_atr * atr_pct))
        & (close > sma_larga)
    )

    crash = crash_signal.to_numpy()
    close_v = close.to_numpy()
    atr_v = atr.to_numpy()
    monday_exit_v = is_monday_exit_bar.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    atr_at_entry = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_now = False

            if monday_exit_v[i]:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True
            elif not math.isnan(atr_at_entry) and close_v[i] < (entry_price - stop_atr * atr_at_entry):
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                atr_at_entry = np.nan
                bars_held = 0
        else:
            if crash[i]:
                entries[i] = True
                in_position = True
                entry_price = close_v[i]
                atr_at_entry = atr_v[i]
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits