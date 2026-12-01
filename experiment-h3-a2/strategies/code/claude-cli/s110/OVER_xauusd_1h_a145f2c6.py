import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_cierre": (13, 23, "int"),
    "hora_salida": (0, 10, "int"),
    "sma_n": (10, 100, "int"),
    "hold_bars": (4, 24, "int"),
    "atr_mult": (1.0, 4.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, hora_cierre, hora_salida, sma_n, hold_bars, atr_mult):
    sma_n = int(round(sma_n))
    hora_cierre = int(round(hora_cierre)) % 24
    hora_salida = int(round(hora_salida)) % 24

    sma = df["close"].rolling(sma_n, min_periods=sma_n).mean()
    tr = _true_range(df)
    atr14 = tr.rolling(14, min_periods=14).mean()
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr14"] = atr14
    out["hour"] = hour
    out["close_over_sma"] = df["close"] / sma - 1.0
    out["is_close_hour"] = (hour == hora_cierre).astype(int)
    out["is_exit_hour"] = (hour == hora_salida).astype(int)
    return out


def generate_signals(df, hora_cierre, hora_salida, sma_n, hold_bars, atr_mult):
    sma_n = int(round(sma_n))
    hora_cierre = int(round(hora_cierre)) % 24
    hora_salida = int(round(hora_salida)) % 24
    hold_bars = int(round(hold_bars))
    atr_mult = float(atr_mult)

    sma = df["close"].rolling(sma_n, min_periods=sma_n).mean().values
    tr = _true_range(df)
    atr14 = tr.rolling(14, min_periods=14).mean().values
    hour = df.index.hour.values

    close = df["close"].values
    low = df["low"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    stop_price = np.nan

    for i in range(n):
        if not in_position:
            if (
                hour[i] == hora_cierre
                and not np.isnan(sma[i])
                and close[i] > sma[i]
            ):
                entries[i] = True
                in_position = True
                entry_idx = i
                atr_val = atr14[i] if not np.isnan(atr14[i]) else 0.0
                stop_price = close[i] - atr_mult * atr_val
        else:
            bars_held = i - entry_idx
            stop_hit = low[i] <= stop_price
            time_exit = (hour[i] == hora_salida) or (bars_held >= hold_bars)
            if stop_hit or time_exit:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits