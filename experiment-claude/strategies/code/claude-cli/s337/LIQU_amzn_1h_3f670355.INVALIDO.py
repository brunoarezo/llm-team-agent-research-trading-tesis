import pandas as pd
import numpy as np

PARAM_SPACE = {
    "q_close_pos": (0.55, 0.85, "float"),
    "vol_mult": (1.05, 2.0, "float"),
    "vol_ma_len": (10, 40, "int"),
    "atr_len": (7, 21, "int"),
    "exit_atr_mult": (0.1, 1.5, "float"),
    "hold_max": (5, 40, "int"),
}


def _prev_session_low(df):
    # Mínimo de la sesión previa completa: agrupamos por fecha calendario
    # y usamos el mínimo del día anterior (nunca el día en curso).
    day = df.index.normalize()
    daily_low = df["low"].groupby(day).min()
    # Para cada barra, el mínimo del día calendario anterior (shift(1) sobre la serie diaria).
    prev_day_low_by_day = daily_low.shift(1)
    return prev_day_low_by_day.reindex(day).to_numpy()


def indicators(df, q_close_pos, vol_mult, vol_ma_len, atr_len, exit_atr_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_low_arr = _prev_session_low(df)
    prev_session_low = pd.Series(prev_low_arr, index=df.index)

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range
    close_pos = close_pos.fillna(0.0)

    vol_ma = volume.rolling(vol_ma_len, min_periods=vol_ma_len).mean()
    vol_ratio = volume / vol_ma

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    sweep_below = prev_session_low - low  # positivo si la barra perforó el mínimo previo

    out = pd.DataFrame({
        "prev_session_low": prev_session_low,
        "close_pos": close_pos,
        "vol_ratio": vol_ratio,
        "atr": atr,
        "sweep_below": sweep_below,
    }, index=df.index)
    return out


def generate_signals(df, q_close_pos, vol_mult, vol_ma_len, atr_len, exit_atr_mult, hold_max):
    ind = indicators(df, q_close_pos, vol_mult, vol_ma_len, atr_len, exit_atr_mult, hold_max)

    low = df["low"]
    close = df["close"]

    valid = ind["prev_session_low"].notna() & ind["atr"].notna() & ind["vol_ratio"].notna()

    swept_low = low < ind["prev_session_low"]
    strong_close = ind["close_pos"] > q_close_pos
    vol_confirm = ind["vol_ratio"] > vol_mult

    entries = valid & swept_low & strong_close & vol_confirm
    entries = entries.fillna(False)

    # Salida por recuperación: el cierre vuelve por encima del mínimo previo + margen de ATR.
    recovery_level = ind["prev_session_low"] + exit_atr_mult * ind["atr"]
    exit_recovery = close > recovery_level
    exit_recovery = exit_recovery.fillna(False)

    # Salida por tiempo máximo en posición, contando barras desde cada entrada.
    n = len(df)
    entry_idx = np.where(entries.to_numpy())[0]
    exit_time = np.zeros(n, dtype=bool)
    exit_stop = np.zeros(n, dtype=bool)

    stop_mult = max(exit_atr_mult, 0.1)
    low_arr = low.to_numpy()
    atr_arr = ind["atr"].to_numpy()

    in_pos = False
    bars_in_pos = 0
    stop_level = np.nan
    pos_start = -1

    entries_arr = entries.to_numpy()

    for i in range(n):
        if not in_pos and entries_arr[i]:
            in_pos = True
            bars_in_pos = 0
            pos_start = i
            atr_i = atr_arr[i]
            stop_level = low_arr[i] - stop_mult * atr_i if not np.isnan(atr_i) else np.nan
            continue

        if in_pos:
            bars_in_pos += 1
            hit_stop = (not np.isnan(stop_level)) and (low_arr[i] < stop_level)
            hit_time = bars_in_pos >= hold_max
            if hit_stop:
                exit_stop[i] = True
                in_pos = False
            elif hit_time:
                exit_time[i] = True
                in_pos = False
            elif exit_recovery.iloc[i]:
                in_pos = False

    exits = exit_recovery | pd.Series(exit_time, index=df.index) | pd.Series(exit_stop, index=df.index)
    exits = exits.fillna(False)

    return entries, exits