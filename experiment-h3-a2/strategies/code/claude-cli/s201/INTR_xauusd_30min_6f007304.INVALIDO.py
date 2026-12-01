import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ref_bars": (2, 10, "int"),
    "hora_ref": (10, 20, "int"),
    "mult_tick": (1.0, 3.0, "float"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, ref_bars, hora_ref, mult_tick, hold_bars):
    idx = df.index
    hour = idx.hour
    minute = idx.minute

    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    is_window_end = pd.Series((hour == hora_ref) & (minute == 0), index=idx)

    # Ventana de referencia de ref_bars barras que termina en la barra de la hora de fijación.
    ref_open = open_.shift(ref_bars - 1)
    ref_return = close / ref_open - 1.0

    tick_vol_window = volume.rolling(ref_bars, min_periods=ref_bars).sum()
    window_low = low.rolling(ref_bars, min_periods=ref_bars).min()

    # Serie solo con los valores de la ventana en las barras de fijación (una por día hábil).
    daily_vol_only = tick_vol_window.where(is_window_end)
    daily_vol_events = daily_vol_only.dropna()
    # Media de los ultimos 20 dias, excluyendo el dia actual (shift(1) sobre la serie de eventos).
    avg_daily_vol_events = daily_vol_events.rolling(20, min_periods=5).mean().shift(1)
    avg_daily_vol = avg_daily_vol_events.reindex(idx)

    vol_ratio = tick_vol_window / avg_daily_vol
    vol_excess = tick_vol_window - mult_tick * avg_daily_vol

    # Nivel de stop disponible para la barra siguiente a la de fijacion (causal, shift positivo).
    stop_level = window_low.shift(1)

    out = pd.DataFrame(index=idx)
    out["ref_return"] = ref_return
    out["tick_vol_window"] = tick_vol_window
    out["avg_daily_vol_20d"] = avg_daily_vol
    out["vol_ratio"] = vol_ratio
    out["vol_excess"] = vol_excess
    out["window_low"] = window_low
    out["stop_level"] = stop_level
    out["is_window_end"] = is_window_end.astype(float)
    out["hold_bars_param"] = float(hold_bars)
    return out


def generate_signals(df, ref_bars, hora_ref, mult_tick, hold_bars):
    ind = indicators(df, ref_bars, hora_ref, mult_tick, hold_bars)
    idx = df.index
    n = len(df)

    is_window_end = ind["is_window_end"] > 0.5
    ref_return = ind["ref_return"]
    tick_vol_window = ind["tick_vol_window"]
    avg_daily_vol = ind["avg_daily_vol_20d"]
    stop_level = ind["stop_level"]

    cond_return = ref_return > 0.0
    cond_vol = tick_vol_window > (mult_tick * avg_daily_vol)
    valid = avg_daily_vol.notna() & ref_return.notna()

    # Señal evaluada en la barra de fijación (ya cerrada); la entrada real se dispara
    # en la apertura de la barra siguiente mediante shift(1) (causal, nunca shift negativo).
    signal_at_close = is_window_end & cond_return & cond_vol & valid
    entries_raw = signal_at_close.shift(1).fillna(False)

    low = df["low"].values
    stop_values = stop_level.values
    entry_positions = np.flatnonzero(entries_raw.values)

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    last_exit_pos = -1
    for pos in entry_positions:
        if pos <= last_exit_pos:
            continue
        if pos >= n - 1:
            continue
        stop = stop_values[pos]
        if np.isnan(stop):
            continue

        entries.iloc[pos] = True
        exit_pos = min(pos + hold_bars, n - 1)
        exited = False
        for j in range(pos + 1, exit_pos + 1):
            if low[j] < stop:
                exits.iloc[j] = True
                last_exit_pos = j
                exited = True
                break
        if not exited:
            exits.iloc[exit_pos] = True
            last_exit_pos = exit_pos

    return entries, exits