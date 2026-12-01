import pandas as pd
import numpy as np

PARAM_SPACE = {
    "eu_start": (1, 8, "int"),
    "us_open": (9, 16, "int"),
    "atr_n": (7, 30, "int"),
    "k": (0.3, 2.5, "float"),
    "hold_bars": (2, 12, "int"),
}


def _session_window_stats(df, eu_start, us_open):
    """Para cada barra, calcula estadísticos de la ventana europea
    [eu_start, us_open) del MISMO día calendario, usando solo barras
    ya cerradas hasta la barra actual (sin mirar al futuro)."""
    idx = df.index
    hours = idx.hour
    day = idx.normalize()

    in_window = (hours >= eu_start) & (hours < us_open)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    win_close = close.where(in_window)
    win_high = high.where(in_window)
    win_low = low.where(in_window)

    day_key = pd.Series(day, index=idx)

    # Primer close de la ventana europea de cada día (referencia para el retorno acumulado)
    win_first_close = win_close.groupby(day_key).transform("first")

    # Acumulados "hasta la fecha" dentro del día, respetando solo pasado
    grp = win_high.groupby(day_key)
    cum_high = grp.cummax()
    grp2 = win_low.groupby(day_key)
    cum_low = grp2.cummin()

    return win_close, win_first_close, cum_high, cum_low, in_window


def indicators(df, eu_start, us_open, atr_n, k, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    win_close, win_first_close, cum_high, cum_low, in_window = _session_window_stats(
        df, eu_start, us_open
    )

    # Retorno acumulado de la ventana europea hasta la barra actual (dentro de la ventana)
    eu_cum_return = win_close - win_first_close

    # Posición del cierre dentro del rango acumulado de la ventana europea
    rng = (cum_high - cum_low)
    close_pos_in_range = (win_close - cum_low) / rng.replace(0, np.nan)

    hours = df.index.hour
    is_last_eu_bar = (hours == (us_open - 1))

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["eu_cum_return"] = eu_cum_return
    out["close_pos_in_range"] = close_pos_in_range
    out["cum_high"] = cum_high
    out["cum_low"] = cum_low
    out["is_last_eu_bar"] = is_last_eu_bar
    out["in_window"] = in_window
    return out


def generate_signals(df, eu_start, us_open, atr_n, k, hold_bars):
    ind = indicators(df, eu_start, us_open, atr_n, k, hold_bars)

    atr_prev = ind["atr"].shift(1)

    displacement_condition = ind["eu_cum_return"] < (-k * atr_prev)
    lower_third_condition = ind["close_pos_in_range"] <= (1.0 / 3.0)

    raw_entry = (
        ind["is_last_eu_bar"]
        & displacement_condition
        & lower_third_condition
    )
    raw_entry = raw_entry.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"]
    n = len(df)
    positions = raw_entry.to_numpy()
    cum_high_vals = ind["cum_high"].to_numpy()
    close_vals = close.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0
    entry_eu_high = np.nan

    for i in range(n):
        if not in_position and positions[i]:
            entries_arr[i] = True
            in_position = True
            bars_in_pos = 0
            entry_eu_high = cum_high_vals[i]
            continue

        if in_position:
            bars_in_pos += 1
            recovered_high = (not np.isnan(entry_eu_high)) and (close_vals[i] >= entry_eu_high)
            time_exit = bars_in_pos >= hold_bars
            if recovered_high or time_exit:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
                entry_eu_high = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits