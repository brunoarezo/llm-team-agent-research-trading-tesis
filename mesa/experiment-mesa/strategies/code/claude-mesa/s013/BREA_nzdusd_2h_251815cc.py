import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hr_from": (8, 16, "int"),
    "k_buf": (0.0, 0.4, "float"),
    "comp_max": (0.6, 1.8, "float"),
    "hold_max": (1, 12, "int"),
    "stop_r": (0.1, 1.5, "float"),
}


def _compute(df, hr_from, k_buf, comp_max, hold_max, stop_r):
    idx = df.index
    hour = pd.Series(idx.hour, index=idx)
    day = pd.Series(idx.floor("D"), index=idx)

    # Bloque nocturno: barras ya cerradas de 00:00, 02:00, 04:00, 06:00
    block_mask = hour.isin([0, 2, 4, 6])
    block_high = df["high"].where(block_mask)
    block_low = df["low"].where(block_mask)

    # Techo/piso del bloque: crece de forma causal dentro del dia (cummax/cummin
    # solo sobre barras de bloque) y se congela (ffill) una vez cerrada la de 06:00.
    RH = block_high.groupby(day).cummax().groupby(day).ffill()
    RL = block_low.groupby(day).cummin().groupby(day).ffill()
    R = RH - RL

    # Rango final del bloque (valor fijado en la barra de 06:00 de cada jornada).
    daily_R = R.where(hour == 6).groupby(day).max()
    median_prev20 = daily_R.rolling(20, min_periods=20).median().shift(1)
    comp_threshold = day.map(median_prev20)

    breakout_level = RH + k_buf * R
    stop_level = RH - stop_r * R

    window_hours = [hr_from, hr_from + 2, hr_from + 4]
    window_mask = hour.isin(window_hours)

    compressed = (R <= comp_max * comp_threshold) & comp_threshold.notna() & (R > 0)

    out = pd.DataFrame(index=idx)
    out["RH"] = RH
    out["RL"] = RL
    out["R"] = R
    out["comp_threshold"] = comp_threshold
    out["breakout_level"] = breakout_level
    out["stop_level"] = stop_level
    out["window_mask"] = window_mask.astype(float)
    out["compressed"] = compressed.astype(float)

    return hour, day, out


def indicators(df, hr_from, k_buf, comp_max, hold_max, stop_r):
    _, _, out = _compute(df, hr_from, k_buf, comp_max, hold_max, stop_r)
    return out


def generate_signals(df, hr_from, k_buf, comp_max, hold_max, stop_r):
    hour, day, out = _compute(df, hr_from, k_buf, comp_max, hold_max, stop_r)

    window_mask = out["window_mask"] > 0
    compressed = out["compressed"] > 0

    raw_breakout = (
        (df["close"] > out["breakout_level"])
        & window_mask
        & compressed
        & out["RH"].notna()
        & out["R"].notna()
    )
    raw_breakout = raw_breakout.fillna(False)

    # Una sola entrada por jornada: la primera barra de la ventana que rompe.
    first_in_day = raw_breakout.groupby(day).cumsum() == 1
    entries = (raw_breakout & first_in_day).fillna(False)

    # Salida (a): el cierre vuelve por debajo de RH - stop_r*R.
    exit_stop_raw = (df["close"] < out["stop_level"]) & out["RH"].notna()
    exit_stop_raw = exit_stop_raw.fillna(False)

    # Salida (b): hold_max barras de 2h desde la entrada.
    exit_hold_raw = entries.shift(hold_max).fillna(False).astype(bool)

    def defer_zero_hour(raw):
        raw = raw.astype(bool)
        on_zero = raw & (hour == 0)
        immediate = raw & (hour != 0)
        deferred = on_zero.shift(1).fillna(False).astype(bool)
        return (immediate | deferred).fillna(False)

    exit_stop = defer_zero_hour(exit_stop_raw)
    exit_hold = defer_zero_hour(exit_hold_raw)

    exits = (exit_stop | exit_hold).fillna(False)

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits