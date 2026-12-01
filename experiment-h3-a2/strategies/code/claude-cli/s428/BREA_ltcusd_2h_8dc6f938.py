import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "margen_pct": (0.0, 1.5, "float"),
    "ventana_barras": (3, 24, "int"),
    "rango_lookback": (4, 40, "int"),
    "hold_barras": (3, 36, "int"),
}


def _weekend_range(df):
    """Calcula, de forma causal, el máximo/mínimo del fin de semana vigente
    y marca el primer bar de cada semana (primer bar tras el fin de semana)."""
    dow = df.index.dayofweek  # lunes=0 ... domingo=6
    is_weekend = pd.Series((dow == 5) | (dow == 6), index=df.index)

    # bloques consecutivos de weekend / no-weekend (causal: solo usa el bar actual y el anterior)
    is_weekend_prev = is_weekend.shift(1, fill_value=False)
    block_id = (is_weekend != is_weekend_prev).cumsum()

    wh = df["high"].where(is_weekend)
    wl = df["low"].where(is_weekend)

    running_high = wh.groupby(block_id).cummax()
    running_low = wl.groupby(block_id).cummin()

    # se mantiene el último valor de fin de semana ya cerrado (ffill = solo pasado)
    weekend_high = running_high.ffill()
    weekend_low = running_low.ffill()

    # primer bar de la semana = primer bar no-weekend inmediatamente después de un weekend
    new_week_start = (~is_weekend) & is_weekend_prev

    return weekend_high, weekend_low, new_week_start, is_weekend


def indicators(df, margen_pct, ventana_barras, rango_lookback, hold_barras):
    weekend_high, weekend_low, new_week_start, is_weekend = _weekend_range(df)

    weekend_width = weekend_high / weekend_low - 1.0

    # anchura registrada solo en el instante en que se vuelve utilizable (apertura del lunes)
    width_at_transition = weekend_width.where(new_week_start)
    compact = width_at_transition.dropna()
    median_compact = compact.shift(1).rolling(
        window=rango_lookback, min_periods=max(2, rango_lookback // 2)
    ).median()
    width_median_threshold = median_compact.reindex(df.index).ffill()

    week_id = new_week_start.cumsum()
    bars_into_week = df.groupby(week_id).cumcount()

    breakout_level = weekend_high * (1.0 + margen_pct / 100.0)

    out = pd.DataFrame(index=df.index)
    out["weekend_high"] = weekend_high
    out["weekend_low"] = weekend_low
    out["weekend_width"] = weekend_width
    out["width_median_threshold"] = width_median_threshold
    out["bars_into_week"] = bars_into_week
    out["breakout_level"] = breakout_level
    out["is_weekend"] = is_weekend.astype(float)
    return out


def generate_signals(df, margen_pct, ventana_barras, rango_lookback, hold_barras):
    ind = indicators(df, margen_pct, ventana_barras, rango_lookback, hold_barras)

    weekend_high = ind["weekend_high"]
    breakout_level = ind["breakout_level"]
    width_ok = ind["weekend_width"] < ind["width_median_threshold"]
    within_window = ind["bars_into_week"] < ventana_barras

    close = df["close"]

    raw_entry = (close > breakout_level) & width_ok & within_window
    entries = raw_entry.fillna(False)

    # ---- bars_since_entry, calculado solo con información ya conocida (entries pasados) ----
    pos = np.arange(len(df))
    entry_pos = np.where(entries.values, pos, -1)
    last_entry_pos = pd.Series(entry_pos, index=df.index).replace(-1, np.nan).ffill()
    bars_since_entry = pos - last_entry_pos.values  # NaN hasta la primera entrada

    hold_exit = pd.Series(bars_since_entry >= hold_barras, index=df.index).fillna(False)

    # (a) ruptura fallida: el cierre vuelve a caer por debajo del máximo del rango de fin de semana
    failed_breakout = (close < weekend_high).fillna(False)

    # (c) cierre del viernes: última barra de 2h del viernes antes de que empiece el fin de semana
    dow = df.index.dayofweek
    hour = df.index.hour
    friday_close = pd.Series((dow == 4) & (hour >= 22), index=df.index)

    exits = (failed_breakout | hold_exit | friday_close).fillna(False)

    return entries, exits