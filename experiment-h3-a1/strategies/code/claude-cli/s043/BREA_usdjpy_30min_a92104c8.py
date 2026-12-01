import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_ini": (5, 10, "int"),
    "rango_max": (0.3, 1.5, "float"),
    "atr_n": (5, 30, "int"),
    "win_bars": (2, 12, "int"),
    "hold_bars": (2, 20, "int"),
}

# Apertura aproximada de Nueva York en UTC (hora fija de mercado, no es un parámetro libre)
NY_OPEN_HOUR = 12


def _atr_diario_shifted(df, atr_n):
    """ATR diario calculado únicamente con días ya cerrados (shift(1)),
    de modo que el valor asignado al día D nunca usa datos del propio día D."""
    daily = df.resample("D").agg({"high": "max", "low": "min", "close": "last"})
    daily = daily.dropna(how="all")
    prev_close = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    return atr.shift(1)


def indicators(df, hora_ini, rango_max, atr_n, win_bars, hold_bars):
    day = df.index.normalize()
    hour = df.index.hour

    night_mask = hour < hora_ini

    # Máximo/mínimo acumulado del rango nocturno, solo con barras < hora_ini,
    # luego se propaga (ffill) dentro del mismo día hacia las barras posteriores.
    night_high = df["high"].where(night_mask).groupby(day).cummax()
    night_low = df["low"].where(night_mask).groupby(day).cummin()
    night_high = night_high.groupby(day).ffill()
    night_low = night_low.groupby(day).ffill()

    night_width = night_high - night_low
    night_mid = (night_high + night_low) / 2.0

    atr_daily_shifted = _atr_diario_shifted(df, atr_n)
    atr_bar = pd.Series(atr_daily_shifted.reindex(day).to_numpy(), index=df.index)

    out = pd.DataFrame(index=df.index)
    out["night_high"] = night_high
    out["night_low"] = night_low
    out["night_width"] = night_width
    out["night_mid"] = night_mid
    out["atr_bar"] = atr_bar
    out["hour"] = pd.Series(hour, index=df.index)
    return out


def generate_signals(df, hora_ini, rango_max, atr_n, win_bars, hold_bars):
    ind = indicators(df, hora_ini, rango_max, atr_n, win_bars, hold_bars)

    close = df["close"].to_numpy()
    hour = ind["hour"].to_numpy()
    night_high = ind["night_high"].to_numpy()
    night_mid = ind["night_mid"].to_numpy()
    night_width = ind["night_width"].to_numpy()
    atr_bar = ind["atr_bar"].to_numpy()

    day_index = df.index.normalize()
    day_codes = day_index.to_numpy()

    n = len(df)

    # Índice de barra dentro de la ventana de vigilancia de cada día (0,1,2,... desde hora_ini)
    in_window_series = pd.Series(hour >= hora_ini, index=df.index)
    counter = in_window_series.groupby(day_index).cumsum()
    session_idx = np.where(in_window_series.to_numpy(), counter.to_numpy() - 1, -1)

    valid_range = (~np.isnan(atr_bar)) & (~np.isnan(night_width)) & (
        night_width < rango_max * atr_bar
    )
    breakout = close > night_high
    in_watch = (session_idx >= 0) & (session_idx < win_bars)
    candidate = in_watch & breakout & valid_range

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    position_open = False
    entry_day = None
    bars_held = 0
    entered_today_day = None  # bloquea una segunda entrada el mismo día

    for i in range(n):
        d = day_codes[i]

        if entered_today_day is not None and d != entered_today_day:
            entered_today_day = None

        if position_open:
            bars_held += 1
            force_exit = hour[i] >= NY_OPEN_HOUR
            time_exit = bars_held >= hold_bars
            fail_exit = (not np.isnan(night_mid[i])) and (close[i] < night_mid[i])
            day_change = d != entry_day
            if force_exit or time_exit or fail_exit or day_change:
                exits[i] = True
                position_open = False
                continue

        if (not position_open) and candidate[i] and entered_today_day != d:
            entries[i] = True
            position_open = True
            entry_day = d
            entered_today_day = d
            bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits