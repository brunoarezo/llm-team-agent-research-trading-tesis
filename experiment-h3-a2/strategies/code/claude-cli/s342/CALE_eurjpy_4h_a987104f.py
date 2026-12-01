import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_period": (5, 30, "int"),
    "hold_bars": (4, 14, "int"),
    "atr_period": (5, 30, "int"),
    "atr_mult": (0.5, 4.0, "float"),
}


def indicators(df, ma_period, hold_bars, atr_period, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    weekday = df.index.to_series().dt.weekday  # 0=lunes ... 6=domingo

    # media movil del cierre semanal previo (sobre barras cerradas)
    close_ma = close.rolling(ma_period, min_periods=ma_period).mean()

    # True Range y ATR clasico sobre barras cerradas
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    out = pd.DataFrame(index=df.index)
    out["weekday"] = weekday
    out["close_ma"] = close_ma
    out["atr"] = atr
    out["below_ma"] = (close < close_ma).astype(float)
    return out


def generate_signals(df, ma_period, hold_bars, atr_period, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, ma_period, hold_bars, atr_period, atr_mult)
    weekday = ind["weekday"]
    close_ma = ind["close_ma"]
    atr = ind["atr"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Deteccion de inicio de semana: primera barra cuyo weekday es menor o
    # igual al weekday de la barra anterior (es decir, se reinicia la cuenta
    # de dias, senal de cambio de semana), usando solo info ya conocida.
    weekday_prev = weekday.shift(1)
    new_week_start = (weekday < weekday_prev) | weekday_prev.isna()

    in_position = False
    entry_idx = -1
    entry_low = np.nan

    close_vals = close.values
    low_vals = low.values
    atr_vals = atr.values
    ma_vals = close_ma.values
    new_week_vals = new_week_start.values

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            stop_level = entry_low - atr_mult * atr_vals[entry_idx] if not np.isnan(atr_vals[entry_idx]) else -np.inf
            hit_stop = low_vals[i] < stop_level if not np.isnan(stop_level) else False
            time_exit = bars_held >= hold_bars
            if hit_stop or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_low = np.nan
            continue

        # condicion de entrada: primera barra completa de la semana,
        # con el cierre previo (semana anterior) por debajo de su media movil
        if new_week_vals[i] and i >= 1:
            if not np.isnan(ma_vals[i - 1]) and close_vals[i - 1] < ma_vals[i - 1]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_low = low_vals[i]

    return entries, exits