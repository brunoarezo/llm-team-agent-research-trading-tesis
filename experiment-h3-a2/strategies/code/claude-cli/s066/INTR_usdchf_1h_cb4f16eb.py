import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_ma": (10, 60, "int"),
    "atr_period": (7, 21, "int"),
    "target_mult": (1.0, 4.0, "float"),
    "stop_mult": (1.0, 4.0, "float"),
    "hold_max": (6, 48, "int"),
}


def _session_prev_low(df):
    # Rango de sesión = día calendario. Se usa el mínimo del día previo
    # completo (ya cerrado), disponible para todas las barras del día actual.
    day = df.index.normalize()
    daily_low = df["low"].groupby(day).transform("min")
    day_series = pd.Series(day, index=df.index)
    prev_day_low = pd.Series(index=df.index, dtype=float)
    # mínimo diario por día calendario, luego desplazado un día hacia adelante
    unique_days = day_series.drop_duplicates()
    daily_low_by_day = df["low"].groupby(day).min()
    prev_by_day = daily_low_by_day.shift(1)
    prev_day_low = day_series.map(prev_by_day)
    return prev_day_low


def indicators(df, trend_ma, atr_period, target_mult, stop_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(trend_ma, min_periods=trend_ma).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    rango_bajo = _session_prev_low(df)

    perforacion = (low < rango_bajo) & (close > rango_bajo)
    tendencia_alcista = close > ma

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["atr"] = atr
    out["rango_bajo"] = rango_bajo
    out["perforacion"] = perforacion.astype(float)
    out["tendencia_alcista"] = tendencia_alcista.astype(float)
    return out


def generate_signals(df, trend_ma, atr_period, target_mult, stop_mult, hold_max):
    ind = indicators(df, trend_ma, atr_period, target_mult, stop_mult, hold_max)

    close = df["close"]
    atr = ind["atr"]

    setup = (ind["perforacion"] > 0) & (ind["tendencia_alcista"] > 0) & atr.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    close_vals = close.values
    atr_vals = atr.values
    setup_vals = setup.values

    in_position = False
    entry_price = np.nan
    bars_held = 0

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            price = close_vals[i]
            target = entry_price + target_mult * atr_entry
            stop = entry_price - stop_mult * atr_entry
            if price >= target or price <= stop or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                bars_held = 0
        else:
            if setup_vals[i]:
                entries_arr[i] = True
                in_position = True
                entry_price = close_vals[i]
                atr_entry = atr_vals[i]
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits