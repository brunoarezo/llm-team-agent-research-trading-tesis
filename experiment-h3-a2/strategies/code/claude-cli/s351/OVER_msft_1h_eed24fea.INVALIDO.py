import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "sma_n": (5, 30, "int"),
    "atr_n": (5, 30, "int"),
    "vol_pct": (0.3, 0.9, "float"),
    "hold_max": (1, 5, "int"),
}


def _session_last_bar_mask(df):
    dates = df.index.normalize()
    next_dates = pd.Series(dates).shift(-1)
    is_last = (dates != next_dates.values)
    return pd.Series(is_last, index=df.index)


def indicators(df, sma_n, atr_n, vol_pct, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    is_last_bar = _session_last_bar_mask(df)

    # Serie diaria de cierres de sesion (solo materializados), indexada por fecha de sesion
    session_date = df.index.normalize()
    daily_close = close[is_last_bar]
    daily_date = session_date[is_last_bar.values]
    daily_close_series = pd.Series(daily_close.values, index=daily_date)

    # Media de los ultimos sma_n cierres de sesion, desplazada una barra (no incluye el cierre de hoy)
    daily_sma = daily_close_series.rolling(sma_n, min_periods=sma_n).mean().shift(1)

    # True range intradia por barra, agregado a rango diario (max high - min low del dia)
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    daily_high = df["high"].groupby(session_date).max()
    daily_low = df["low"].groupby(session_date).min()
    daily_prev_close = daily_close_series.shift(1)
    daily_tr = pd.concat([
        (daily_high - daily_low),
        (daily_high - daily_prev_close).abs(),
        (daily_low - daily_prev_close).abs(),
    ], axis=1).max(axis=1)

    daily_atr = daily_tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)
    daily_atr_pctile = daily_atr.rolling(250, min_periods=50).quantile(vol_pct).shift(1)

    # Mapear series diarias (indexadas por fecha de sesion) a cada barra de esa sesion
    sma_mapped = session_date.map(daily_sma)
    atr_mapped = session_date.map(daily_atr)
    atr_pctile_mapped = session_date.map(daily_atr_pctile)

    out = pd.DataFrame(index=df.index)
    out["is_last_bar"] = is_last_bar.astype(float)
    out["daily_sma_close"] = sma_mapped.values
    out["daily_atr"] = atr_mapped.values
    out["daily_atr_pctile_thresh"] = atr_pctile_mapped.values
    out["close_below_sma"] = (close.values - sma_mapped.values)
    out["atr_below_thresh"] = (atr_mapped.values - atr_pctile_mapped.values)
    out["tr_bar"] = tr.values
    return out


def generate_signals(df, sma_n, atr_n, vol_pct, hold_max):
    ind = indicators(df, sma_n, atr_n, vol_pct, hold_max)
    close = df["close"]

    is_last_bar = ind["is_last_bar"] > 0.5
    weak_close = ind["close_below_sma"] < 0
    low_vol_regime = ind["atr_below_thresh"] < 0

    valid = ind["daily_sma_close"].notna() & ind["daily_atr_pctile_thresh"].notna()

    entries = (is_last_bar & weak_close & low_vol_regime & valid).fillna(False)

    # Salida: primera barra de la siguiente sesion regular (la barra siguiente a la de entrada,
    # dado que la entrada solo ocurre en la ultima barra de la sesion)
    exits_from_entry = entries.shift(1).fillna(False)

    # Salida de seguridad: si tras entrar no se cerro en hold_max barras, forzar cierre
    n = len(df)
    entries_arr = entries.values
    exits_arr = np.zeros(n, dtype=bool)

    open_since = -1
    bars_open = 0
    for i in range(n):
        if open_since >= 0:
            bars_open += 1
            # cierre normal: la barra siguiente a la de entrada
            if i == open_since + 1:
                exits_arr[i] = True
                open_since = -1
                bars_open = 0
            elif bars_open >= hold_max:
                exits_arr[i] = True
                open_since = -1
                bars_open = 0
        if entries_arr[i] and open_since < 0:
            open_since = i
            bars_open = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits