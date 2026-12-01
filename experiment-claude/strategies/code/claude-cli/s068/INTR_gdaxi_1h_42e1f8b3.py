import numpy as np
import pandas as pd

PARAM_SPACE = {
    "gap_z": (0.3, 2.0, "float"),
    "vol_n": (10, 60, "int"),
    "trend_n": (10, 100, "int"),
    "hold_max": (2, 8, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def _session_masks(index):
    hours = index.hour
    is_us_close_bar = hours == 20  # última barra antes de 21:00 UTC (20:00-21:00)
    is_eu_open_bar = hours == 7    # barra que abre a las 07:00 UTC
    is_entry_bar = hours == 8      # barra siguiente a la apertura europea
    return is_us_close_bar, is_eu_open_bar, is_entry_bar


def indicators(df, gap_z, vol_n, trend_n, hold_max, stop_atr):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    hourly_ret = close.pct_change()
    sigma = hourly_ret.rolling(vol_n, min_periods=vol_n).std()

    is_us_close_bar, is_eu_open_bar, _ = _session_masks(df.index)

    # Última close antes de 21:00 UTC del día anterior (propagada hacia adelante)
    prev_close_us = close.where(is_us_close_bar).ffill().shift(1)
    # Open de la barra de apertura europea (07:00 UTC), propagada hacia adelante
    eu_open = open_.where(is_eu_open_bar).ffill()

    gap = eu_open / prev_close_us - 1.0
    gz = gap / sigma

    trend_ma = close.rolling(trend_n, min_periods=trend_n).mean()
    trend_ref = close.where(is_us_close_bar).ffill().shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["gap"] = gap
    out["gz"] = gz
    out["sigma"] = sigma
    out["trend_ma"] = trend_ma
    out["trend_ref"] = trend_ref
    out["atr"] = atr
    return out


def generate_signals(df, gap_z, vol_n, trend_n, hold_max, stop_atr):
    ind = indicators(df, gap_z, vol_n, trend_n, hold_max, stop_atr)
    close = df["close"]

    is_us_close_bar, is_eu_open_bar, is_entry_bar = _session_masks(df.index)

    gz = ind["gz"]
    trend_ok = ind["trend_ref"] > ind["trend_ma"]

    gz_valid = gz.notna()
    trend_valid = trend_ok.notna()

    entries = is_entry_bar & gz_valid & (gz < -gap_z) & trend_valid & trend_ok
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    hours = df.index.hour
    atr_vals = ind["atr"].to_numpy()
    close_vals = close.to_numpy()

    for i in entry_idx:
        entry_price = close_vals[i]
        atr_i = atr_vals[i]
        stop_level = entry_price - stop_atr * atr_i if not np.isnan(atr_i) else -np.inf

        exit_pos = None
        # Buscar salida por hora objetivo, por tiempo máximo, o por stop
        limit = min(n - 1, i + hold_max)
        for j in range(i + 1, limit + 1):
            if close_vals[j] <= stop_level:
                exit_pos = j
                break
            if hours[j] == 15:  # cierre de la barra de las 15:00 UTC (antes del solape US)
                exit_pos = j
                break
            if j == limit:
                exit_pos = j
                break

        if exit_pos is None:
            exit_pos = limit

        exits.iloc[exit_pos] = True

    return entries, exits