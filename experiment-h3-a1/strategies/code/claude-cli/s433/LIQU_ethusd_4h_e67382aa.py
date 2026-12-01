import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_hour": (0, 23, "int"),
    "hold_bars": (4, 16, "int"),
    "vol_lookback": (20, 200, "int"),
    "vol_max_pct": (0.5, 1.0, "float"),
    "stop_pct": (0.03, 0.15, "float"),
}


def indicators(df, entry_hour, hold_bars, vol_lookback, vol_max_pct, stop_pct):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))

    # Volatilidad realizada (desviación estándar de los retornos log) usando
    # solo información pasada (ventana móvil hacia atrás).
    realized_vol = log_ret.rolling(window=vol_lookback, min_periods=vol_lookback).std()

    # Percentil rolling (expanding hasta 250 observaciones) del nivel de
    # volatilidad actual respecto a su propio historial reciente, sin usar
    # información futura: para cada barra se compara contra las 250 barras
    # previas (incluyéndose a sí misma).
    def _rolling_rank_pct(s, window):
        out = np.full(len(s), np.nan)
        vals = s.values
        for i in range(len(vals)):
            if np.isnan(vals[i]):
                continue
            start = max(0, i - window + 1)
            window_vals = vals[start:i + 1]
            window_vals = window_vals[~np.isnan(window_vals)]
            if len(window_vals) == 0:
                continue
            out[i] = (window_vals <= vals[i]).sum() / len(window_vals)
        return pd.Series(out, index=s.index)

    vol_percentile = _rolling_rank_pct(realized_vol, 250)

    is_friday = (df.index.dayofweek == 4)
    hour = df.index.hour
    bar_hours = sorted(set(hour))
    bar_hours_arr = np.array(bar_hours)
    # Hora de barra efectiva más cercana (por abajo) a entry_hour dentro de
    # las horas realmente presentes en el índice de 4h.
    eligible_hours = bar_hours_arr[bar_hours_arr <= entry_hour]
    effective_hour = eligible_hours.max() if len(eligible_hours) > 0 else bar_hours_arr.min()

    is_friday_entry_hour = is_friday & (hour == effective_hour)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["realized_vol"] = realized_vol
    out["vol_percentile"] = vol_percentile
    out["is_friday_entry_bar"] = is_friday_entry_hour.astype(float)
    out["vol_max_pct_threshold"] = float(vol_max_pct)
    return out


def generate_signals(df, entry_hour, hold_bars, vol_lookback, vol_max_pct, stop_pct):
    ind = indicators(df, entry_hour, hold_bars, vol_lookback, vol_max_pct, stop_pct)
    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    calm_ok = ind["vol_percentile"] <= vol_max_pct
    candidate_entry = ind["is_friday_entry_bar"].astype(bool) & calm_ok.fillna(False)

    in_position = False
    entry_idx = None
    entry_price = None

    for i in range(n):
        if not in_position:
            if candidate_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close.iloc[i]
        else:
            bars_held = i - entry_idx
            cum_ret = (close.iloc[i] / entry_price) - 1.0
            hit_time = bars_held >= hold_bars
            hit_stop = cum_ret <= -stop_pct
            if hit_time or hit_stop:
                exits.iloc[i] = True
                in_position = False
                entry_idx = None
                entry_price = None

    return entries, exits