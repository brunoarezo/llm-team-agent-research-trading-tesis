import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_fix": (14, 18, "int"),
    "n_pre": (2, 8, "int"),
    "hold_bars": (2, 8, "int"),
    "lookback_sesiones": (10, 40, "int"),
    "dias_activos_code": (0, 2, "int"),
}


def _session_time_since_open(idx):
    return idx.hour * 60 + idx.minute


def _session_date(idx):
    return idx.normalize()


def indicators(df, hora_fix, n_pre, hold_bars, lookback_sesiones, dias_activos_code):
    idx = df.index
    minute_of_day = idx.hour * 60 + idx.minute
    fix_minute = hora_fix * 60

    session_date = pd.Series(idx.normalize(), index=idx)

    dow = pd.Series(idx.dayofweek, index=idx)

    dias_sets = [
        {0, 1, 2, 3, 4},
        {2, 3},
        {0, 4},
    ]
    dias_activos = dias_sets[int(dias_activos_code) % len(dias_sets)]
    es_dia_activo = dow.isin(dias_activos)

    tick_vol = df["volume"].fillna(0.0)
    cum_tick_vol_dia = tick_vol.groupby(session_date).cumsum()

    open_dia = df["open"].groupby(session_date).transform("first")
    ret_acum_dia = (df["close"] - open_dia) / open_dia.replace(0, np.nan)

    minute_series = pd.Series(minute_of_day, index=idx)
    key = session_date.astype(str) + "_" + minute_series.astype(str)

    df_tmp = pd.DataFrame({
        "session_date": session_date,
        "minute": minute_series,
        "cum_tick_vol": cum_tick_vol_dia,
    })

    med_hist = pd.Series(index=idx, dtype=float)
    grouped = df_tmp.groupby("minute")
    for minute_val, sub in grouped:
        vals = sub["cum_tick_vol"]
        rolling_med = vals.shift(1).rolling(window=lookback_sesiones, min_periods=max(3, lookback_sesiones // 3)).median()
        med_hist.loc[sub.index] = rolling_med.values

    flujo_alto = cum_tick_vol_dia > med_hist

    dist_to_fix = fix_minute - minute_of_day
    barra_pre_fix = pd.Series(dist_to_fix == (15 * n_pre), index=idx)
    barra_fix = pd.Series(minute_of_day == fix_minute, index=idx)

    out = pd.DataFrame(index=idx)
    out["minute_of_day"] = minute_of_day
    out["dow"] = dow
    out["es_dia_activo"] = es_dia_activo.astype(float)
    out["cum_tick_vol_dia"] = cum_tick_vol_dia
    out["mediana_hist_vol"] = med_hist
    out["flujo_alto"] = flujo_alto.astype(float)
    out["ret_acum_dia"] = ret_acum_dia
    out["barra_pre_fix"] = barra_pre_fix.astype(float)
    out["barra_fix"] = barra_fix.astype(float)
    return out


def generate_signals(df, hora_fix, n_pre, hold_bars, lookback_sesiones, dias_activos_code):
    ind = indicators(df, hora_fix, n_pre, hold_bars, lookback_sesiones, dias_activos_code)

    entries = (
        (ind["barra_pre_fix"] == 1.0)
        & (ind["es_dia_activo"] == 1.0)
        & (ind["flujo_alto"] == 1.0)
        & (ind["ret_acum_dia"] < 0)
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.values)
    barra_fix_vals = ind["barra_fix"].values

    for pos in entry_positions:
        found = False
        limit = min(n, pos + hold_bars + 1)
        for j in range(pos + 1, limit):
            if barra_fix_vals[j] == 1.0:
                exits.iloc[j] = True
                found = True
                break
        if not found:
            exit_pos = pos + hold_bars
            if exit_pos < n:
                exits.iloc[exit_pos] = True
            else:
                exits.iloc[n - 1] = True

    entries = entries & (~exits)

    return entries, exits