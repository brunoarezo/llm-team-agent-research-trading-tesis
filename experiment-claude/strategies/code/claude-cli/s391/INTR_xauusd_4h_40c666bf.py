import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_sem": (1, 4, "int"),
    "umbral_ret": (-0.03, 0.01, "float"),
    "ma_filtro": (0, 220, "int"),
    "hold_bars": (2, 15, "int"),
}


def _week_id(index):
    iso = index.isocalendar()
    return iso["year"].astype(int) * 100 + iso["week"].astype(int)


def indicators(df, n_sem, umbral_ret, ma_filtro, hold_bars):
    close = df["close"]
    week_id = pd.Series(_week_id(df.index), index=df.index)

    is_new_week = week_id.ne(week_id.shift(1))
    is_new_week.iloc[0] = False

    # Close de la última barra de cada semana ya cerrada (sin mirar el futuro):
    # usamos el close de la barra inmediatamente anterior al cambio de semana,
    # que corresponde al último close conocido de la semana previa.
    last_close_prev_week = close.shift(1).where(is_new_week)
    last_close_prev_week = last_close_prev_week.ffill()

    # Retorno de la semana previa frente a n_sem semanas atrás (en términos de
    # "último close de esa semana"), usando solo valores ya materializados.
    week_marker = last_close_prev_week.where(is_new_week)
    week_marker_ffill = week_marker.ffill()
    week_marker_shifted = week_marker_ffill.shift(1)
    # para obtener n_sem semanas atrás, contamos sobre los marcadores de cambio de semana
    week_change_values = week_marker.dropna()
    ret_prev_week = pd.Series(np.nan, index=df.index)
    if len(week_change_values) > n_sem:
        vals = week_change_values.values
        ret_vals = np.full(len(vals), np.nan)
        ret_vals[n_sem:] = (vals[n_sem:] - vals[:-n_sem]) / vals[:-n_sem]
        ret_series = pd.Series(ret_vals, index=week_change_values.index)
        ret_prev_week.loc[ret_series.index] = ret_series.values
    ret_prev_week = ret_prev_week.ffill()

    if ma_filtro and ma_filtro > 0:
        ma = close.rolling(window=ma_filtro, min_periods=ma_filtro).mean()
    else:
        ma = pd.Series(np.nan, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["is_new_week"] = is_new_week.astype(float)
    out["last_close_prev_week"] = last_close_prev_week
    out["ret_prev_week"] = ret_prev_week
    out["ma_filtro"] = ma
    out["close"] = close
    return out


def generate_signals(df, n_sem, umbral_ret, ma_filtro, hold_bars):
    ind = indicators(df, n_sem, umbral_ret, ma_filtro, hold_bars)
    close = df["close"]

    is_new_week = ind["is_new_week"] > 0.5
    ret_prev_week = ind["ret_prev_week"]
    ma = ind["ma_filtro"]

    cond_ret = ret_prev_week < umbral_ret
    if ma_filtro and ma_filtro > 0:
        cond_ma = close > ma
    else:
        cond_ma = pd.Series(True, index=df.index)

    entries = is_new_week & cond_ret.fillna(False) & cond_ma.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_idx = np.where(entries.values)[0]

    high = df["high"].values
    close_vals = close.values

    for idx in entry_idx:
        exit_idx = min(idx + hold_bars, n - 1)
        # salida anticipada si close supera el máximo de las hold_bars previas
        # a la entrada (breakout del rango previo al arranque de semana)
        lookback_start = max(0, idx - hold_bars)
        ref_high = np.max(high[lookback_start:idx + 1]) if idx + 1 > lookback_start else high[idx]
        early_exit_idx = None
        for j in range(idx + 1, exit_idx + 1):
            if close_vals[j] > ref_high:
                early_exit_idx = j
                break
        final_idx = early_exit_idx if early_exit_idx is not None else exit_idx
        exits.iloc[final_idx] = True

    return entries, exits