import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (10, 120, "int"),      # dias (sesiones US) para media/desv. de r_us
    "umbral_z": (0.5, 3.0, "float"),  # umbral de entrada en desviaciones tipicas
    "gap_max": (0.1, 1.5, "float"),   # fraccion maxima de r_us ya descontada por el hueco
    "hold_bars": (1, 10, "int"),      # barras de 30min que se mantiene la posicion
}


def _us_session_returns(df_b, ventana):
    """Retorno de cada sesion completa del sp500, indexado por el timestamp
    de su ULTIMA barra (momento en que ese retorno queda definitivamente
    conocido). z_us se calcula con media/desv. de sesiones ESTRICTAMENTE
    anteriores (shift(1) antes del rolling), nunca de la sesion actual."""
    day_b = df_b.index.normalize()
    first_open = df_b.groupby(day_b)["open"].first()
    last_close = df_b.groupby(day_b)["close"].last()
    ts_series = pd.Series(df_b.index, index=df_b.index)
    last_ts = ts_series.groupby(day_b).last()

    r_us_by_day = (last_close - first_open) / first_open

    daily = pd.DataFrame({"r_us": r_us_by_day.values}, index=pd.DatetimeIndex(last_ts.values))
    daily = daily.sort_index()

    baseline = daily["r_us"].shift(1)
    daily["mean_r_us"] = baseline.rolling(ventana, min_periods=ventana).mean()
    daily["std_r_us"] = baseline.rolling(ventana, min_periods=ventana).std()
    daily["z_us"] = (daily["r_us"] - daily["mean_r_us"]) / daily["std_r_us"]
    return daily


def _attach_to_ni225(df_a, daily):
    """Empareja cada barra del ni225 con la ULTIMA sesion del sp500 ya
    cerrada en ese instante (merge_asof backward: solo usa filas de
    'daily' con timestamp <= timestamp de la barra del ni225)."""
    left = pd.DataFrame({"_ts": df_a.index})
    right = daily.reset_index().rename(columns={"index": "_ts"})
    merged = pd.merge_asof(
        left, right, on="_ts", direction="backward", allow_exact_matches=True
    )
    merged.index = df_a.index
    return merged


def indicators(df_a, df_b, ventana, umbral_z, gap_max, hold_bars):
    daily = _us_session_returns(df_b, ventana)
    merged = _attach_to_ni225(df_a, daily)

    r_us = merged["r_us"]
    mean_r_us = merged["mean_r_us"]
    std_r_us = merged["std_r_us"]
    z_us = merged["z_us"]

    day_a = pd.Series(df_a.index.normalize(), index=df_a.index)
    first_open_a = df_a.groupby(day_a)["open"].first()
    last_close_a = df_a.groupby(day_a)["close"].last()
    prev_close_a = last_close_a.shift(1)  # cierre del dia PREVIO de tokio (ya conocido)
    gap_daily = (first_open_a - prev_close_a) / prev_close_a
    gap = day_a.map(gap_daily)

    gap_thr = gap_max * r_us

    bar_of_day = df_a.groupby(day_a).cumcount()  # causal: solo cuenta filas <= i del dia
    is_first_bar = (bar_of_day == 0).astype(int)

    out = pd.DataFrame(index=df_a.index)
    out["r_us"] = r_us.values
    out["mean_r_us"] = mean_r_us.values
    out["std_r_us"] = std_r_us.values
    out["z_us"] = z_us.values
    out["gap"] = gap.values
    out["gap_thr"] = gap_thr.values
    out["is_first_bar"] = is_first_bar.values
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, gap_max, hold_bars):
    ind = indicators(df_a, df_b, ventana, umbral_z, gap_max, hold_bars)

    day_a = pd.Series(df_a.index.normalize(), index=df_a.index)
    is_first_bar = ind["is_first_bar"].astype(bool)

    r_us = ind["r_us"]
    z_us = ind["z_us"]
    gap = ind["gap"]
    gap_thr = ind["gap_thr"]

    valid = r_us.notna() & z_us.notna() & gap.notna()
    cond_entry = (
        is_first_bar
        & valid
        & (r_us > 0.0)
        & (z_us > umbral_z)
        & (gap < gap_thr)
    ).fillna(False)

    n = len(df_a)
    cond_arr = cond_entry.to_numpy()
    day_arr = day_a.to_numpy()

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)

    in_pos = False
    entry_idx = -1
    entry_day_val = None

    for i in range(n):
        exited_this_bar = False
        if in_pos:
            bars_held = i - entry_idx
            day_changed = day_arr[i] != entry_day_val  # fuerza cierre si cambia el dia
            if bars_held >= hold_bars or day_changed:
                salidas_largo_arr[i] = True
                in_pos = False
                exited_this_bar = True
        if (not in_pos) and (not exited_this_bar) and cond_arr[i]:
            entradas_largo_arr[i] = True
            in_pos = True
            entry_idx = i
            entry_day_val = day_arr[i]

    entradas_largo = pd.Series(entradas_largo_arr, index=df_a.index)
    salidas_largo = pd.Series(salidas_largo_arr, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto