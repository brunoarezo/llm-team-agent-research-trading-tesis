import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "pct_rango": (0.10, 0.60, "float"),
    "hold_bars": (2, 20, "int"),
    "tp_atr": (0.5, 4.0, "float"),
    "n_atr": (5, 30, "int"),
}


def _weekly_range_pct_position(df):
    """
    Para cada barra, calcula la posición del cierre de la última barra
    del viernes anterior dentro del rango [minimo, maximo] de esa semana
    (semana natural ISO), usando solo información ya conocida hasta ese
    momento (no se usa el rango final de la semana en curso, solo el de
    semanas ya cerradas).
    """
    week_id = df.index.isocalendar().year.astype(str) + "-W" + df.index.isocalendar().week.astype(str)

    # rango (min, max) de cada semana calculado únicamente con las barras
    # ya transcurridas de esa semana (expanding dentro del grupo semanal)
    grp = df.groupby(week_id)
    running_min = grp["low"].cummin()
    running_max = grp["high"].cummax()

    # último valor de cada semana (cierre + rango acumulado hasta el final
    # de esa semana), obtenido tomando el último registro de cada grupo
    last_close = grp["close"].transform("last")
    week_last_idx = grp.cumcount(ascending=False) == 0  # True en la última barra de la semana
    week_min_final = running_min.where(week_last_idx).groupby(week_id).transform("last")
    week_max_final = running_max.where(week_last_idx).groupby(week_id).transform("last")
    week_close_final = last_close  # ya es el cierre final de la semana (igual en todas las filas del grupo)

    rng = (week_max_final - week_min_final).replace(0, np.nan)
    pos_pct = (week_close_final - week_min_final) / rng  # posición del cierre semanal en su rango [0,1]

    return week_id, pos_pct, week_close_final, week_min_final, week_max_final


def indicators(df, pct_rango, hold_bars, tp_atr, n_atr):
    week_id, pos_pct, week_close_final, week_min_final, week_max_final = _weekly_range_pct_position(df)

    # posición del cierre de la semana ANTERIOR (la que acaba de cerrar),
    # visible solo a partir de la primera barra de la semana siguiente
    prev_week_pos = pos_pct.groupby(week_id).transform("first").shift(1)
    # el shift(1) desplaza el valor un puesto en el índice de filas; como
    # pos_pct es constante dentro de cada semana, esto equivale a "traer
    # el valor de la semana anterior" en la primera fila de la semana actual
    prev_week_pos = pos_pct.shift(1).where(df.index.to_series().groupby(week_id).cumcount() == 0)
    prev_week_pos = prev_week_pos.groupby(week_id).ffill()
    # como respaldo, forward-fill dentro de cada semana partiendo del valor
    # asignado en su primera barra (no usa datos futuros, solo propaga hacia
    # adelante el valor ya conocido al inicio de la semana)

    is_first_bar_of_week = df.index.to_series().groupby(week_id).cumcount() == 0

    # ATR simple (rango verdadero) sobre n_atr barras, sin usar futuro
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    out = pd.DataFrame(index=df.index)
    out["prev_week_close_pos_pct"] = prev_week_pos
    out["is_first_bar_of_week"] = is_first_bar_of_week.astype(float)
    out["atr"] = atr
    out["pct_rango_umbral"] = pct_rango
    return out


def generate_signals(df, pct_rango, hold_bars, tp_atr, n_atr):
    ind = indicators(df, pct_rango, hold_bars, tp_atr, n_atr)

    is_first_bar = ind["is_first_bar_of_week"] > 0.5
    prev_pos = ind["prev_week_close_pos_pct"]

    entries = is_first_bar & prev_pos.notna() & (prev_pos < pct_rango)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_price = np.nan
    entry_atr = np.nan
    bars_since_entry = None

    entry_idx_list = np.flatnonzero(entries.to_numpy())
    close_vals = df["close"].to_numpy()
    atr_vals = ind["atr"].to_numpy()

    active_entry_price = None
    active_entry_atr = None
    active_entry_pos = None

    exits_arr = np.zeros(n, dtype=bool)
    entries_arr = entries.to_numpy()

    in_position = False
    for i in range(n):
        if not in_position and entries_arr[i]:
            in_position = True
            active_entry_price = close_vals[i]
            active_entry_atr = atr_vals[i] if not math.isnan(atr_vals[i]) else 0.0
            active_entry_pos = i
            continue

        if in_position:
            bars_held = i - active_entry_pos
            tp_level = active_entry_price + tp_atr * active_entry_atr
            hit_tp = close_vals[i] >= tp_level if active_entry_atr > 0 else False
            hit_time = bars_held >= hold_bars

            if hit_tp or hit_time:
                exits_arr[i] = True
                in_position = False
                active_entry_price = None
                active_entry_atr = None
                active_entry_pos = None

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits