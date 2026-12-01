import pandas as pd
import numpy as np

PARAM_SPACE = {
    "m": (0.5, 2.5, "float"),
    "vol_window": (60, 340, "int"),
    "vol_ratio": (0.6, 1.8, "float"),
    "vol_median_window": (15, 75, "int"),
    "stop_mult": (0.6, 2.6, "float"),
}


def _compute(df, m, vol_window, vol_ratio, vol_median_window, stop_mult):
    """Calculos comunes reutilizados por indicators() y generate_signals().
    Todo se apoya exclusivamente en datos hasta la barra actual (o barras
    pasadas via shift positivo): no hay lookahead."""
    close = df["close"].astype(float)
    volume = df["volume"].astype(float)

    idx = df.index
    hour = idx.hour
    minute = idx.minute

    # Barra de settlement: la que cierra a las 14:30 (hora del feed, se asume
    # ya alineada a ET). Las "2 barras que preceden" son esta y la anterior;
    # se compara contra el close de 2 barras atras (justo antes de la ventana).
    settlement_mask = pd.Series((hour == 14) & (minute == 30), index=idx)

    log_close = np.log(close)
    ret1 = log_close.diff()  # retorno de 30min, solo usa pasado/actual

    min_p_vol = max(20, vol_window // 4)
    v = ret1.rolling(vol_window, min_periods=min_p_vol).std()

    level_before = close.shift(2)  # close 2 barras antes del cierre de settlement
    r_set_full = np.log(close / level_before)
    r_set = r_set_full.where(settlement_mask)

    threshold = -m * v  # nivel continuo del filtro de desplazamiento

    # Volumen de la ventana de settlement = suma de las 2 barras de la ventana
    settlement_vol_full = volume + volume.shift(1)
    settlement_vol = settlement_vol_full.where(settlement_mask)

    # Mediana movil de vol de settlement sobre sesiones pasadas (excluye la
    # sesion actual via shift(1) para no usar informacion futura del dia).
    settle_rows = settlement_mask.values
    settle_dates = np.array(idx.date)[settle_rows]
    settle_vol_vals = settlement_vol.values[settle_rows]

    min_p_med = max(5, vol_median_window // 3)
    s = pd.Series(settle_vol_vals, index=pd.Index(settle_dates))
    med_series = s.rolling(vol_median_window, min_periods=min_p_med).median().shift(1)
    med_map = med_series.to_dict()

    dates_arr = np.array(idx.date)
    vol_med = pd.Series(pd.Series(dates_arr, index=idx).map(med_map).values, index=idx)

    vol_ratio_actual = settlement_vol / vol_med
    stop_distance = stop_mult * v

    out = pd.DataFrame(
        {
            "r_set": r_set,
            "v": v,
            "threshold": threshold,
            "settlement_vol": settlement_vol,
            "vol_med": vol_med,
            "vol_ratio_actual": vol_ratio_actual,
            "stop_distance": stop_distance,
        },
        index=idx,
    )

    extra = {
        "settlement_mask": settlement_mask,
        "level_before": level_before,
        "close": close,
        "vol_ratio_param": vol_ratio,
    }
    return out, extra


def indicators(df, m, vol_window, vol_ratio, vol_median_window, stop_mult):
    out, _ = _compute(df, m, vol_window, vol_ratio, vol_median_window, stop_mult)
    return out


def generate_signals(df, m, vol_window, vol_ratio, vol_median_window, stop_mult):
    out, extra = _compute(df, m, vol_window, vol_ratio, vol_median_window, stop_mult)
    idx = df.index

    settlement_mask = extra["settlement_mask"]
    level_before = extra["level_before"]
    close = extra["close"]

    r_set = out["r_set"]
    v = out["v"]
    settlement_vol = out["settlement_vol"]
    vol_med = out["vol_med"]

    signal_settle = (
        settlement_mask
        & r_set.notna()
        & v.notna()
        & vol_med.notna()
        & (r_set < -m * v)
        & (settlement_vol >= vol_ratio * vol_med)
    )

    # La entrada se ejecuta en la barra posterior a la de settlement.
    entries_candidate = signal_settle.shift(1).fillna(False).astype(bool)
    level_before_at_entry = level_before.where(settlement_mask).shift(1)
    v_at_entry = v.where(settlement_mask).shift(1)

    # Ultima barra de cada sesion (corte diario) para forzar el cierre.
    dates_arr = np.array(idx.date)
    n = len(idx)
    last_bar_of_day = np.zeros(n, dtype=bool)
    if n > 0:
        last_bar_of_day[:-1] = dates_arr[:-1] != dates_arr[1:]
        last_bar_of_day[-1] = True

    close_arr = close.values
    entries_cand_arr = entries_candidate.values
    level_arr = level_before_at_entry.values
    v_entry_arr = v_at_entry.values

    entries_final = np.zeros(n, dtype=bool)
    exits_final = np.zeros(n, dtype=bool)

    in_pos = False
    entry_date = None
    stop_price = np.nan
    target_price = np.nan

    for i in range(n):
        if in_pos:
            do_exit = False
            if dates_arr[i] != entry_date:
                do_exit = True
            elif close_arr[i] >= target_price:
                do_exit = True
            elif close_arr[i] <= stop_price:
                do_exit = True
            elif last_bar_of_day[i]:
                do_exit = True
            elif i == n - 1:
                do_exit = True

            if do_exit:
                exits_final[i] = True
                in_pos = False
                entry_date = None
                stop_price = np.nan
                target_price = np.nan
        else:
            if entries_cand_arr[i]:
                lvl = level_arr[i]
                ve = v_entry_arr[i]
                if not np.isnan(lvl) and not np.isnan(ve) and ve > 0:
                    entries_final[i] = True
                    in_pos = True
                    entry_date = dates_arr[i]
                    entry_price = close_arr[i]
                    target_price = lvl
                    stop_price = entry_price * np.exp(-stop_mult * ve)

    entries = pd.Series(entries_final, index=idx)
    exits = pd.Series(exits_final, index=idx)
    return entries, exits