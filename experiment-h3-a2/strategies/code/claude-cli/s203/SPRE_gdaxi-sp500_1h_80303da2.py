import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hist_d": (10, 60, "int"),      # dias de histori usados para sigma y filtro de volumen
    "h_ini": (12, 17, "int"),       # hora (0-23) de inicio de la ventana de tarde europea
    "ancho_h": (2, 6, "int"),       # ancho en horas de la ventana operativa (tambien = hold_max en barras)
    "z_in": (1.0, 3.0, "float"),    # umbral de entrada del z-score
    "z_out": (0.1, 1.2, "float"),   # umbral de reancla para salida
}


def _day_cum_logret(df):
    """Retorno log acumulado desde la primera barra de cada dia (causal: solo usa
    el precio de apertura del propio dia, que siempre es anterior o igual a la barra actual)."""
    log_close = np.log(df["close"].astype(float))
    day = df.index.normalize()
    day_open = log_close.groupby(day).transform("first")
    return log_close - day_open


def _build_base(df_a, df_b, hist_d, h_ini, ancho_h):
    df_a = df_a.sort_index()
    df_b = df_b.sort_index()

    common_idx = df_a.index.intersection(df_b.index).sort_values()

    r_dax_full = _day_cum_logret(df_a)
    r_spx_full = _day_cum_logret(df_b)

    r_dax = r_dax_full.reindex(common_idx)
    r_spx = r_spx_full.reindex(common_idx)
    d = r_dax - r_spx

    day = pd.Series(common_idx.normalize(), index=common_idx)
    pos_in_day = d.groupby(day).cumcount()

    min_p = max(5, hist_d // 3)

    # sigma: desviacion de d en la MISMA posicion-de-barra-del-dia, usando solo
    # los `hist_d` dias PREVIOS (shift(1) excluye el propio dia -> causal)
    sigma = d.groupby(pos_in_day).transform(
        lambda s: s.shift(1).rolling(hist_d, min_periods=min_p).std()
    )
    sigma_safe = sigma.where(sigma > 1e-12)
    z = d / sigma_safe

    vol_a = df_a["volume"].reindex(common_idx)
    vol_b = df_b["volume"].reindex(common_idx)

    vol_a_med = vol_a.groupby(pos_in_day).transform(
        lambda s: s.shift(1).rolling(hist_d, min_periods=min_p).median()
    )
    vol_b_med = vol_b.groupby(pos_in_day).transform(
        lambda s: s.shift(1).rolling(hist_d, min_periods=min_p).median()
    )

    hour = pd.Series(common_idx.hour, index=common_idx)
    in_window = (hour >= h_ini) & (hour < (h_ini + ancho_h))

    volume_ok = (vol_a > vol_a_med) & (vol_b > vol_b_med)

    valid = in_window & volume_ok & z.notna()

    out = pd.DataFrame(
        {
            "r_dax": r_dax,
            "r_spx": r_spx,
            "d": d,
            "sigma": sigma,
            "z": z,
            "vol_a": vol_a,
            "vol_b": vol_b,
            "vol_a_med": vol_a_med,
            "vol_b_med": vol_b_med,
            "pos_in_day": pos_in_day,
            "day": day,
            "in_window": in_window,
            "volume_ok": volume_ok,
            "valid": valid,
        },
        index=common_idx,
    )
    return out


def indicators(df_a, df_b, hist_d, h_ini, ancho_h, z_in, z_out):
    base = _build_base(df_a, df_b, hist_d, h_ini, ancho_h)
    cols = ["r_dax", "r_spx", "d", "sigma", "z", "vol_a", "vol_b",
            "vol_a_med", "vol_b_med", "pos_in_day", "in_window", "volume_ok", "valid"]
    return base[cols]


def generate_signals(df_a, df_b, hist_d, h_ini, ancho_h, z_in, z_out):
    base = _build_base(df_a, df_b, hist_d, h_ini, ancho_h)
    idx = base.index
    n = len(idx)

    z_arr = base["z"].to_numpy()
    valid_arr = base["valid"].to_numpy()
    inwin_arr = base["in_window"].to_numpy()
    day_arr = base["day"].to_numpy()

    # ultima posicion (indice entero) dentro de la ventana, por dia
    positions = np.arange(n)
    mask_win = inwin_arr
    if mask_win.any():
        tmp = pd.DataFrame({"day": day_arr[mask_win], "pos": positions[mask_win]})
        last_win_per_day = tmp.groupby("day")["pos"].max().to_dict()
    else:
        last_win_per_day = {}

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0          # 0 flat, 1 largo spread, -1 corto spread
    entry_i = -1
    entry_day = None
    last_entry_day = None
    hold_max = ancho_h     # reutiliza ancho_h como maximo de barras en posicion

    for i in range(n):
        day = day_arr[i]

        if position != 0:
            hold_bars = i - entry_i
            zi = z_arr[i]
            reanchor = (not np.isnan(zi)) and (abs(zi) < z_out)
            last_idx_today = last_win_per_day.get(entry_day)
            is_hard_close = (day != entry_day) or (last_idx_today is not None and i >= last_idx_today)

            if is_hard_close or reanchor or hold_bars >= hold_max:
                if position == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                position = 0
                entry_i = -1
                entry_day = None
                continue

        if position == 0 and valid_arr[i] and day != last_entry_day:
            last_idx_today = last_win_per_day.get(day)
            if last_idx_today is not None and i < last_idx_today:
                zi = z_arr[i]
                if not np.isnan(zi):
                    if zi < -z_in:
                        entries_long[i] = True
                        position = 1
                        entry_i = i
                        entry_day = day
                        last_entry_day = day
                    elif zi > z_in:
                        entries_short[i] = True
                        position = -1
                        entry_i = i
                        entry_day = day
                        last_entry_day = day

    entradas_largo = pd.Series(entries_long, index=idx).reindex(df_a.index, fill_value=False)
    salidas_largo = pd.Series(exits_long, index=idx).reindex(df_a.index, fill_value=False)
    entradas_corto = pd.Series(entries_short, index=idx).reindex(df_a.index, fill_value=False)
    salidas_corto = pd.Series(exits_short, index=idx).reindex(df_a.index, fill_value=False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto