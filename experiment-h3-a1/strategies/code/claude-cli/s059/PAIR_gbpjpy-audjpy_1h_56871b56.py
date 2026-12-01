import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "norm_n": (10, 80, "int"),
    "umbral_k": (0.8, 3.0, "float"),
    "hold_bars": (4, 16, "int"),
    "rev_frac": (0.3, 1.2, "float"),
    "vol_max": (1.5, 5.0, "float"),
}


def _session_windows(index):
    """
    Devuelve para cada barra: la ventana activa ('A' asiatica, 'B' europea,
    None fuera de ventana) y una bandera de fin-de-ventana (ultima barra
    de esa ventana).
    Ventana A: 00:00-07:00 UTC (inclusive), cierra a las 07:00.
    Ventana B: 07:00-12:00 UTC (inclusive), cierra a las 12:00.
    """
    hours = index.hour
    window = pd.Series(index=index, dtype=object)
    window[:] = None
    is_a = (hours >= 0) & (hours <= 7)
    is_b = (hours > 7) & (hours <= 12)
    window[is_a] = "A"
    window[is_b] = "B"

    end_a = hours == 7
    end_b = hours == 12
    is_window_end = pd.Series(end_a | end_b, index=index)
    return window, is_window_end


def _compute_window_stats(df_a, df_b):
    """
    Calcula, en cada barra de cierre de ventana, el retorno relativo
    acumulado d dentro de esa ventana (gbpjpy = df_a, audjpy = df_b).
    Usa solo informacion hasta la barra actual (cierre de la ventana).
    """
    idx = df_a.index
    window, is_end = _session_windows(idx)

    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    d = pd.Series(np.nan, index=idx)
    win_label = pd.Series(index=idx, dtype=object)
    win_label[:] = None

    win_vals = window.values
    n = len(idx)
    start_pos = None
    current_win = None

    for i in range(n):
        w = win_vals[i]
        if w is None:
            start_pos = None
            current_win = None
            continue
        if w != current_win:
            # inicio de una nueva ventana (cambio de etiqueta o primera barra tras None)
            start_pos = i
            current_win = w
        if is_end.iloc[i] and start_pos is not None:
            ret_a = log_a.iloc[i] - log_a.iloc[start_pos]
            ret_b = log_b.iloc[i] - log_b.iloc[start_pos]
            d.iloc[i] = ret_a - ret_b
            win_label.iloc[i] = w
            # tras cerrar, la siguiente barra (si pertenece a la misma
            # etiqueta por algun solape de datos) reiniciara start_pos
            start_pos = None
            current_win = None

    return d, win_label, is_end


def indicators(df_a, df_b, norm_n, umbral_k, hold_bars, rev_frac, vol_max):
    idx = df_a.index

    d, win_label, is_end = _compute_window_stats(df_a, df_b)

    # normalizacion separada por tipo de ventana (A vs B), usando solo
    # ocurrencias pasadas de esa misma ventana (sin lookahead)
    d_norm = pd.Series(np.nan, index=idx)

    for w in ("A", "B"):
        mask_w = (win_label == w)
        d_w = d.where(mask_w)
        # desviacion tipica de las ultimas norm_n ocurrencias de esa ventana,
        # calculada solo sobre las posiciones donde d_w no es NaN, de forma causal
        d_w_valid = d_w.dropna()
        std_w_valid = d_w_valid.rolling(window=norm_n, min_periods=max(5, norm_n // 3)).std()
        # reindexar de vuelta alineado por posicion temporal (causal: el valor en
        # la posicion t usa solo datos <= t)
        std_full = pd.Series(np.nan, index=idx)
        std_full.loc[std_w_valid.index] = std_w_valid.values
        std_full = std_full.reindex(idx)

        d_norm_w = d_w / std_full.replace(0, np.nan)
        d_norm = d_norm.where(~mask_w, d_norm_w)

    # spread de referencia continuo para el filtro de volatilidad de regimen
    spread = np.log(df_a["close"]) - np.log(df_b["close"])
    spread_ret = spread.diff()
    vol_n = norm_n
    vol_realized = spread_ret.rolling(window=vol_n, min_periods=max(5, vol_n // 3)).std()
    vol_median_250 = vol_realized.rolling(window=250, min_periods=30).median()
    vol_ratio = vol_realized / vol_median_250.replace(0, np.nan)

    out = pd.DataFrame(index=idx)
    out["d"] = d
    out["d_norm"] = d_norm
    out["window_label"] = win_label
    out["is_window_end"] = is_end
    out["spread"] = spread
    out["vol_realized"] = vol_realized
    out["vol_median_250"] = vol_median_250
    out["vol_ratio"] = vol_ratio
    out["regime_ok"] = vol_ratio <= vol_max

    return out


def generate_signals(df_a, df_b, norm_n, umbral_k, hold_bars, rev_frac, vol_max):
    ind = indicators(df_a, df_b, norm_n, umbral_k, hold_bars, rev_frac, vol_max)
    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    d_norm = ind["d_norm"].values
    d_vals = ind["d"].values
    regime_ok = ind["regime_ok"].values
    hours = idx.hour

    d_norm_valid = ~np.isnan(d_norm)
    trigger_long = d_norm_valid & (d_norm < -umbral_k) & regime_ok  # spread barato -> largo
    trigger_short = d_norm_valid & (d_norm > umbral_k) & regime_ok  # spread caro -> corto

    # estado de posicion: 0 = plano, 1 = largo, -1 = corto
    pos_state = 0
    entry_pos = None
    entry_d_mag = 0.0
    entry_spread = None

    spread_vals = ind["spread"].values

    for i in range(n):
        # gestion de salida si hay posicion abierta
        if pos_state != 0 and entry_pos is not None:
            bars_held = i - entry_pos
            forced_close_hour = hours[i] >= 21
            time_exit = bars_held >= hold_bars
            reverted = False
            if not np.isnan(spread_vals[i]) and entry_spread is not None and entry_d_mag > 0:
                move_since_entry = spread_vals[i] - entry_spread
                if pos_state == 1:
                    # entramos largo del spread esperando que suba; "revertido"
                    # significa que se movio rev_frac veces |d| en la direccion
                    # de la correccion esperada (al alza)
                    reverted = move_since_entry >= rev_frac * entry_d_mag
                else:
                    reverted = -move_since_entry >= rev_frac * entry_d_mag

            if time_exit or reverted or forced_close_hour:
                if pos_state == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                pos_state = 0
                entry_pos = None
                entry_spread = None
                entry_d_mag = 0.0
                continue

        # solo evaluar nuevas entradas si estamos planos
        if pos_state == 0:
            if trigger_long[i]:
                entradas_largo.iloc[i] = True
                pos_state = 1
                entry_pos = i
                entry_d_mag = abs(d_vals[i])
                entry_spread = spread_vals[i]
            elif trigger_short[i]:
                entradas_corto.iloc[i] = True
                pos_state = -1
                entry_pos = i
                entry_d_mag = abs(d_vals[i])
                entry_spread = spread_vals[i]

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto