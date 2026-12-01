import numpy as np
import pandas as pd

PARAM_SPACE = {
    "band_win": (60, 250, "int"),       # ventana (barras) para las bandas de percentil del spread
    "band_pct": (80.0, 97.0, "float"),  # percentil exterior: fuera de banda = dislocación física
    "band_pct_out": (50.0, 75.0, "float"),  # percentil interior: banda central de convergencia (salida)
    "band_stop": (1.5, 4.0, "float"),   # múltiplo de std para cortar si la banda se desplaza
    "hold_max": (10, 100, "int"),       # barras máximas en posición
}


def _spread_and_bands(df_a, df_b, band_win, band_pct, band_pct_out):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    s = np.log(a["close"]) - np.log(b["close"])
    s_prev = s.shift(1)

    ds = s.diff()
    vol = ds.rolling(band_win).std()
    vol_prev = vol.shift(1)
    vol_ref = vol_prev.rolling(band_win * 4).quantile(0.9)

    q_hi = band_pct / 100.0
    q_lo = 1.0 - band_pct / 100.0
    q_hi_out = band_pct_out / 100.0
    q_lo_out = 1.0 - band_pct_out / 100.0

    p_high = s_prev.rolling(band_win).quantile(q_hi)
    p_low = s_prev.rolling(band_win).quantile(q_lo)
    p_high_out = s_prev.rolling(band_win).quantile(q_hi_out)
    p_low_out = s_prev.rolling(band_win).quantile(q_lo_out)
    std_ref = s_prev.rolling(band_win).std()

    out = pd.DataFrame(
        {
            "spread": s,
            "spread_prev": s_prev,
            "p_low": p_low,
            "p_high": p_high,
            "p_low_out": p_low_out,
            "p_high_out": p_high_out,
            "vol": vol,
            "vol_ref": vol_ref,
            "std_ref": std_ref,
        },
        index=idx,
    )
    return out


def indicators(df_a, df_b, band_win, band_pct, band_pct_out, band_stop, hold_max):
    return _spread_and_bands(df_a, df_b, band_win, band_pct, band_pct_out)


def generate_signals(df_a, df_b, band_win, band_pct, band_pct_out, band_stop, hold_max):
    ind = _spread_and_bands(df_a, df_b, band_win, band_pct, band_pct_out)
    idx = ind.index
    n = len(idx)

    s = ind["spread"].to_numpy()
    s_prev = ind["spread_prev"].to_numpy()
    p_low = ind["p_low"].to_numpy()
    p_high = ind["p_high"].to_numpy()
    p_low_out = ind["p_low_out"].to_numpy()
    p_high_out = ind["p_high_out"].to_numpy()
    vol = ind["vol"].to_numpy()
    vol_ref = ind["vol_ref"].to_numpy()
    std_ref = ind["std_ref"].to_numpy()

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    state = 0  # 0 sin posición, 1 largo spread, -1 corto spread
    entry_level = np.nan
    entry_std = np.nan
    bars_in_pos = 0

    for t in range(n):
        valid_core = not (
            np.isnan(s[t]) or np.isnan(s_prev[t])
            or np.isnan(p_low[t]) or np.isnan(p_high[t])
        )
        valid_out = not (np.isnan(p_low_out[t]) or np.isnan(p_high_out[t]))
        valid_vol = not (np.isnan(vol[t]) or np.isnan(vol_ref[t]))
        valid_std = not np.isnan(std_ref[t])

        vol_ok = valid_vol and (vol[t] <= vol_ref[t])

        raw_long = valid_core and valid_vol and vol_ok and (s_prev[t] < p_low[t]) and (s[t] > s_prev[t])
        raw_short = valid_core and valid_vol and vol_ok and (s_prev[t] > p_high[t]) and (s[t] < s_prev[t])

        want_exit_long = False
        want_exit_short = False

        # --- primero evaluar salida "natural" de la posición abierta ---
        if state == 1:
            band_exit = valid_out and (s[t] >= p_low_out[t]) and (s[t] <= p_high_out[t])
            stop_exit = (not np.isnan(entry_level)) and (not np.isnan(entry_std)) and \
                        (s[t] < entry_level - band_stop * entry_std)
            time_exit = bars_in_pos >= hold_max
            if band_exit or stop_exit or time_exit:
                want_exit_long = True
        elif state == -1:
            band_exit = valid_out and (s[t] >= p_low_out[t]) and (s[t] <= p_high_out[t])
            stop_exit = (not np.isnan(entry_level)) and (not np.isnan(entry_std)) and \
                        (s[t] > entry_level + band_stop * entry_std)
            time_exit = bars_in_pos >= hold_max
            if band_exit or stop_exit or time_exit:
                want_exit_short = True

        # --- giro directo: si aparece señal contraria mientras seguimos en posición,
        #     forzamos la salida en esta misma barra (nunca dejamos un giro sin cerrar) ---
        if state == 1 and raw_short:
            want_exit_long = True
        if state == -1 and raw_long:
            want_exit_short = True

        if want_exit_long:
            exits_long[t] = True
            state = 0
            entry_level = np.nan
            entry_std = np.nan
            bars_in_pos = 0
        if want_exit_short:
            exits_short[t] = True
            state = 0
            entry_level = np.nan
            entry_std = np.nan
            bars_in_pos = 0

        # --- entradas (solo si ahora mismo estamos planos tras las salidas de arriba) ---
        if state == 0 and raw_long and not raw_short:
            entries_long[t] = True
            state = 1
            entry_level = s[t]
            entry_std = std_ref[t] if valid_std else np.nan
            bars_in_pos = 0
        elif state == 0 and raw_short and not raw_long:
            entries_short[t] = True
            state = -1
            entry_level = s[t]
            entry_std = std_ref[t] if valid_std else np.nan
            bars_in_pos = 0
        elif state != 0:
            bars_in_pos += 1

    entries_long_s = pd.Series(entries_long, index=idx)
    exits_long_s = pd.Series(exits_long, index=idx)
    entries_short_s = pd.Series(entries_short, index=idx)
    exits_short_s = pd.Series(exits_short, index=idx)

    return entries_long_s, exits_long_s, entries_short_s, exits_short_s