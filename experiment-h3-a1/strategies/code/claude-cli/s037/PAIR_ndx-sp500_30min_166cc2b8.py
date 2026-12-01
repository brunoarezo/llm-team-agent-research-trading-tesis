import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "n_std": (10, 90, "int"),          # nº de aperturas pasadas usadas para la sigma del spread de apertura
    "umbral_k": (0.5, 3.5, "float"),   # múltiplos de sigma para disparar la entrada
    "hold_bars": (2, 16, "int"),       # barras de 30min máximas que se mantiene la posición
    "umbral_salida_k": (0.0, 1.5, "float"),  # múltiplos de la sigma de entrada exigidos para la salida anticipada por reversión
}


def _base_calc(df_a, df_b, n_std, umbral_k):
    """Cálculos comunes: retorno de la barra de apertura de cada índice,
    diferencia entre ambos, sigma causal de esa diferencia y las
    condiciones brutas de entrada. Todo usando solo información
    disponible hasta la barra actual."""
    idx = df_a.index
    n = len(idx)

    dates = np.array([d.date() if hasattr(d, "date") else d for d in idx])
    is_open_bar = np.empty(n, dtype=bool)
    is_open_bar[0] = True
    if n > 1:
        is_open_bar[1:] = dates[1:] != dates[:-1]

    open_a = df_a["open"].to_numpy(dtype=float)
    close_a = df_a["close"].to_numpy(dtype=float)
    open_b = df_b["open"].to_numpy(dtype=float)
    close_b = df_b["close"].to_numpy(dtype=float)

    open_ret_a = (close_a - open_a) / open_a
    open_ret_b = (close_b - open_b) / open_b

    diff_open_full = np.full(n, np.nan)
    diff_open_full[is_open_bar] = open_ret_a[is_open_bar] - open_ret_b[is_open_bar]
    diff_open_series = pd.Series(diff_open_full, index=idx)

    # Serie compacta solo con observaciones de apertura, para calcular
    # la sigma sobre "n_std" días pasados (no barras) de forma causal.
    open_only = diff_open_series[is_open_bar]
    min_periods = max(5, n_std // 2)
    sigma_open_only = open_only.rolling(window=n_std, min_periods=min_periods).std()
    # shift(1): la sigma usada en un día NO incluye la propia dislocación de ese día
    sigma_open_only = sigma_open_only.shift(1)

    sigma_full = sigma_open_only.reindex(idx)

    ret_bar_a = df_a["close"].pct_change()
    ret_bar_b = df_b["close"].pct_change()

    z_open = diff_open_series / sigma_full

    entry_long_raw = (
        pd.Series(is_open_bar, index=idx)
        & sigma_full.notna()
        & (sigma_full > 0)
        & (diff_open_series < -umbral_k * sigma_full)
    )
    entry_short_raw = (
        pd.Series(is_open_bar, index=idx)
        & sigma_full.notna()
        & (sigma_full > 0)
        & (diff_open_series > umbral_k * sigma_full)
    )

    return {
        "idx": idx,
        "dates": dates,
        "is_open_bar": is_open_bar,
        "diff_open": diff_open_series,
        "sigma_full": sigma_full,
        "z_open": z_open,
        "ret_bar_a": ret_bar_a,
        "ret_bar_b": ret_bar_b,
        "entry_long_raw": entry_long_raw,
        "entry_short_raw": entry_short_raw,
    }


def indicators(df_a, df_b, n_std, umbral_k, hold_bars, umbral_salida_k):
    base = _base_calc(df_a, df_b, n_std, umbral_k)

    out = pd.DataFrame(index=base["idx"])
    out["is_open_bar"] = base["is_open_bar"].astype(int)
    out["diff_open"] = base["diff_open"]
    out["sigma_diff_open"] = base["sigma_full"]
    out["z_open"] = base["z_open"]
    out["ret_bar_a"] = base["ret_bar_a"]
    out["ret_bar_b"] = base["ret_bar_b"]
    out["umbral_entrada"] = umbral_k * base["sigma_full"]
    out["umbral_salida_reversión"] = umbral_salida_k * base["sigma_full"]
    out["entry_long_raw"] = base["entry_long_raw"].astype(int)
    out["entry_short_raw"] = base["entry_short_raw"].astype(int)
    return out


def generate_signals(df_a, df_b, n_std, umbral_k, hold_bars, umbral_salida_k):
    base = _base_calc(df_a, df_b, n_std, umbral_k)

    idx = base["idx"]
    n = len(idx)
    dates = base["dates"]
    is_open_bar = base["is_open_bar"]

    diff_open = base["diff_open"].to_numpy()
    sigma_full = base["sigma_full"].to_numpy()
    ret_bar_a = base["ret_bar_a"].to_numpy()
    ret_bar_b = base["ret_bar_b"].to_numpy()
    entry_long_raw = base["entry_long_raw"].to_numpy()
    entry_short_raw = base["entry_short_raw"].to_numpy()

    is_last_bar_of_session = np.empty(n, dtype=bool)
    if n > 0:
        is_last_bar_of_session[:-1] = dates[1:] != dates[:-1]
        is_last_bar_of_session[-1] = True

    long_entries = np.zeros(n, dtype=bool)
    long_exits = np.zeros(n, dtype=bool)
    short_entries = np.zeros(n, dtype=bool)
    short_exits = np.zeros(n, dtype=bool)

    state = 0          # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_idx = -1
    entry_sign = 0
    cum_diff = 0.0
    sigma_entry = np.nan

    for i in range(n):
        if state != 0 and i > entry_idx:
            bar_diff = ret_bar_a[i] - ret_bar_b[i]
            if not math.isnan(bar_diff):
                cum_diff += bar_diff

            bars_held = i - entry_idx
            reverted_enough = (
                not math.isnan(sigma_entry)
                and entry_sign * cum_diff <= -umbral_salida_k * sigma_entry
            )
            time_up = bars_held >= hold_bars
            session_ends = is_last_bar_of_session[i]

            if reverted_enough or time_up or session_ends:
                if state == 1:
                    long_exits[i] = True
                else:
                    short_exits[i] = True
                state = 0
                entry_idx = -1
                entry_sign = 0
                cum_diff = 0.0
                sigma_entry = np.nan

        if state == 0 and is_open_bar[i]:
            if entry_long_raw[i]:
                long_entries[i] = True
                state = 1
                entry_idx = i
                entry_sign = -1  # diff_open era negativo al entrar
                cum_diff = diff_open[i]
                sigma_entry = sigma_full[i]
            elif entry_short_raw[i]:
                short_entries[i] = True
                state = -1
                entry_idx = i
                entry_sign = 1  # diff_open era positivo al entrar
                cum_diff = diff_open[i]
                sigma_entry = sigma_full[i]

    entradas_largo = pd.Series(long_entries, index=idx)
    salidas_largo = pd.Series(long_exits, index=idx)
    entradas_corto = pd.Series(short_entries, index=idx)
    salidas_corto = pd.Series(short_exits, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto