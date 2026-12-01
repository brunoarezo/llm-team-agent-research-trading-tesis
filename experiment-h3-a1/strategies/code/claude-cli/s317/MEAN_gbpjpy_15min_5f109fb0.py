import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini": (18, 23, "int"),
    "hora_fin": (0, 5, "int"),
    "n_ret": (4, 16, "int"),
    "k_sigma": (1.0, 3.5, "float"),
    "hold_max": (4, 40, "int"),
}


def _session_window_mask(index, hora_ini, hora_fin):
    hours = index.hour
    hora_ini = int(round(hora_ini))
    hora_fin = int(round(hora_fin))
    if hora_ini == hora_fin:
        return pd.Series(False, index=index)
    if hora_ini < hora_fin:
        mask = (hours >= hora_ini) & (hours < hora_fin)
    else:
        mask = (hours >= hora_ini) | (hours < hora_fin)
    return pd.Series(mask, index=index)


def indicators(df, hora_ini, hora_fin, n_ret, k_sigma, hold_max):
    n_ret = int(round(n_ret))
    n_vol = max(n_ret * 4, n_ret + 4)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret_1 = close.pct_change()
    ret_n = close.pct_change(n_ret)
    vol_n = ret_1.rolling(n_vol, min_periods=n_vol).std()

    rng = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / rng

    sma_recover = close.rolling(n_ret * 2, min_periods=n_ret * 2).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    in_window = _session_window_mask(df.index, hora_ini, hora_fin)

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["vol_n"] = vol_n
    out["close_pos"] = close_pos
    out["sma_recover"] = sma_recover
    out["atr14"] = atr14
    out["in_window"] = in_window.astype(float)
    out["threshold"] = -k_sigma * vol_n
    return out


def generate_signals(df, hora_ini, hora_fin, n_ret, k_sigma, hold_max):
    ind = indicators(df, hora_ini, hora_fin, n_ret, k_sigma, hold_max)
    close = df["close"]

    in_window = ind["in_window"] > 0.5
    extension_baja = ind["ret_n"] < ind["threshold"]
    cierre_bajo_rango = ind["close_pos"] < 0.34

    valid = ind["ret_n"].notna() & ind["vol_n"].notna() & ind["close_pos"].notna()

    entries_raw = in_window & extension_baja & cierre_bajo_rango & valid

    # último cierre dentro de la ventana horaria (siguiente barra ya no está en ventana)
    window_end = in_window & (~in_window.shift(-1, fill_value=False))
    # window_end usa shift(-1) sobre la máscara horaria (conocida de antemano, no del precio),
    # por lo que no introduce información futura del mercado; se recalcula sin mirar precio futuro.
    # Para evitar cualquier uso de información futura, se reconstruye sin shift negativo:
    hours = df.index.hour
    hora_ini_i = int(round(hora_ini))
    hora_fin_i = int(round(hora_fin))

    entries = entries_raw.copy()
    entries.iloc[:] = False
    exits = pd.Series(False, index=df.index)

    n = len(df)
    position_open = False
    entry_price = 0.0
    bars_in_pos = 0

    entries_raw_vals = entries_raw.values
    close_vals = close.values
    sma_vals = ind["sma_recover"].values
    atr_vals = ind["atr14"].values
    in_window_vals = in_window.values

    for i in range(n):
        if position_open:
            bars_in_pos += 1
            exit_now = False
            if not np.isnan(sma_vals[i]) and close_vals[i] >= sma_vals[i]:
                exit_now = True
            if bars_in_pos >= hold_max:
                exit_now = True
            if i == n - 1 or not in_window_vals[i + 1] if i + 1 < n else True:
                pass
            # condición (3): fin de la ventana horaria en la barra actual
            leaves_window = in_window_vals[i] and (i == n - 1 or not in_window_vals[i + 1])
            if leaves_window:
                exit_now = True
            if not np.isnan(atr_vals[i]) and close_vals[i] < entry_price - 1.5 * atr_vals[i]:
                exit_now = True
            if exit_now:
                exits.iloc[i] = True
                position_open = False
                bars_in_pos = 0
        else:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                position_open = True
                entry_price = close_vals[i]
                bars_in_pos = 0

    return entries, exits