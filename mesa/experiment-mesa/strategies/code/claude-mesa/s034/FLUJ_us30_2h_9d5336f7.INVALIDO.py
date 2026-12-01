import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_entrada": (0.50, 0.85, "float"),
    "umbral_salida": (0.25, 0.55, "float"),
    "n_ventana": (8, 16, "int"),
    "hold_max": (4, 14, "int"),
}

_SESSION_HOURS = (16, 18, 20, 22)


def _session_mask(df):
    return df.index.hour.isin(_SESSION_HOURS)


def _lower_wick_dominant(df):
    body_hi = np.maximum(df["open"].values, df["close"].values)
    body_lo = np.minimum(df["open"].values, df["close"].values)
    low_v = df["low"].values
    high_v = df["high"].values
    vol_v = df["volume"].values

    lower_wick = body_lo - low_v
    upper_wick = high_v - body_hi

    valid = (high_v != low_v) & (vol_v != 0)
    dominant = (lower_wick > upper_wick) & valid

    out = pd.Series(np.nan, index=df.index, dtype=float)
    out[valid] = dominant[valid].astype(float)
    return out, valid


def indicators(df, umbral_entrada, umbral_salida, n_ventana, hold_max):
    sess_mask = _session_mask(df)
    dominant_flag, valid_flag = _lower_wick_dominant(df)

    dominant_flag = dominant_flag.where(sess_mask)
    valid_flag_series = pd.Series(valid_flag, index=df.index).where(sess_mask)

    # Solo consideramos barras de sesión válidas para construir la cuota.
    dom_session = dominant_flag.where(sess_mask & (valid_flag_series == True))

    # Serie indexada únicamente en las posiciones de barras de sesión válidas,
    # pero mantenida en el índice completo del df (NaN fuera de sesión).
    sum_window = dom_session.rolling(window=n_ventana, min_periods=n_ventana).sum()
    cuota = sum_window / float(n_ventana)

    out = pd.DataFrame(index=df.index)
    out["cuota"] = cuota
    out["es_sesion"] = sess_mask
    out["mecha_inf_dominante"] = dominant_flag
    return out


def generate_signals(df, umbral_entrada, umbral_salida, n_ventana, hold_max):
    ind = indicators(df, umbral_entrada, umbral_salida, n_ventana, hold_max)
    cuota = ind["cuota"]
    es_sesion = ind["es_sesion"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    cuota_arr = cuota.to_numpy()

    in_position = False
    bars_since_entry = 0  # contador de barras de sesión transcurridas desde la entrada

    for i in range(n):
        if not es_sesion[i]:
            continue

        c = cuota_arr[i]

        if in_position:
            bars_since_entry += 1

            can_exit_by_quota = (bars_since_entry >= 2) and (not np.isnan(c)) and (c <= umbral_salida)
            must_exit_by_time = bars_since_entry >= hold_max

            if can_exit_by_quota or must_exit_by_time:
                exits[i] = True
                in_position = False
                bars_since_entry = 0
            continue

        if (not np.isnan(c)) and (c >= umbral_entrada):
            entries[i] = True
            in_position = True
            bars_since_entry = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s