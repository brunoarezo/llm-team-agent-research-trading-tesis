import pandas as pd
import numpy as np

PARAM_SPACE = {
    "barras_rango": (2, 6, "int"),
    "margen_atr": (0.05, 0.8, "float"),
    "atr_len": (15, 120, "int"),
    "hold": (2, 15, "int"),
}


def _session_id(index):
    return index.normalize()


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, barras_rango, margen_atr, atr_len, hold):
    sess = _session_id(df.index)
    bar_pos = sess.to_series(index=df.index).groupby(sess).cumcount() if False else None
    # posición de barra dentro de la sesión (0-indexada), sin usar info futura
    bar_pos = df.groupby(sess).cumcount()

    tr = _true_range(df)
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()

    # mínimo del rango de las primeras `barras_rango` barras de la sesión
    # (ya cerradas): usamos el low de esas barras, propagado hacia adelante
    # dentro de la sesión mediante un mínimo acumulado congelado tras la
    # ventana de formación.
    is_range_bar = bar_pos < barras_rango
    low_in_range = df["low"].where(is_range_bar)
    # mínimo acumulado dentro de la sesión, solo de las barras de rango
    cum_min_range = low_in_range.groupby(sess).cummin()
    # forward-fill dentro de cada sesión para que, una vez formado el rango,
    # el valor quede fijo para el resto de la sesión (sin mirar al futuro:
    # en cada barra t solo usamos lo observado hasta t)
    range_low = cum_min_range.groupby(sess).ffill()

    # el rango está "cerrado" (disponible como referencia) desde la barra
    # siguiente a la última barra de formación
    range_ready = bar_pos >= barras_rango

    perforacion = (range_low - df["low"]) / atr
    recupera = df["close"] > range_low

    out = pd.DataFrame(index=df.index)
    out["bar_pos"] = bar_pos
    out["atr"] = atr
    out["range_low"] = range_low
    out["range_ready"] = range_ready.astype(float)
    out["perforacion_atr"] = perforacion
    out["recupera"] = recupera.astype(float)
    return out


def generate_signals(df, barras_rango, margen_atr, atr_len, hold):
    sess = _session_id(df.index)
    bar_pos = df.groupby(sess).cumcount()

    tr = _true_range(df)
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()

    is_range_bar = bar_pos < barras_rango
    low_in_range = df["low"].where(is_range_bar)
    cum_min_range = low_in_range.groupby(sess).cummin()
    range_low = cum_min_range.groupby(sess).ffill()

    range_ready = bar_pos >= barras_rango

    perfora_suficiente = (range_low - df["low"]) >= (margen_atr * atr)
    recupera = df["close"] > range_low

    valido = range_ready & perfora_suficiente & recupera & atr.notna() & range_low.notna()

    # una sola entrada por sesión: la primera barra válida de cada sesión
    valido_df = pd.DataFrame({"valido": valido, "sess": sess})
    ya_entro = valido_df.groupby("sess")["valido"].cumsum()
    primera_entrada = valido & (ya_entro == 1)

    entries = primera_entrada.fillna(False)

    # salida: a los `hold` barras después de la entrada, o en la última
    # barra de la sesión europea si llega antes.
    n = len(df)
    exit_arr = np.zeros(n, dtype=bool)

    sess_vals = sess.values
    entry_idx = np.flatnonzero(entries.values)

    # última barra de cada sesión: índice donde la siguiente barra cambia
    # de sesión (o es la última barra del dataframe)
    is_last_of_session = np.zeros(n, dtype=bool)
    if n > 0:
        next_sess_diff = sess_vals[1:] != sess_vals[:-1]
        is_last_of_session[:-1] = next_sess_diff
        is_last_of_session[-1] = True

    for idx in entry_idx:
        target = idx + hold
        # límite: última barra de la misma sesión de la entrada
        j = idx
        limit_idx = idx
        for k in range(idx, n):
            limit_idx = k
            if is_last_of_session[k]:
                break
        exit_idx = min(target, limit_idx)
        if exit_idx >= n:
            exit_idx = n - 1
        exit_arr[exit_idx] = True

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits