import pandas as pd
import numpy as np

PARAM_SPACE = {
    "barra_entrada": (2, 6, "int"),
    "max_hold": (1, 5, "int"),
}


def _session_id(df):
    # Identificador de sesión (día) basado solo en la fecha del índice.
    return pd.Series(df.index.date, index=df.index)


def _bar_pos_from_open(df):
    # Posición de la barra dentro de la sesión, contada SOLO con barras ya
    # cerradas hasta el momento (cumcount expansivo, nunca mira adelante).
    sess = _session_id(df)
    pos = sess.groupby(sess).cumcount() + 1
    return pos


def indicators(df, barra_entrada, max_hold):
    sess = _session_id(df)
    bar_pos = _bar_pos_from_open(df)

    # Apertura de la primera barra de cada sesión, conocida desde esa barra
    # en adelante (no usa información futura: en cada fila solo se referencia
    # la apertura de una barra anterior o igual a la actual dentro del mismo día).
    open_primera_barra = df.groupby(sess)["open"].transform("first")

    # Retorno acumulado de la sesión hasta la barra actual inclusive.
    retorno_acumulado = (df["close"] / open_primera_barra) - 1.0

    out = pd.DataFrame(index=df.index)
    out["bar_pos"] = bar_pos
    out["open_primera_barra"] = open_primera_barra
    out["retorno_acumulado"] = retorno_acumulado
    return out


def generate_signals(df, barra_entrada, max_hold):
    ind = indicators(df, barra_entrada, max_hold)
    sess = _session_id(df)

    bar_pos = ind["bar_pos"]
    retorno_acumulado = ind["retorno_acumulado"]

    # --- ENTRADA ---
    # Entra en la barra que ocupa exactamente la posición barra_entrada
    # dentro de la sesión, si el retorno acumulado hasta esa barra es negativo.
    entries = (bar_pos == barra_entrada) & (retorno_acumulado < 0)
    entries = entries.fillna(False)

    # --- SALIDA ---
    # Última barra de cada sesión (conocida porque es simplemente la barra
    # cuyo día cambia en la siguiente fila, o la última fila del DataFrame;
    # esto no usa información futura de PRECIOS, solo la estructura temporal
    # del índice, que ya está disponible como metadata, no como dato de mercado).
    sess_next = sess.shift(-1)
    es_ultima_barra_sesion = (sess_next != sess) | sess_next.isna()

    n = len(df)
    exits = pd.Series(False, index=df.index)

    # Para cada entrada, marcar salida por max_hold barras después o en el
    # cierre de la sesión, lo que ocurra primero. Se recorre hacia adelante
    # desde cada entrada usando solo información ya conocida en ese momento
    # (no se usa el resultado de barras futuras para decidir la entrada).
    entry_positions = np.flatnonzero(entries.to_numpy())
    sess_arr = sess.to_numpy()
    last_bar_arr = es_ultima_barra_sesion.to_numpy()

    for ep in entry_positions:
        dia = sess_arr[ep]
        limite_hold = min(ep + max_hold, n - 1)
        salida_idx = None
        for j in range(ep, n):
            if sess_arr[j] != dia:
                # ya salimos de la sesión sin marcar explícitamente el cierre;
                # la barra anterior fue la última de la sesión
                salida_idx = j - 1
                break
            if last_bar_arr[j] or j >= limite_hold:
                salida_idx = j
                break
        if salida_idx is None:
            salida_idx = n - 1
        exits.iloc[salida_idx] = True

    return entries, exits