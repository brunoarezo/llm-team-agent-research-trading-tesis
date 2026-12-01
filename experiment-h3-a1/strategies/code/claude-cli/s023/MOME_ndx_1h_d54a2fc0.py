import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_apertura": (6, 12, "int"),
    "hora_cierre": (14, 20, "int"),
    "umbral_dia": (0.005, 0.04, "float"),
    "n_barras": (1, 5, "int"),
}


def indicators(df, hora_apertura, hora_cierre, umbral_dia, n_barras):
    idx = df.index
    hours = idx.hour
    dates = idx.normalize()

    # Precio de apertura de la sesión americana: el open de la barra cuya hora
    # coincide con hora_apertura, propagado hacia adelante SOLO dentro del
    # mismo día (forward-fill causal, nunca usa barras futuras ni de otros días).
    raw_open = pd.Series(np.where(hours == hora_apertura, df["open"].values, np.nan), index=idx)
    session_open = raw_open.groupby(dates).ffill()

    # Retorno acumulado de la sesión americana en curso, medido con el close
    # de cada barra ya cerrada frente al open de apertura de esa misma sesión.
    session_return = df["close"] / session_open - 1.0

    # Marcas de barra: cierre de sesión americana (última barra) y apertura
    # de sesión americana (primera barra), derivadas solo de la hora de la barra.
    is_close_bar = (hours == hora_cierre).astype(int)
    is_open_bar = (hours == hora_apertura).astype(int)

    out = pd.DataFrame(index=idx)
    out["session_open"] = session_open
    out["session_return"] = session_return
    out["is_close_bar"] = is_close_bar
    out["is_open_bar"] = is_open_bar
    return out


def generate_signals(df, hora_apertura, hora_cierre, umbral_dia, n_barras):
    ind = indicators(df, hora_apertura, hora_cierre, umbral_dia, n_barras)

    session_return = ind["session_return"]
    is_close_bar = ind["is_close_bar"] == 1
    is_open_bar = ind["is_open_bar"] == 1

    # Entrada: en el cierre de la última barra de la sesión americana en
    # curso, solo si el impulso acumulado de esa misma sesión (ya cerrada)
    # no ha sido excesivo -> evita comprar tras un tramo ya agotado.
    condicion_impulso_no_agotado = session_return.notna() & (session_return < umbral_dia)
    entries = (is_close_bar & condicion_impulso_no_agotado).fillna(False)

    # Salida: n_barras barras después de la barra de reapertura de la
    # sesión americana siguiente. shift(n_barras) con n_barras positivo solo
    # trae información de barras pasadas hasta la barra actual -> causal.
    exits = (ind["is_open_bar"].shift(n_barras).fillna(0) == 1)
    exits = exits.fillna(False)

    return entries, exits