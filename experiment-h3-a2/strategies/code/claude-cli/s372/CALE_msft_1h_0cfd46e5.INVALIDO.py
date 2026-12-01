import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_ret": (-0.04, 0.04, "float"),
    "rango_pos_umbral": (0.15, 0.50, "float"),
    "n_barras_apertura": (1, 4, "int"),
    "hold_max": (3, 20, "int"),
}

# msft en 1h tiene 7 barras por sesión regular de EE.UU. Es un dato de
# arquitectura fijo del instrumento/timeframe, no un parámetro libre.
_BARRAS_POR_SESION = 7


def _bar_in_day(df):
    """Posición (1..N) de cada barra dentro de su sesión, usando solo
    el orden de las barras ya vistas (cumcount no mira hacia adelante)."""
    day = df.index.normalize()
    bar_in_day = df.groupby(day).cumcount() + 1
    return day, bar_in_day


def indicators(df, umbral_ret, rango_pos_umbral, n_barras_apertura, hold_max):
    day, bar_in_day = _bar_in_day(df)

    # Última barra de la sesión: se determina por el conteo de barras
    # vistas hasta el momento dentro del día, no por agregados del día
    # completo ni por mirar la barra siguiente.
    is_last_bar = (bar_in_day == _BARRAS_POR_SESION).astype(float)

    # Posición del cierre dentro del rango de la PROPIA barra (sin usar
    # nada de barras posteriores).
    rng = (df["high"] - df["low"]).replace(0.0, np.nan)
    rango_pos = (df["close"] - df["low"]) / rng
    rango_pos = rango_pos.fillna(0.5)

    # Cierre de sesión: solo se conoce en la barra que cierra esa sesión
    # (is_last_bar). En el resto de barras del día queda en NaN y se
    # propaga hacia adelante con ffill, que solo usa datos pasados.
    daily_close = df["close"].where(is_last_bar == 1.0)
    daily_close_ffill = daily_close.ffill()
    # shift(1) usa exclusivamente la fila anterior: en la barra que cierra
    # la sesión actual, el valor desplazado es el cierre de la sesión
    # previa (ya conocido), nunca el de la sesión en curso.
    prev_sess_close = daily_close_ffill.shift(1)
    sess_ret = (df["close"] - prev_sess_close) / prev_sess_close

    out = pd.DataFrame(
        {
            "bar_in_day": bar_in_day.astype(float),
            "is_last_bar": is_last_bar,
            "rango_pos": rango_pos,
            "sess_ret": sess_ret,
        },
        index=df.index,
    )
    return out


def generate_signals(df, umbral_ret, rango_pos_umbral, n_barras_apertura, hold_max):
    ind = indicators(df, umbral_ret, rango_pos_umbral, n_barras_apertura, hold_max)

    day = df.index.normalize()
    bar_in_day = ind["bar_in_day"]
    is_last_bar = ind["is_last_bar"] == 1.0
    rango_pos = ind["rango_pos"]
    sess_ret = ind["sess_ret"]

    # Entrada: barra que cierra la sesión regular, con presión vendedora
    # mecánica (cierre en el tercio inferior de su propio rango) y retorno
    # de sesión completa (ya cerrada) por debajo del umbral.
    entries_raw = (
        is_last_bar
        & (rango_pos < rango_pos_umbral)
        & sess_ret.notna()
        & (sess_ret < umbral_ret)
    )

    n = len(df)
    pos = np.arange(n)

    # Ordinal de sesión (0,1,2,...) para ubicar la sesión siguiente a una
    # entrada dada.
    day_codes, _ = pd.factorize(day, sort=True)

    # Fila donde ocurre la barra n_barras_apertura de cada sesión.
    open_bar_mask = bar_in_day.values == n_barras_apertura
    open_bar_row_by_day = {}
    for p, dcode, is_open in zip(pos, day_codes, open_bar_mask):
        if is_open and dcode not in open_bar_row_by_day:
            open_bar_row_by_day[dcode] = p

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_positions = pos[entries_raw.values]
    for i in entry_positions:
        entries[i] = True
        next_day_code = day_codes[i] + 1
        cand_next_session = open_bar_row_by_day.get(next_day_code, None)
        cand_hold = i + int(hold_max)
        candidates = [c for c in (cand_next_session, cand_hold) if c is not None]
        exit_row = min(candidates) if candidates else cand_hold
        exit_row = min(exit_row, n - 1)
        exits[exit_row] = True

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits