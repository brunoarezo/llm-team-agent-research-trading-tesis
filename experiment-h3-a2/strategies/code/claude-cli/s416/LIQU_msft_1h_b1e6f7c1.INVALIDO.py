import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_entrada": (9, 16, "int"),
    "caida_sesion": (0.1, 3.0, "float"),
    "vent_vol": (10, 80, "int"),
    "hold_max": (1, 5, "int"),
}


def _session_dates(df):
    # Fecha de sesión (sin hora) para cada barra, usada solo para agrupar.
    return pd.Series(df.index.date, index=df.index)


def _session_feats(df):
    dates = _session_dates(df)
    grp = df.groupby(dates)

    first_open = grp["open"].transform("first")
    high_so_far = grp["high"].cummax()
    low_so_far = grp["low"].cummin()

    ret_from_open = df["close"] / first_open - 1.0

    range_so_far = (high_so_far - low_so_far).replace(0.0, np.nan)
    pos_in_range = (df["close"] - low_so_far) / range_so_far

    # Retorno de la sesión completa (close de la última barra de cada día),
    # usado únicamente para medir la volatilidad de sesiones PASADAS.
    daily_close = grp["close"].last()
    daily_ret = daily_close.pct_change()

    return dates, ret_from_open, pos_in_range, daily_ret


def indicators(df, hora_entrada, caida_sesion, vent_vol, hold_max):
    dates, ret_from_open, pos_in_range, daily_ret = _session_feats(df)

    vol_diaria = daily_ret.rolling(vent_vol).std()
    # Volatilidad conocida al INICIO de cada sesión: la de sesiones ya cerradas
    # (se excluye la sesión en curso desplazando un día en el índice diario).
    vol_prev_days = vol_diaria.shift(1)
    vol_prev = dates.map(vol_prev_days)

    # Valores de la barra anterior ya cerrada dentro de la misma sesión
    # (nunca se usa la barra actual ni barras futuras).
    ret_from_open_prev = ret_from_open.groupby(dates).shift(1)
    pos_in_range_prev = pos_in_range.groupby(dates).shift(1)

    umbral_caida = -float(caida_sesion) * vol_prev

    out = pd.DataFrame(index=df.index)
    out["ret_from_open"] = ret_from_open
    out["pos_in_range"] = pos_in_range
    out["ret_from_open_prev"] = ret_from_open_prev
    out["pos_in_range_prev"] = pos_in_range_prev
    out["vol_prev_sesiones"] = vol_prev
    out["umbral_caida"] = umbral_caida
    return out


def generate_signals(df, hora_entrada, caida_sesion, vent_vol, hold_max):
    dates = _session_dates(df)
    ind = indicators(df, hora_entrada, caida_sesion, vent_vol, hold_max)

    hora_actual = pd.Series(df.index.hour, index=df.index)
    es_barra_entrada = hora_actual == int(hora_entrada)

    cond_caida = ind["ret_from_open_prev"] < ind["umbral_caida"]
    cond_tercio_inferior = ind["pos_in_range_prev"] < (1.0 / 3.0)

    entries = (es_barra_entrada & cond_caida & cond_tercio_inferior).fillna(False)

    # Primera barra de cada sesión (frontera de día), de forma puramente
    # causal: se detecta comparando la fecha de la barra con la de la barra
    # anterior, sin mirar hacia adelante.
    es_primera_barra = dates.ne(dates.shift(1))
    if len(es_primera_barra) > 0:
        es_primera_barra.iloc[0] = True
    es_primera_barra_arr = es_primera_barra.to_numpy()

    n = len(df)
    exits_arr = np.zeros(n, dtype=bool)
    entries_arr = entries.to_numpy()
    hold_max_i = int(hold_max)

    entry_positions = np.flatnonzero(entries_arr)
    for i in entry_positions:
        limite = min(i + hold_max_i, n - 1)
        salida = limite
        for j in range(i + 1, limite + 1):
            if es_primera_barra_arr[j]:
                salida = j
                break
        exits_arr[salida] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits