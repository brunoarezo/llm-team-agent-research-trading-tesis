import pandas as pd
import numpy as np

PARAM_SPACE = {
    "q_rango": (0.3, 1.5, "float"),      # sesion tranquila: TR medio de sesion < q_rango * ATR
    "atr_n": (5, 30, "int"),             # ventana del ATR (en barras de 2h)
    "vol_n": (5, 40, "int"),             # nro de sesiones previas para la media de volumen
    "stop_atr": (0.5, 4.0, "float"),     # distancia del stop y filtro anti-capitulacion, en ATR
    "bars_per_session": (2, 8, "int"),   # nro de barras de 2h que se asume dura la sesion de Tokio
}


def _session_causal_frame(df, atr_n, vol_n, bars_per_session, q_rango, stop_atr):
    """Construye, de forma estrictamente causal, todas las series intermedias.

    'Sesion' se define por la fecha del propio timestamp de cada barra (dato
    intrinseco de la barra, no depende de barras vecinas). La posicion dentro
    de la sesion se cuenta con cumcount (solo mira hacia atras). El cierre de
    sesion se aproxima como la barra en la que esa cuenta alcanza
    bars_per_session-1: es una regla de calendario fija, no una comparacion
    con la barra siguiente, por lo que nunca usa informacion futura.
    """
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    sess_key = df.index.normalize()

    bar_in_session = df.groupby(sess_key).cumcount()
    bar_in_session = pd.Series(bar_in_session.values, index=df.index)

    tr_by_key = pd.Series(tr.values, index=df.index)
    sess_range_avg = (
        tr_by_key.groupby(sess_key).expanding().mean().reset_index(level=0, drop=True)
    )
    sess_range_avg = sess_range_avg.reindex(df.index)

    vol_by_key = pd.Series(volume.values, index=df.index)
    sess_vol = (
        vol_by_key.groupby(sess_key).expanding().sum().reset_index(level=0, drop=True)
    )
    sess_vol = sess_vol.reindex(df.index)

    is_first_of_session = bar_in_session == 0
    is_last_of_session = bar_in_session == (bars_per_session - 1)

    # Media de volumen de las vol_n sesiones ANTERIORES a la que acaba de
    # cerrar, calculada solo sobre los puntos de cierre de sesion pasados
    # (shift(1) excluye la sesion actual, rolling mira solo hacia atras).
    marker_vol = sess_vol.where(is_last_of_session).dropna()
    vol_avg_ref_marker = marker_vol.shift(1).rolling(vol_n, min_periods=vol_n).mean()
    sess_vol_ref = pd.Series(np.nan, index=df.index)
    sess_vol_ref.loc[vol_avg_ref_marker.index] = vol_avg_ref_marker.values

    threshold = q_rango * atr

    # Filtro anti-capitulacion: el precio no debe estar ya stop_atr*ATR por
    # debajo del maximo reciente (excluye la barra actual con shift(1)).
    recent_high = close.rolling(atr_n, min_periods=atr_n).max().shift(1)
    capitulation_margin = close - (recent_high - stop_atr * atr)

    hypo_stop_level = close - stop_atr * atr

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr": atr,
            "bar_in_session": bar_in_session,
            "sess_range_avg": sess_range_avg,
            "threshold": threshold,
            "sess_vol": sess_vol,
            "sess_vol_ref": sess_vol_ref,
            "recent_high": recent_high,
            "capitulation_margin": capitulation_margin,
            "hypo_stop_level": hypo_stop_level,
            "is_first_of_session": is_first_of_session.astype(float),
            "is_last_of_session": is_last_of_session.astype(float),
        },
        index=df.index,
    )
    return out


def indicators(df, q_rango, atr_n, vol_n, stop_atr, bars_per_session):
    return _session_causal_frame(df, atr_n, vol_n, bars_per_session, q_rango, stop_atr)


def generate_signals(df, q_rango, atr_n, vol_n, stop_atr, bars_per_session):
    ind = _session_causal_frame(df, atr_n, vol_n, bars_per_session, q_rango, stop_atr)

    is_first = ind["is_first_of_session"].fillna(0).astype(bool).values
    is_last = ind["is_last_of_session"].fillna(0).astype(bool).values

    cond_a = (ind["sess_range_avg"] < ind["threshold"]).fillna(False).values
    cond_b = (ind["sess_vol"] < ind["sess_vol_ref"]).fillna(False).values
    cond_c = (ind["capitulation_margin"] > 0).fillna(False).values
    atr_ok = ind["atr"].notna().values

    low = df["low"].values
    close = df["close"].values
    atr_vals = ind["atr"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    stop_price = -np.inf

    for i in range(n):
        if in_pos:
            if is_first[i] or (low[i] < stop_price):
                exits[i] = True
                in_pos = False
                stop_price = -np.inf
        else:
            if is_last[i] and atr_ok[i] and cond_a[i] and cond_b[i] and cond_c[i]:
                entries[i] = True
                in_pos = True
                stop_price = close[i] - stop_atr * atr_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits