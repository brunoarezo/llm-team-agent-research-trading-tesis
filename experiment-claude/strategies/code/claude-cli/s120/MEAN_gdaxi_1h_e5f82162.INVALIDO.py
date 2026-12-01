import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_sesiones": (5, 30, "int"),
    "k_umbral": (0.5, 3.0, "float"),
    "hold_bars": (2, 12, "int"),
}


def _session_vwap_and_close(df):
    """
    Calcula, para cada sesión (día calendario), el VWAP de esa sesión usando
    solo información disponible dentro de la propia sesión hasta cada barra
    (acumulado intradía, sin mirar al futuro), y el cierre final de la
    sesión (que solo queda "materializado" una vez la sesión ha terminado).
    """
    typical = (df["high"] + df["low"] + df["close"]) / 3.0
    vol = df["volume"].astype(float)
    # evitar volumen cero: usar un peso mínimo positivo
    vol_safe = vol.where(vol > 0, 1e-9)

    dates = df.index.normalize()
    tp_vol = typical * vol_safe

    cum_tp_vol = tp_vol.groupby(dates).cumsum()
    cum_vol = vol_safe.groupby(dates).cumsum()
    intraday_vwap = cum_tp_vol / cum_vol

    # VWAP final de la sesión = último valor acumulado del día (se conoce
    # solo al final de la sesión, se usa desplazado a nivel de sesión).
    session_final_vwap = intraday_vwap.groupby(dates).transform("last")
    session_final_close = df["close"].groupby(dates).transform("last")
    session_last_idx = df.groupby(dates).cumcount() == (
        df.groupby(dates)["close"].transform("size") - 1
    )

    return session_final_vwap, session_final_close, session_last_idx, dates


def indicators(df, n_sesiones, k_umbral, hold_bars):
    session_final_vwap, session_final_close, session_last_idx, dates = (
        _session_vwap_and_close(df)
    )

    n = len(df)
    idx = df.index

    # Serie a nivel de barra (constante dentro de cada sesión, pero solo
    # "conocida" desde la última barra de esa sesión en adelante) del
    # desplazamiento cierre-vs-vwap de esa sesión, normalizado por la
    # desviación típica de los N desplazamientos de sesiones previas.
    dist_close_vwap_por_barra = pd.Series(np.nan, index=idx)
    dist_close_vwap_por_barra[session_last_idx] = (
        session_final_close[session_last_idx] - session_final_vwap[session_last_idx]
    )
    # Propagar hacia adelante: el valor de la última barra de la sesión D
    # queda disponible desde esa barra en adelante hasta que aparezca el
    # siguiente cierre de sesión.
    dist_sesion_cerrada = dist_close_vwap_por_barra.ffill()

    # Desviación típica de las últimas n_sesiones distancias de sesión
    # (usando solo sesiones ya cerradas, sin mirar al futuro).
    dist_solo_cierres = dist_close_vwap_por_barra.dropna()
    std_solo_cierres = dist_solo_cierres.rolling(
        window=n_sesiones, min_periods=max(3, n_sesiones // 2)
    ).std()
    std_por_barra = pd.Series(np.nan, index=idx)
    std_por_barra.loc[std_solo_cierres.index] = std_solo_cierres.to_numpy()
    std_sesion_cerrada = std_por_barra.ffill()

    # z-score de la distancia de la última sesión cerrada
    z_dist = dist_sesion_cerrada / std_sesion_cerrada.replace(0, np.nan)

    # Flag: es la primera barra de una sesión nueva (para saber dónde
    # se permite la entrada)
    primera_barra_sesion = df.groupby(dates).cumcount() == 0

    out = pd.DataFrame(index=idx)
    out["session_vwap"] = session_final_vwap
    out["session_close"] = session_final_close
    out["dist_close_vwap_sesion_cerrada"] = dist_sesion_cerrada
    out["std_dist_sesiones"] = std_sesion_cerrada
    out["z_dist"] = z_dist
    out["primera_barra_sesion"] = primera_barra_sesion
    out["vwap_sesion_D_referencia"] = dist_sesion_cerrada.notna()  # auxiliar

    return out


def generate_signals(df, n_sesiones, k_umbral, hold_bars):
    ind = indicators(df, n_sesiones, k_umbral, hold_bars)
    n = len(df)

    z_dist = ind["z_dist"].to_numpy()
    primera_barra = ind["primera_barra_sesion"].to_numpy()
    vwap_ref = ind["session_vwap"].to_numpy()  # vwap de la sesión D (ya cerrada, propagado hacia adelante hasta que cambie)
    dist_sesion = ind["dist_close_vwap_sesion_cerrada"].to_numpy()
    close = df["close"].to_numpy()

    dates = df.index.normalize()
    dates_arr = dates.to_numpy()

    # vwap de la sesión inmediatamente anterior (la que generó la señal),
    # constante y disponible desde la primera barra de la sesión siguiente
    vwap_sesion_D = ind["session_vwap"].ffill().to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    condicion_senal = (z_dist < -k_umbral) & np.isfinite(z_dist)

    in_position = False
    entry_bar = -1
    entry_session_date = None

    for i in range(n):
        # gestión de posición abierta primero (barras posteriores a la entrada)
        if in_position:
            bars_held = i - entry_bar
            cambio_sesion = dates_arr[i] != entry_session_date

            # salida por recuperar el vwap de la sesión D (la que originó la señal)
            recupera_vwap = close[i] >= vwap_sesion_D[entry_bar]

            salida_horizonte = bars_held >= hold_bars

            # salida forzada al cierre de la sesión de entrada: si la
            # siguiente barra ya pertenece a otra sesión, forzamos el cierre
            # en la barra actual (última barra de la sesión de entrada)
            es_ultima_barra_de_sesion_entrada = (
                i == n - 1 or dates_arr[i + 1] != entry_session_date
            )

            if recupera_vwap or salida_horizonte or es_ultima_barra_de_sesion_entrada:
                exits[i] = True
                in_position = False
                entry_bar = -1
                entry_session_date = None
                continue

        # posibilidad de nueva entrada: solo en la primera barra de una
        # sesión, cuando la sesión anterior (ya cerrada) mostró la condición
        if (not in_position) and primera_barra[i] and condicion_senal[i]:
            entries[i] = True
            in_position = True
            entry_bar = i
            entry_session_date = dates_arr[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits