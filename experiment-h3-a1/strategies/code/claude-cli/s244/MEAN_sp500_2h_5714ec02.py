import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_ret": (0.003, 0.02, "float"),   # caida minima de la sesion previa / objetivo de salida (0.3% a 2%)
    "factor_v": (0.4, 1.2, "float"),        # V_prev < factor_v * media(V) -> que tan "decreciente" debe ser el volumen
    "n_sesiones": (5, 40, "int"),           # ventana (en sesiones) para la media de volumen de referencia
    "hold_bars": (1, 8, "int"),             # barras de 2h maximas en posicion
}


def _session_key(df):
    # Una sesion = un dia calendario. Sirve para agrupar barras intradia.
    return pd.Series(df.index.normalize(), index=df.index)


def indicators(df, umbral_ret, factor_v, n_sesiones, hold_bars):
    n_sesiones = int(n_sesiones)

    sess = _session_key(df)

    # Agregados por sesion (cada valor solo depende de barras DENTRO de esa sesion).
    close_per_session = df.groupby(sess)["close"].last()
    vol_per_session = df.groupby(sess)["volume"].sum()

    # Retorno propio de cada sesion, conocido recien al cerrar esa sesion.
    sess_ret = close_per_session.pct_change()

    # Volumen "normal" de referencia: media de las n_sesiones ANTERIORES a cada
    # sesion (sin incluir la sesion misma), para no comparar V contra si mismo.
    sess_vol_baseline = (
        vol_per_session.shift(1).rolling(n_sesiones, min_periods=n_sesiones).mean()
    )

    # Todo lo anterior describe la sesion que se acaba de cerrar. Para usarlo en
    # la sesion SIGUIENTE (que es cuando se evalua la entrada) desplazamos una
    # posicion mas a nivel de sesion: en la sesion s se ve lo que paso en s-1.
    ret_prev_session = sess_ret.shift(1)
    vol_prev_session = vol_per_session.shift(1)
    vol_baseline_prev = sess_vol_baseline.shift(1)
    prev_session_close = close_per_session.shift(1)

    # Mapear los valores de nivel-sesion a cada barra de esa sesion (constante
    # durante toda la sesion, ya que solo depende de sesiones cerradas).
    ret_prev_bar = sess.map(ret_prev_session)
    vol_prev_bar = sess.map(vol_prev_session)
    vol_baseline_bar = sess.map(vol_baseline_prev)
    prev_close_bar = sess.map(prev_session_close)

    is_first_bar_session = sess.ne(sess.shift(1))

    out = pd.DataFrame(index=df.index)
    out["ret_prev_session"] = ret_prev_bar
    out["vol_prev_session"] = vol_prev_bar
    out["vol_baseline"] = vol_baseline_bar
    out["prev_session_close"] = prev_close_bar
    out["target_close"] = prev_close_bar * (1.0 + umbral_ret)
    out["is_first_bar_session"] = is_first_bar_session
    return out


def generate_signals(df, umbral_ret, factor_v, n_sesiones, hold_bars):
    hold_bars = int(hold_bars)
    ind = indicators(df, umbral_ret, factor_v, n_sesiones, hold_bars)

    cond_ret = ind["ret_prev_session"] < -umbral_ret
    cond_vol = ind["vol_prev_session"] < (factor_v * ind["vol_baseline"])
    cond_first_bar = ind["is_first_bar_session"]

    entries = (cond_ret & cond_vol & cond_first_bar).fillna(False)

    close_arr = df["close"].to_numpy()
    target_arr = ind["target_close"].to_numpy()
    entries_arr = entries.to_numpy()

    n = len(df)
    exit_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0
    entry_target = np.nan

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            hit_target = (not np.isnan(entry_target)) and (close_arr[i] > entry_target)
            if bars_in_pos >= hold_bars or hit_target:
                exit_arr[i] = True
                in_position = False

        if (not in_position) and entries_arr[i]:
            in_position = True
            bars_in_pos = 0
            entry_target = target_arr[i]

    exits = pd.Series(exit_arr, index=df.index)
    return entries, exits