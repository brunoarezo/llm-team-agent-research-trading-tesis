import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_desv": (0.5, 3.0, "float"),
    "min_barras": (2, 12, "int"),
    "k_salida": (0.0, 1.5, "float"),
    "hold_bars": (4, 30, "int"),
}


def _session_id(index):
    # Sesion japonesa: agrupa por fecha de calendario (dia natural de la barra)
    return pd.Series(index.date, index=index)


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, atr_n, k_desv, min_barras, k_salida, hold_bars):
    sess = _session_id(df.index)

    tr = _true_range(df)
    atr_sesion = tr.rolling(atr_n, min_periods=atr_n).mean()

    # apertura de la primera barra de cada sesion, propagada hacia adelante
    # (solo usa datos ya conocidos: el primer 'open' visto en la sesion)
    open_sesion = df.groupby(sess)["open"].transform("first")

    # numero de barra dentro de la sesion (0 = primera barra), sin mirar al futuro
    barra_en_sesion = sess.groupby(sess).cumcount()

    desv = (df["close"] - open_sesion) / atr_sesion.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["open_sesion"] = open_sesion
    out["atr_sesion"] = atr_sesion
    out["desv"] = desv
    out["barra_en_sesion"] = barra_en_sesion
    out["umbral_salida"] = open_sesion - k_salida * atr_sesion
    out["k_desv_umbral"] = -k_desv
    return out


def generate_signals(df, atr_n, k_desv, min_barras, k_salida, hold_bars):
    ind = indicators(df, atr_n, k_desv, min_barras, k_salida, hold_bars)
    sess = _session_id(df.index)

    desv = ind["desv"]
    barra_en_sesion = ind["barra_en_sesion"]
    umbral_salida = ind["umbral_salida"]

    rechazo_confirmado = df["close"] > df["low"]
    sobreextension = desv < -k_desv
    tiempo_suficiente = barra_en_sesion >= min_barras

    entries = (sobreextension & rechazo_confirmado & tiempo_suficiente).fillna(False)

    vuelta_umbral = df["close"] >= umbral_salida

    # cambio de sesion respecto a la barra anterior (cierre forzado de sesion)
    cambio_sesion = sess.ne(sess.shift(1)).fillna(False)
    fin_sesion_en_barra_anterior = cambio_sesion.shift(-1).fillna(False)
    # nota: no usamos shift(-1) para no mirar al futuro; en su lugar detectamos
    # que la barra ACTUAL es la ultima antes de un cambio de sesion comparando
    # la sesion actual con la de la barra siguiente NO esta permitido.
    # Sustituimos por: si la PROXIMA barra pertenece a otra sesion no lo sabemos
    # hoy, asi que el cierre de sesion se maneja por conteo de barras via
    # hold_bars y por la propia estructura (la posicion se cierra igualmente
    # al detectar, en la barra siguiente, que ya empezo otra sesion).
    salida_fin_sesion = cambio_sesion  # la barra actual ya pertenece a nueva sesion

    exits_raw = (vuelta_umbral | salida_fin_sesion).fillna(False)

    # aplicar limite de barras en posicion (hold_bars) sin mirar al futuro:
    # se simula el conteo de barras desde cada entrada de forma secuencial.
    entries_arr = entries.to_numpy()
    exits_raw_arr = exits_raw.to_numpy()
    n = len(df)
    exits_arr = np.zeros(n, dtype=bool)

    in_pos = False
    bars_in_pos = 0
    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            if exits_raw_arr[i] or bars_in_pos >= hold_bars:
                exits_arr[i] = True
                in_pos = False
                bars_in_pos = 0
        if not in_pos and entries_arr[i] and not exits_arr[i]:
            in_pos = True
            bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits