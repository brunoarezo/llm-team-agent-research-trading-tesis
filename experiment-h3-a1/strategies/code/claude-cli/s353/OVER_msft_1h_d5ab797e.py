import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (5, 20, "int"),
    "n_ref": (20, 80, "int"),
    "calma_mult": (0.5, 1.5, "float"),
    "umbral_caida": (0.005, 0.05, "float"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, n_vol, n_ref, calma_mult, umbral_caida):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_recent = tr.rolling(n_vol).mean()
    atr_ref = tr.rolling(n_ref).mean()
    calma_ratio = atr_recent / atr_ref

    sess_id = _session_id(df.index)
    is_new_session = sess_id != sess_id.shift(1)

    # primer close de cada sesion: forward-fill del close en la barra donde
    # empieza la sesion, sin usar informacion futura
    first_close_of_session = close.where(is_new_session).ffill()

    session_return = close / first_close_of_session - 1.0

    out = pd.DataFrame(index=df.index)
    out["calma_ratio"] = calma_ratio
    out["session_return"] = session_return
    out["is_new_session"] = is_new_session
    out["sess_id"] = sess_id.values
    return out


def generate_signals(df, n_vol, n_ref, calma_mult, umbral_caida):
    ind = indicators(df, n_vol, n_ref, calma_mult, umbral_caida)

    sess_id = ind["sess_id"]
    is_new_session = ind["is_new_session"]

    # la barra de cierre de sesion es la barra inmediatamente anterior
    # a un cambio de sesion (confirmado solo cuando llega la siguiente barra,
    # pero usamos shift(-1) == next session start -> esto usaria futuro).
    # En su lugar: detectamos el cierre de sesion de forma causal, marcando
    # como "cierre confirmado" la barra anterior en el instante en que
    # observamos el inicio de la nueva sesion (es decir, la señal de entrada
    # se evalua y se coloca en la barra de inicio de la nueva sesion, pero
    # la POSICION se considera abierta desde el cierre anterior solo a
    # efectos conceptuales; operativamente entramos en la primera barra de
    # la nueva sesion usando datos ya cerrados de la sesion previa).
    calma_ratio = ind["calma_ratio"]
    session_return = ind["session_return"]

    # Valores de la ULTIMA barra ya cerrada de la sesion previa, disponibles
    # en el momento en que arranca una nueva sesion (shift(1) = barra anterior,
    # que es precisamente el cierre de la sesion previa cuando is_new_session es True)
    prev_calma = calma_ratio.shift(1)
    prev_session_return = session_return.shift(1)

    calma_ok = prev_calma < calma_mult
    caida_ok = prev_session_return > -umbral_caida

    # Entrada: en la primera barra de la nueva sesion, usando los valores
    # ya cerrados de la barra de cierre de la sesion anterior.
    entries = is_new_session & calma_ok & caida_ok
    entries = entries.fillna(False)

    # Salida: en el cierre de la primera barra de la sesion (la misma barra
    # de entrada), una barra despues -> shift(1) de la señal de entrada,
    # es decir, se cierra en la siguiente barra tras haber entrado.
    exits = entries.shift(1).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits