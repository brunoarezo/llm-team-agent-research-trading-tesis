import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_sigma": (0.3, 1.5, "float"),
    "objetivo_mov": (0.8, 2.5, "float"),
    "stop_mov": (0.5, 2.0, "float"),
}

SIGMA_BARRA = 0.00153
MOV_UNIT = 0.001221


def _hora_broker(df):
    return df.index.hour


def indicators(df, umbral_sigma, objetivo_mov, stop_mov):
    hora = _hora_broker(df)
    ret_barra = df["close"] / df["open"] - 1.0

    es_16 = pd.Series(hora == 16, index=df.index)
    umbral_ret = -umbral_sigma * SIGMA_BARRA

    condicion_rampa = pd.Series(ret_barra <= umbral_ret, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["hora_broker"] = hora
    out["ret_barra"] = ret_barra
    out["es_barra_16"] = es_16
    out["umbral_ret"] = umbral_ret
    out["condicion_rampa"] = condicion_rampa
    out["objetivo_frac"] = objetivo_mov * MOV_UNIT
    out["stop_frac"] = stop_mov * MOV_UNIT
    return out


def generate_signals(df, umbral_sigma, objetivo_mov, stop_mov):
    ind = indicators(df, umbral_sigma, objetivo_mov, stop_mov)

    hora = ind["hora_broker"]
    es_16 = ind["es_barra_16"]
    condicion_rampa = ind["condicion_rampa"]
    objetivo_frac = objetivo_mov * MOV_UNIT
    stop_frac = stop_mov * MOV_UNIT

    n = len(df)
    close = df["close"].to_numpy()
    hora_arr = hora.to_numpy()
    es_16_arr = es_16.to_numpy()
    cond_arr = condicion_rampa.to_numpy()
    fecha_arr = df.index.date

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    entry_price = 0.0
    entry_fecha = None

    for i in range(n):
        if en_posicion:
            objetivo_precio = entry_price * (1.0 + objetivo_frac)
            stop_precio = entry_price * (1.0 - stop_frac)
            es_cierre_forzado = (hora_arr[i] == 22) and (fecha_arr[i] == entry_fecha)

            if close[i] >= objetivo_precio:
                exits[i] = True
                en_posicion = False
            elif close[i] <= stop_precio:
                exits[i] = True
                en_posicion = False
            elif es_cierre_forzado:
                exits[i] = True
                en_posicion = False

        if (not en_posicion) and es_16_arr[i] and cond_arr[i] and not exits[i]:
            entries[i] = True
            en_posicion = True
            entry_price = close[i]
            entry_fecha = fecha_arr[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits