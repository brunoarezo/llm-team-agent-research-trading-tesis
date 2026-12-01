import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_debilidad": (0.001, 0.02, "float"),
    "h_cierre": (14, 22, "int"),
    "h_entrada": (0, 10, "int"),
    "hold_horas": (12, 96, "int"),
    "ret_objetivo": (0.001, 0.02, "float"),
}


def indicators(df, umbral_debilidad, h_cierre, h_entrada, hold_horas, ret_objetivo):
    idx = df.index
    weekday = idx.weekday
    hour = idx.hour
    fecha = idx.normalize()

    # Open del primer bar de cada dia (causal: solo usa datos ya conocidos
    # dentro del propio dia, nunca de dias futuros).
    open_dia = df.groupby(fecha)["open"].transform("first")

    # Retorno intradia respecto al open del dia en curso.
    ret_intraday = df["close"] / open_dia - 1.0

    # Retorno de cierre del viernes: solo se materializa en la barra
    # weekday==4 (viernes) y hour==h_cierre; el resto queda NaN.
    es_cierre_viernes = (weekday == 4) & (hour == h_cierre)
    ret_viernes_close = ret_intraday.where(es_cierre_viernes)

    # Se propaga hacia adelante en el tiempo (ffill = solo pasado -> presente,
    # nunca futuro -> pasado) para que el lunes disponga del ultimo valor
    # de cierre del viernes anterior.
    weekly_signal = ret_viernes_close.ffill()

    out = pd.DataFrame(index=idx)
    out["open_dia"] = open_dia
    out["ret_intraday"] = ret_intraday
    out["ret_viernes_close"] = ret_viernes_close
    out["weekly_signal"] = weekly_signal
    return out


def generate_signals(df, umbral_debilidad, h_cierre, h_entrada, hold_horas, ret_objetivo):
    ind = indicators(df, umbral_debilidad, h_cierre, h_entrada, hold_horas, ret_objetivo)
    weekly_signal = ind["weekly_signal"]

    idx = df.index
    weekday = idx.weekday
    hour = idx.hour

    condicion_entrada = (
        (weekday == 0)
        & (hour == h_entrada)
        & weekly_signal.notna()
        & (weekly_signal <= -umbral_debilidad)
    ).to_numpy()

    close = df["close"].to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    precio_entrada = None
    tiempo_entrada = None

    for i in range(n):
        if not en_posicion:
            if condicion_entrada[i]:
                entries[i] = True
                en_posicion = True
                precio_entrada = close[i]
                tiempo_entrada = idx[i]
        else:
            salida_tiempo = (idx[i] - tiempo_entrada) >= pd.Timedelta(hours=hold_horas)
            salida_precio = close[i] >= precio_entrada * (1.0 + ret_objetivo)
            if salida_tiempo or salida_precio:
                exits[i] = True
                en_posicion = False
                precio_entrada = None
                tiempo_entrada = None

    entries = pd.Series(entries, index=idx)
    exits = pd.Series(exits, index=idx)
    return entries, exits