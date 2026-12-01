import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras": (2, 6, "int"),
    "caida_min": (0.5, 3.0, "float"),
    "vent_vol": (10, 60, "int"),
    "mult_vol": (1.0, 3.0, "float"),
    "hold_max": (2, 15, "int"),
}


def indicators(df, n_barras, caida_min, vent_vol, mult_vol, hold_max):
    close = df["close"]
    volume = df["volume"]

    ret1 = close.pct_change()
    ret_acum = close.pct_change(n_barras)
    vol_ret = ret1.rolling(vent_vol).std()
    umbral_caida = -caida_min * vol_ret

    vol_mediana = volume.rolling(vent_vol).median()
    umbral_volumen = mult_vol * vol_mediana

    cierre_sobre_minimo = close > df["low"]

    cierre_previo_secuencia = close.shift(n_barras)

    out = pd.DataFrame(index=df.index)
    out["ret_acum"] = ret_acum
    out["umbral_caida"] = umbral_caida
    out["vol_ticks"] = volume
    out["umbral_volumen"] = umbral_volumen
    out["cierre_sobre_minimo"] = cierre_sobre_minimo
    out["cierre_previo_secuencia"] = cierre_previo_secuencia
    return out


def generate_signals(df, n_barras, caida_min, vent_vol, mult_vol, hold_max):
    ind = indicators(df, n_barras, caida_min, vent_vol, mult_vol, hold_max)
    close = df["close"]

    condicion_caida = ind["ret_acum"] < ind["umbral_caida"]
    condicion_volumen = ind["vol_ticks"] > ind["umbral_volumen"]
    condicion_cierre = ind["cierre_sobre_minimo"]

    entries = (condicion_caida & condicion_volumen & condicion_cierre).fillna(False)

    exits = pd.Series(False, index=df.index)
    barras_en_posicion = 0
    nivel_recuperacion = np.nan
    en_posicion = False

    idx = df.index
    n = len(idx)
    cierre_previo_secuencia = ind["cierre_previo_secuencia"]

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            precio_actual = close.iloc[i]
            condicion_tiempo = barras_en_posicion >= hold_max
            condicion_recuperacion = (
                not np.isnan(nivel_recuperacion) and precio_actual >= nivel_recuperacion
            )
            if condicion_tiempo or condicion_recuperacion:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
                nivel_recuperacion = np.nan

        if not en_posicion and entries.iloc[i]:
            en_posicion = True
            barras_en_posicion = 0
            nivel_recuperacion = cierre_previo_secuencia.iloc[i]
            entries.iloc[i] = True

    return entries, exits