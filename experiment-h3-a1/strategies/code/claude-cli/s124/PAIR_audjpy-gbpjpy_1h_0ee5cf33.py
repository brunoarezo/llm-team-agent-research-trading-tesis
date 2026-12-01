import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (50, 300, "int"),
    "vol_n": (10, 60, "int"),
    "z_in": (1.0, 3.0, "float"),
    "hold_max": (10, 100, "int"),
}


def _residual(df_a, df_b):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    r = log_a - log_b
    r.name = "residual"
    return r


def indicators(df_a, df_b, ventana, vol_n, z_in, hold_max):
    r = _residual(df_a, df_b)

    media = r.rolling(ventana).mean()
    desv = r.rolling(ventana).std(ddof=0)
    z = (r - media) / desv

    ret = r.diff()
    vol_real = ret.rolling(vol_n).std(ddof=0)
    vol_ref = vol_real.rolling(4 * vol_n).median()
    choque = vol_real > vol_ref

    out = pd.DataFrame(
        {
            "residual": r,
            "media": media,
            "desv": desv,
            "z": z,
            "vol_real": vol_real,
            "vol_ref": vol_ref,
            "choque": choque,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, vol_n, z_in, hold_max):
    ind = indicators(df_a, df_b, ventana, vol_n, z_in, hold_max)
    z = ind["z"]
    choque = ind["choque"]
    n = len(z)

    z_prev = z.shift(1)

    cruce_barato = (z <= -z_in) & (z_prev > -z_in)
    cruce_caro = (z >= z_in) & (z_prev < z_in)

    entradas_largo_raw = cruce_barato & choque
    entradas_corto_raw = cruce_caro & choque

    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    valid = ~np.isnan(z_vals)
    el_raw = entradas_largo_raw.values
    ec_raw = entradas_corto_raw.values

    posicion = 0  # 0 = plana, 1 = largo, -1 = corto
    barras_en_pos = 0
    signo_entrada = 0

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid[i]:
            continue

        if posicion == 0:
            if el_raw[i]:
                posicion = 1
                barras_en_pos = 0
                signo_entrada = -1  # entramos con z negativo
                el[i] = True
            elif ec_raw[i]:
                posicion = -1
                barras_en_pos = 0
                signo_entrada = 1  # entramos con z positivo
                ec[i] = True
        else:
            barras_en_pos += 1
            salir_por_reversion = False
            zi = z_vals[i]
            if posicion == 1 and zi >= 0:
                salir_por_reversion = True
            elif posicion == -1 and zi <= 0:
                salir_por_reversion = True

            salir_por_tiempo = barras_en_pos >= hold_max

            if salir_por_reversion or salir_por_tiempo:
                if posicion == 1:
                    sl[i] = True
                else:
                    sc[i] = True
                posicion = 0
                barras_en_pos = 0
                signo_entrada = 0

    entradas_largo = pd.Series(el, index=df_a.index)
    salidas_largo = pd.Series(sl, index=df_a.index)
    entradas_corto = pd.Series(ec, index=df_a.index)
    salidas_corto = pd.Series(sc, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto