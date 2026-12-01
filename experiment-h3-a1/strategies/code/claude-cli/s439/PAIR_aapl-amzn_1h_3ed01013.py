import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback_z": (30, 300, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "max_barras": (6, 60, "int"),
    "frac_dislocacion": (0.3, 0.8, "float"),
}


def _spread_zscore(df_a, df_b, lookback_z):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    r = log_a - log_b

    media = r.rolling(window=lookback_z, min_periods=lookback_z).mean().shift(1)
    desv = r.rolling(window=lookback_z, min_periods=lookback_z).std().shift(1)

    z = (r - media) / desv.replace(0.0, np.nan)

    return r, media, desv, z


def _dislocacion_sesion(df_a, df_b, r, desv):
    # Fecha de sesion (dia calendario) para cada barra, usada para detectar
    # el inicio de la sesion sin mirar al futuro.
    fecha_sesion = pd.Series(r.index.date, index=r.index)
    es_inicio_sesion = fecha_sesion != fecha_sesion.shift(1)

    # r al inicio de la sesion en curso (se mantiene fijo durante la sesion,
    # solo usa informacion ya conocida en cada barra).
    r_inicio_sesion = r.where(es_inicio_sesion).ffill()

    cambio_en_sesion = (r - r_inicio_sesion).abs()

    return cambio_en_sesion


def indicators(df_a, df_b, lookback_z, z_entrada, z_salida, max_barras, frac_dislocacion):
    r, media, desv, z = _spread_zscore(df_a, df_b, lookback_z)
    cambio_en_sesion = _dislocacion_sesion(df_a, df_b, r, desv)

    ratio_dislocacion = cambio_en_sesion / desv.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["media_r"] = media
    out["desv_r"] = desv
    out["z"] = z
    out["cambio_en_sesion"] = cambio_en_sesion
    out["ratio_dislocacion"] = ratio_dislocacion
    return out


def generate_signals(df_a, df_b, lookback_z, z_entrada, z_salida, max_barras, frac_dislocacion):
    ind = indicators(df_a, df_b, lookback_z, z_entrada, z_salida, max_barras, frac_dislocacion)
    z = ind["z"]
    ratio_dislocacion = ind["ratio_dislocacion"]

    valido = z.notna() & ratio_dislocacion.notna()

    dislocacion_reciente = ratio_dislocacion >= frac_dislocacion

    barato = valido & (z <= -z_entrada) & dislocacion_reciente
    caro = valido & (z >= z_entrada) & dislocacion_reciente

    entradas_largo = barato & ~caro
    entradas_corto = caro & ~barato

    reversion = valido & (z.abs() <= z_salida)

    # Conteo de barras desde la ultima entrada (largo o corta), sin usar
    # informacion futura: se reconstruye secuencialmente hacia adelante.
    idx = z.index
    n = len(idx)
    entra_largo_arr = entradas_largo.to_numpy()
    entra_corto_arr = entradas_corto.to_numpy()
    reversion_arr = reversion.to_numpy()

    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    en_largo = False
    en_corto = False
    barras_desde_entrada = 0

    for i in range(n):
        if en_largo:
            barras_desde_entrada += 1
            if reversion_arr[i] or barras_desde_entrada >= max_barras:
                salidas_largo_arr[i] = True
                en_largo = False
                barras_desde_entrada = 0
        elif en_corto:
            barras_desde_entrada += 1
            if reversion_arr[i] or barras_desde_entrada >= max_barras:
                salidas_corto_arr[i] = True
                en_corto = False
                barras_desde_entrada = 0

        if not en_largo and not en_corto:
            if entra_largo_arr[i]:
                en_largo = True
                barras_desde_entrada = 0
            elif entra_corto_arr[i]:
                en_corto = True
                barras_desde_entrada = 0

    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto