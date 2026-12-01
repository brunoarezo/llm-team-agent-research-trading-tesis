import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_beta": (20, 150, "int"),
    "n_z": (10, 80, "int"),
    "z_entrada": (0.5, 2.5, "float"),
    "z_salida": (0.1, 1.2, "float"),
}


def _calcular_nucleo(df_a, df_b, n_beta, n_z):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r_ndx = np.log(close_a / close_a.shift(1))
    r_sp500 = np.log(close_b / close_b.shift(1))

    cov = r_ndx.rolling(n_beta).cov(r_sp500)
    var = r_sp500.rolling(n_beta).var()
    var_segura = var.replace(0.0, np.nan)
    beta = cov / var_segura

    residuo = r_ndx - beta * r_sp500
    R = residuo.rolling(n_z).sum()
    R_media = R.rolling(n_z).mean()
    R_desv = R.rolling(n_z).std()
    R_desv_segura = R_desv.replace(0.0, np.nan)
    z = (R - R_media) / R_desv_segura

    # Horario de sesión y última barra del día: se derivan exclusivamente
    # del propio timestamp de la barra actual (hora/minuto fijos, conocidos
    # de antemano), nunca comparando con barras posteriores del mismo día.
    idx = df_a.index
    minuto_del_dia = idx.hour * 60 + idx.minute
    en_sesion = pd.Series(
        (minuto_del_dia >= 9 * 60 + 30) & (minuto_del_dia <= 16 * 60),
        index=idx,
    )
    ultima_barra_sesion = pd.Series(
        minuto_del_dia >= 15 * 60 + 30,
        index=idx,
    ) & en_sesion

    return {
        "r_ndx": r_ndx,
        "r_sp500": r_sp500,
        "beta": beta,
        "residuo": residuo,
        "R": R,
        "R_media": R_media,
        "R_desv": R_desv,
        "z": z,
        "en_sesion": en_sesion,
        "ultima_barra_sesion": ultima_barra_sesion,
    }


def indicators(df_a, df_b, n_beta, n_z, z_entrada, z_salida):
    nucleo = _calcular_nucleo(df_a, df_b, n_beta, n_z)

    out = pd.DataFrame(index=df_a.index)
    out["r_ndx"] = nucleo["r_ndx"]
    out["r_sp500"] = nucleo["r_sp500"]
    out["beta"] = nucleo["beta"]
    out["residuo"] = nucleo["residuo"]
    out["R"] = nucleo["R"]
    out["R_media"] = nucleo["R_media"]
    out["R_desv"] = nucleo["R_desv"]
    out["z"] = nucleo["z"]
    out["umbral_entrada_sup"] = z_entrada
    out["umbral_entrada_inf"] = -z_entrada
    out["umbral_salida_sup"] = z_salida
    out["umbral_salida_inf"] = -z_salida
    out["en_sesion"] = nucleo["en_sesion"].astype(int)
    out["ultima_barra_sesion"] = nucleo["ultima_barra_sesion"].astype(int)
    return out


def generate_signals(df_a, df_b, n_beta, n_z, z_entrada, z_salida):
    nucleo = _calcular_nucleo(df_a, df_b, n_beta, n_z)
    z = nucleo["z"]
    en_sesion = nucleo["en_sesion"]
    ultima_barra_sesion = nucleo["ultima_barra_sesion"]

    puede_entrar = en_sesion & (~ultima_barra_sesion)

    entradas_largo = puede_entrar & (z < -z_entrada)
    entradas_corto = puede_entrar & (z > z_entrada)

    condicion_reversion = z.abs() < z_salida
    condicion_salida = condicion_reversion | ultima_barra_sesion

    salidas_largo = condicion_salida.copy()
    salidas_corto = condicion_salida.copy()

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto