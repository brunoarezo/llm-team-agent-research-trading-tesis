import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_stop": (2.5, 6.0, "float"),
    "n_vol": (10, 80, "int"),
    "vol_min": (0.8, 2.0, "float"),
}


def _spread_and_z(df_a, df_b, n_z):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = (log_a - log_b).reindex(df_a.index)

    media = s.rolling(n_z, min_periods=n_z).mean()
    desv = s.rolling(n_z, min_periods=n_z).std()

    media_shift = media.shift(1)
    desv_shift = desv.shift(1)
    s_shift = s.shift(1)

    z = (s_shift - media_shift) / desv_shift.replace(0.0, np.nan)

    return s, media, desv, z


def indicators(df_a, df_b, n_z, umbral_z, z_stop, n_vol, vol_min):
    s, media, desv, z = _spread_and_z(df_a, df_b, n_z)

    ret_spread = s.diff()
    vol_actual = ret_spread.rolling(n_vol, min_periods=n_vol).std().shift(1)
    vol_mediana = vol_actual.expanding(min_periods=n_vol).median().shift(1)
    vol_ratio = vol_actual / vol_mediana.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_actual"] = vol_actual
    out["vol_mediana"] = vol_mediana
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df_a, df_b, n_z, umbral_z, z_stop, n_vol, vol_min):
    ind = indicators(df_a, df_b, n_z, umbral_z, z_stop, n_vol, vol_min)
    z = ind["z"]
    vol_ratio = ind["vol_ratio"]

    valido = z.notna() & vol_ratio.notna()
    dislocado = vol_ratio > vol_min

    z_prev = z.shift(1)

    entradas_largo = valido & dislocado & (z < -umbral_z)
    entradas_corto = valido & dislocado & (z > umbral_z)

    # Evitar solapes: si ambas condiciones se cumplieran a la vez (no debería
    # pasar por el signo opuesto de los umbrales, pero se fuerza exclusión).
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    cruce_cero_desde_negativo = (z_prev < 0) & (z >= 0)
    cruce_cero_desde_positivo = (z_prev > 0) & (z <= 0)

    salidas_largo = valido & (cruce_cero_desde_negativo | (z <= -z_stop))
    salidas_corto = valido & (cruce_cero_desde_positivo | (z >= z_stop))

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto