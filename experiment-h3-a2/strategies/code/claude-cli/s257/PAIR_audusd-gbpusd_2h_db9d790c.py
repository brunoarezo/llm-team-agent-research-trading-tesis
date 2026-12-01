import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (200, 1200, "int"),
    "vol_fast": (10, 100, "int"),
    "pctl_entry": (5.0, 30.0, "float"),
    "hold_max": (10, 120, "int"),
    "pctl_lookback": (300, 1500, "int"),
}


def _spread_and_z(df_a, df_b, lookback, vol_fast):
    s = np.log(df_a["close"]) - np.log(df_b["close"])
    media = s.rolling(lookback, min_periods=lookback).mean()
    desv = s.rolling(lookback, min_periods=lookback).std(ddof=0)
    z = (s - media) / desv.replace(0.0, np.nan)

    desv_fast = s.rolling(vol_fast, min_periods=vol_fast).std(ddof=0)
    desv_fast_mediana = desv_fast.rolling(lookback, min_periods=lookback).median()

    return s, media, desv, z, desv_fast, desv_fast_mediana


def indicators(df_a, df_b, lookback, vol_fast, pctl_entry, hold_max, pctl_lookback):
    s, media, desv, z, desv_fast, desv_fast_mediana = _spread_and_z(
        df_a, df_b, lookback, vol_fast
    )

    umbral_bajo = z.rolling(pctl_lookback, min_periods=pctl_lookback).quantile(
        pctl_entry / 100.0
    )
    umbral_alto = z.rolling(pctl_lookback, min_periods=pctl_lookback).quantile(
        1.0 - pctl_entry / 100.0
    )
    umbral_medio = z.rolling(pctl_lookback, min_periods=pctl_lookback).quantile(0.5)

    dispersion_activa = desv_fast > desv_fast_mediana

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_fast"] = desv_fast
    out["desv_fast_mediana"] = desv_fast_mediana
    out["dispersion_activa"] = dispersion_activa
    out["umbral_bajo"] = umbral_bajo
    out["umbral_alto"] = umbral_alto
    out["umbral_medio"] = umbral_medio
    return out


def generate_signals(df_a, df_b, lookback, vol_fast, pctl_entry, hold_max, pctl_lookback):
    ind = indicators(df_a, df_b, lookback, vol_fast, pctl_entry, hold_max, pctl_lookback)

    z = ind["z"]
    umbral_bajo = ind["umbral_bajo"]
    umbral_alto = ind["umbral_alto"]
    umbral_medio = ind["umbral_medio"]
    dispersion_activa = ind["dispersion_activa"]

    valido = (
        z.notna()
        & umbral_bajo.notna()
        & umbral_alto.notna()
        & umbral_medio.notna()
        & dispersion_activa
    )

    barato = valido & (z <= umbral_bajo)
    caro = valido & (z >= umbral_alto)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()
    medio_vals = umbral_medio.to_numpy()
    barato_vals = barato.to_numpy()
    caro_vals = caro.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    en_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    en_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        z_i = z_vals[i]
        medio_i = medio_vals[i]
        valido_z = not np.isnan(z_i) and not np.isnan(medio_i)

        if posicion == 1:
            barras_en_pos += 1
            cruce_medio = valido_z and z_i >= medio_i
            if cruce_medio or barras_en_pos >= hold_max:
                sal_l[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            cruce_medio = valido_z and z_i <= medio_i
            if cruce_medio or barras_en_pos >= hold_max:
                sal_c[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if barato_vals[i]:
                en_l[i] = True
                posicion = 1
                barras_en_pos = 0
            elif caro_vals[i]:
                en_c[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(en_l, index=z.index)
    salidas_largo = pd.Series(sal_l, index=z.index)
    entradas_corto = pd.Series(en_c, index=z.index)
    salidas_corto = pd.Series(sal_c, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto