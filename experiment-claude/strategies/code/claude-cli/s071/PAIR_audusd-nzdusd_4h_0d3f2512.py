import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (60, 400, "int"),
    "z_in": (1.2, 3.5, "float"),
    "z_out": (0.1, 1.2, "float"),
    "hold_max": (12, 120, "int"),
    "vol_lookback": (150, 400, "int"),
}


def _compute_spread_stats(df_a, df_b, ventana, vol_lookback):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std()

    zscore = (spread - media) / desv.replace(0.0, np.nan)

    desv_mediana = desv.rolling(vol_lookback, min_periods=vol_lookback).median()
    vol_filtro = desv > desv_mediana

    return spread, media, desv, zscore, desv_mediana, vol_filtro


def indicators(df_a, df_b, ventana, z_in, z_out, hold_max, vol_lookback):
    spread, media, desv, zscore, desv_mediana, vol_filtro = _compute_spread_stats(
        df_a, df_b, ventana, vol_lookback
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    out["desv_mediana"] = desv_mediana
    out["vol_filtro"] = vol_filtro.astype(float)
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, hold_max, vol_lookback):
    spread, media, desv, zscore, desv_mediana, vol_filtro = _compute_spread_stats(
        df_a, df_b, ventana, vol_lookback
    )

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = zscore.to_numpy()
    vol_ok = vol_filtro.to_numpy()

    valid = ~np.isnan(z_vals) & vol_ok

    entrada_largo_cruda = valid & (z_vals < -z_in)
    entrada_corto_cruda = valid & (z_vals > z_in)

    salida_largo_cruda = (~np.isnan(z_vals)) & (z_vals >= -z_out)
    salida_corto_cruda = (~np.isnan(z_vals)) & (z_vals <= z_out)

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_posicion = 0

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        if posicion == 0:
            if entrada_largo_cruda[i]:
                posicion = 1
                barras_en_posicion = 0
                ent_l[i] = True
            elif entrada_corto_cruda[i]:
                posicion = -1
                barras_en_posicion = 0
                ent_c[i] = True
        elif posicion == 1:
            barras_en_posicion += 1
            if salida_largo_cruda[i] or barras_en_posicion >= hold_max:
                sal_l[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if salida_corto_cruda[i] or barras_en_posicion >= hold_max:
                sal_c[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(ent_l, index=idx)
    salidas_largo = pd.Series(sal_l, index=idx)
    entradas_corto = pd.Series(ent_c, index=idx)
    salidas_corto = pd.Series(sal_c, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto