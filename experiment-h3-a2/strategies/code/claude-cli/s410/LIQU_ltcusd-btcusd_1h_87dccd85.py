import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_norm": (10, 150, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "ratio_actividad": (0.4, 1.2, "float"),
    "hold_bars": (4, 40, "int"),
}


def _spread_zscore(df_a, df_b, ventana_norm):
    ret_a = df_a["close"].pct_change()
    ret_b = df_b["close"].pct_change()

    cum_a = ret_a.rolling(ventana_norm).sum()
    cum_b = ret_b.rolling(ventana_norm).sum()

    spread = cum_a - cum_b
    spread_std = spread.rolling(ventana_norm).std()

    zscore = spread / spread_std.replace(0.0, np.nan)
    return spread, spread_std, zscore


def indicators(df_a, df_b, ventana_norm, umbral_z, ratio_actividad, hold_bars):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    spread, spread_std, zscore = _spread_zscore(df_a, df_b, ventana_norm)

    vol_media = df_a["volume"].rolling(ventana_norm).mean()
    vol_recent_3 = df_a["volume"].rolling(3).mean()
    actividad_ratio = vol_recent_3 / vol_media.replace(0.0, np.nan)

    umbral_entrada_largo = -umbral_z
    umbral_entrada_corto = umbral_z
    umbral_salida_largo = -umbral_z * 0.25
    umbral_salida_corto = umbral_z * 0.25

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["vol_media"] = vol_media
    out["vol_recent_3"] = vol_recent_3
    out["actividad_ratio"] = actividad_ratio
    out["umbral_entrada_largo"] = umbral_entrada_largo
    out["umbral_entrada_corto"] = umbral_entrada_corto
    out["umbral_salida_largo"] = umbral_salida_largo
    out["umbral_salida_corto"] = umbral_salida_corto

    return out


def generate_signals(df_a, df_b, ventana_norm, umbral_z, ratio_actividad, hold_bars):
    ind = indicators(df_a, df_b, ventana_norm, umbral_z, ratio_actividad, hold_bars)

    zscore = ind["zscore"]
    actividad_ratio = ind["actividad_ratio"]

    n = len(ind)
    entradas_largo = pd.Series(False, index=ind.index)
    salidas_largo = pd.Series(False, index=ind.index)
    entradas_corto = pd.Series(False, index=ind.index)
    salidas_corto = pd.Series(False, index=ind.index)

    valid = zscore.notna() & actividad_ratio.notna()

    cond_baja_actividad = actividad_ratio < ratio_actividad

    cond_entrada_largo_raw = valid & (zscore < -umbral_z) & cond_baja_actividad
    cond_entrada_corto_raw = valid & (zscore > umbral_z) & cond_baja_actividad

    cond_salida_largo_raw = valid & (zscore >= -umbral_z * 0.25)
    cond_salida_corto_raw = valid & (zscore <= umbral_z * 0.25)

    position = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_values = zscore.values
    act_valid = valid.values
    cond_el = cond_entrada_largo_raw.values
    cond_ec = cond_entrada_corto_raw.values
    cond_sl = cond_salida_largo_raw.values
    cond_sc = cond_salida_corto_raw.values

    out_el = np.zeros(n, dtype=bool)
    out_xl = np.zeros(n, dtype=bool)
    out_ec = np.zeros(n, dtype=bool)
    out_xc = np.zeros(n, dtype=bool)

    for i in range(n):
        if position == 0:
            if cond_el[i]:
                position = 1
                bars_in_pos = 0
                out_el[i] = True
            elif cond_ec[i]:
                position = -1
                bars_in_pos = 0
                out_ec[i] = True
        elif position == 1:
            bars_in_pos += 1
            if cond_sl[i] or bars_in_pos >= hold_bars:
                out_xl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if cond_sc[i] or bars_in_pos >= hold_bars:
                out_xc[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(out_el, index=ind.index)
    salidas_largo = pd.Series(out_xl, index=ind.index)
    entradas_corto = pd.Series(out_ec, index=ind.index)
    salidas_corto = pd.Series(out_xc, index=ind.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto