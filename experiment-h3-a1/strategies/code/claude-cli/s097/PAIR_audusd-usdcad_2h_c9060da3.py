import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "stop_z": (3.0, 6.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _build_spread(df_a, df_b, lookback):
    """
    df_a = audusd, df_b = usdcad.
    aud_largo = ln(audusd); cad_largo = -ln(usdcad) (usdcad invertido).
    spread s = aud_largo - cad_largo = ln(audusd) + ln(usdcad).
    Todo causal: rolling() usa solo barras pasadas y la actual.
    """
    idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    aud_largo = np.log(close_a)
    cad_largo = -np.log(close_b)
    spread = aud_largo - cad_largo

    media = spread.rolling(lookback, min_periods=lookback).mean()
    desv = spread.rolling(lookback, min_periods=lookback).std()
    zscore = (spread - media) / desv

    desv_mediana = desv.rolling(100, min_periods=100).median()
    filtro_activo = desv > desv_mediana

    return idx, spread, media, desv, zscore, desv_mediana, filtro_activo


def indicators(df_a, df_b, lookback, entry_z, exit_z, stop_z, hold_max):
    idx, spread, media, desv, zscore, desv_mediana, filtro_activo = _build_spread(
        df_a, df_b, lookback
    )
    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "zscore": zscore,
            "desv_mediana": desv_mediana,
            "filtro_activo": filtro_activo,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, stop_z, hold_max):
    idx, spread, media, desv, zscore, desv_mediana, filtro_activo = _build_spread(
        df_a, df_b, lookback
    )

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barra_entrada = None

    z_vals = zscore.values
    filtro_vals = filtro_activo.values

    for i, t in enumerate(idx):
        zt = z_vals[i]
        filt = filtro_vals[i]

        if pd.isna(zt) or pd.isna(filt):
            continue

        if posicion == 0:
            if filt and zt < -entry_z:
                posicion = 1
                barra_entrada = i
                entradas_largo.iloc[i] = True
            elif filt and zt > entry_z:
                posicion = -1
                barra_entrada = i
                entradas_corto.iloc[i] = True

        elif posicion == 1:
            barras_en_pos = i - barra_entrada
            if (abs(zt) > stop_z) or (abs(zt) < exit_z) or (barras_en_pos >= hold_max):
                salidas_largo.iloc[i] = True
                posicion = 0
                barra_entrada = None

        elif posicion == -1:
            barras_en_pos = i - barra_entrada
            if (abs(zt) > stop_z) or (abs(zt) < exit_z) or (barras_en_pos >= hold_max):
                salidas_corto.iloc[i] = True
                posicion = 0
                barra_entrada = None

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto