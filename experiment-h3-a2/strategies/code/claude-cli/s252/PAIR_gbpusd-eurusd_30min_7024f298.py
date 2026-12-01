import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (10, 60, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "vol_lookback": (50, 300, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, vol_lookback, hold_max):
    # df_a = gbpusd, df_b = eurusd
    ratio = df_a["close"] / df_b["close"]

    media = ratio.rolling(ventana).mean()
    std = ratio.rolling(ventana).std()
    z = (ratio - media) / std

    # mediana móvil (trailing) de la propia desviación estándar, para exigir
    # que la volatilidad actual del ratio esté por encima de su nivel típico
    std_mediana = std.rolling(vol_lookback).median()
    vol_ok = (std > std_mediana).astype(float)

    out = pd.DataFrame(
        {
            "ratio": ratio,
            "media": media,
            "std": std,
            "z": z,
            "std_mediana": std_mediana,
            "vol_ok": vol_ok,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, vol_lookback, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, vol_lookback, hold_max)
    z = ind["z"]
    vol_ok = ind["vol_ok"] > 0.5

    idx = df_a.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(len(idx)):
        zi = z.iloc[i]
        vi = bool(vol_ok.iloc[i]) if not pd.isna(vol_ok.iloc[i]) else False

        if pd.isna(zi):
            continue

        if position == 0:
            if vi and zi <= -umbral_z:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif vi and zi >= umbral_z:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if zi >= 0.0 or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if zi <= 0.0 or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto