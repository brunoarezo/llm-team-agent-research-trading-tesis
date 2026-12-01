import numpy as np
import pandas as pd

# Convención de instrumentos para esta estrategia de par:
#   df_a -> gbpusd (pata "cara" del cociente)
#   df_b -> eurusd (pata "barata" del cociente)
# ratio = close_gbpusd / close_eurusd
#
# "Largo del spread"  = comprar gbpusd (A) y vender eurusd (B)
# "Corto del spread"  = vender gbpusd (A) y comprar eurusd (B)

PARAM_SPACE = {
    "lookback": (10, 150, "int"),          # ventana del z-score del cociente
    "umbral_z": (1.0, 3.0, "float"),       # umbral de entrada en desviaciones estándar
    "disp_min": (0.6, 1.4, "float"),       # dispersión relativa mínima exigida para entrar
    "disp_ventana_mult": (2, 8, "int"),    # múltiplo de lookback para la ventana larga de dispersión
    "hold_max": (5, 60, "int"),            # barras máximas en posición antes de forzar salida
}


def indicators(df_a, df_b, lookback, umbral_z, disp_min, disp_ventana_mult, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = (close_a / close_b).reindex(close_a.index)

    media = ratio.rolling(window=lookback, min_periods=lookback).mean()
    desvest = ratio.rolling(window=lookback, min_periods=lookback).std()
    z = (ratio - media) / desvest.replace(0.0, np.nan)

    ret_ratio = ratio.pct_change()
    ventana_larga = int(lookback * disp_ventana_mult)

    disp_corta = ret_ratio.rolling(window=lookback, min_periods=lookback).std()
    disp_larga = disp_corta.rolling(window=ventana_larga, min_periods=ventana_larga).mean()
    disp = disp_corta / disp_larga.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "ratio": ratio,
            "media": media,
            "desvest": desvest,
            "z": z,
            "ret_ratio": ret_ratio,
            "disp_corta": disp_corta,
            "disp_larga": disp_larga,
            "disp": disp,
        },
        index=close_a.index,
    )
    return out


def generate_signals(df_a, df_b, lookback, umbral_z, disp_min, disp_ventana_mult, hold_max):
    ind = indicators(df_a, df_b, lookback, umbral_z, disp_min, disp_ventana_mult, hold_max)
    z = ind["z"]
    disp = ind["disp"]

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.to_numpy()
    disp_vals = disp.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        di = disp_vals[i]

        if np.isnan(zi) or np.isnan(di):
            continue

        if position == 0:
            if zi < -umbral_z and di > disp_min:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > umbral_z and di > disp_min:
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