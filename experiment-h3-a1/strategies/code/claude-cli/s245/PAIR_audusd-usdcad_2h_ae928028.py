import pandas as pd
import numpy as np

# Estrategia de pares: audusd (pata A) vs usdcad (pata B)
# Spread sintetico: s = log(close_audusd) + log(close_usdcad)
# "Largo" del spread = comprar audusd / vender usdcad (spread barato, z muy negativo)
# "Corto" del spread = vender audusd / comprar usdcad (spread caro, z muy positivo)

PARAM_SPACE = {
    "ventana": (20, 200, "int"),      # ventana de la media/desviacion del spread (barras de 2h)
    "umbral_z": (1.0, 3.0, "float"),  # z-score de entrada
    "z_out": (0.0, 1.5, "float"),     # z-score de salida (reversion a la media)
    "hold_max": (10, 300, "int"),     # barras maximas en posicion antes de forzar salida
    "vol_max": (1.2, 5.0, "float"),   # multiplo de la mediana historica de vol realizada del spread
}


def indicators(df_a, df_b, ventana, umbral_z, z_out, hold_max, vol_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a + log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    desv_segura = desv.replace(0.0, np.nan)
    zscore = (spread - media) / desv_segura

    # Vol realizada del spread (misma desviacion movil) y su mediana historica causal
    vol_real = desv
    vol_mediana = vol_real.expanding(min_periods=ventana).median()
    filtro_ok = vol_real <= (vol_max * vol_mediana)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "zscore": zscore,
            "vol_real": vol_real,
            "vol_mediana": vol_mediana,
            "filtro_ok": filtro_ok,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_out, hold_max, vol_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_out, hold_max, vol_max)
    idx = ind.index

    z = ind["zscore"].values
    filtro_ok = ind["filtro_ok"].fillna(False).values

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(len(idx)):
        zi = z[i]
        if np.isnan(zi):
            continue
        fi = filtro_ok[i]

        if posicion == 0:
            if fi and zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif fi and zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0

        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < z_out or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < z_out or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto