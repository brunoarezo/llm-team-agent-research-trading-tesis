import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (30, 150, "int"),
    "umbral_z": (1.2, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (24, 240, "int"),
    "vol_lookback": (30, 150, "int"),
}


def _spread_zscore(df_a, df_b, ventana, vol_lookback):
    a = df_a["close"]
    b = df_b["close"]
    idx = a.index.intersection(b.index)
    a = a.loc[idx]
    b = b.loc[idx]

    spread = np.log(a) - np.log(b)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    # Régimen de dislocación: desviación actual por encima de su mediana reciente
    desv_mediana = desv.rolling(window=vol_lookback, min_periods=vol_lookback).median()
    regimen_activo = desv > desv_mediana

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "z": z,
            "desv_mediana": desv_mediana,
            "regimen_activo": regimen_activo,
        },
        index=idx,
    )
    return out


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, vol_lookback):
    return _spread_zscore(df_a, df_b, ventana, vol_lookback)


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, vol_lookback):
    ind = _spread_zscore(df_a, df_b, ventana, vol_lookback)
    idx = ind.index

    z = ind["z"]
    regimen_activo = ind["regimen_activo"].fillna(False)

    valid = z.notna() & ind["desv_mediana"].notna()

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    pos = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    valid_vals = valid.values
    regimen_vals = regimen_activo.values

    for i in range(len(idx)):
        if not valid_vals[i]:
            if pos == 1:
                salidas_largo.iloc[i] = True
                pos = 0
                barras_en_pos = 0
            elif pos == -1:
                salidas_corto.iloc[i] = True
                pos = 0
                barras_en_pos = 0
            continue

        zi = z_vals[i]

        if pos == 0:
            if regimen_vals[i] and zi < -umbral_z:
                entradas_largo.iloc[i] = True
                pos = 1
                barras_en_pos = 0
            elif regimen_vals[i] and zi > umbral_z:
                entradas_corto.iloc[i] = True
                pos = -1
                barras_en_pos = 0
        elif pos == 1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                pos = 0
                barras_en_pos = 0
        elif pos == -1:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                pos = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto