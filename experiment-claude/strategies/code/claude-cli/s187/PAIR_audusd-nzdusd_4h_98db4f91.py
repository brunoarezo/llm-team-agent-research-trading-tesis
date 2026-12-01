import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (10, 120, "int"),
    "vol_pctl_max": (0.70, 0.98, "float"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_pctl_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) - np.log(close_b)
    media = s.rolling(ventana, min_periods=ventana).mean()
    desv = s.rolling(ventana, min_periods=ventana).std()
    z = (s - media) / desv

    # Ventana ~6 meses en barras de 4h: 6*30*6 = 1080 barras
    ventana_regimen = 1080
    min_periods_regimen = max(ventana * 3, 60)
    rank_vol = desv.rolling(
        ventana_regimen, min_periods=min_periods_regimen
    ).rank(pct=True)

    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["rank_vol"] = rank_vol
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_pctl_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_pctl_max)
    z = ind["z"]
    rank_vol = ind["rank_vol"]

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = z.notna() & rank_vol.notna()
    dislocacion = rank_vol >= vol_pctl_max

    z_vals = z.values
    valid_vals = valid.values
    dislocacion_vals = dislocacion.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if not valid_vals[i]:
            continue

        zi = z_vals[i]

        if posicion == 0:
            if not dislocacion_vals[i]:
                if zi < -entry_z:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > entry_z:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < exit_z or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < exit_z or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto