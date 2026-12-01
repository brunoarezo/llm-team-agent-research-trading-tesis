import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_larga": (60, 400, "int"),
    "ventana_corta": (5, 40, "int"),
    "z_ent": (1.2, 3.0, "float"),
    "z_sal": (0.1, 1.2, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana_larga, ventana_corta, z_ent, z_sal, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx]
    close_b = close_b.loc[idx]

    log_spread = np.log(close_a) - np.log(close_b)

    media_larga = log_spread.rolling(window=ventana_larga, min_periods=ventana_larga).mean()
    desv_corta = log_spread.rolling(window=ventana_corta, min_periods=ventana_corta).std()

    zscore = (log_spread - media_larga) / desv_corta

    out = pd.DataFrame(index=idx)
    out["log_spread"] = log_spread
    out["media_larga"] = media_larga
    out["desv_corta"] = desv_corta
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, ventana_larga, ventana_corta, z_ent, z_sal, hold_max):
    ind = indicators(df_a, df_b, ventana_larga, ventana_corta, z_ent, z_sal, hold_max)
    z = ind["zscore"]
    n = len(z)

    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_posicion = barras_en_posicion + 1 if posicion != 0 else 0
            continue

        if posicion == 0:
            if zi < -z_ent:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > z_ent:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if zi > -z_sal or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if zi < z_sal or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto