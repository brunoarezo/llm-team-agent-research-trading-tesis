import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "vol_pct": (30.0, 90.0, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, vol_pct, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    zscore = (log_ratio - media) / desv.replace(0, np.nan)

    vol_rank = desv.rolling(window=500, min_periods=ventana).rank(pct=True) * 100.0

    out = pd.DataFrame(index=log_ratio.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    out["vol_rank"] = vol_rank

    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, vol_pct, hold_max):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, vol_pct, hold_max)
    zscore = ind["zscore"]
    vol_rank = ind["vol_rank"]

    n = len(zscore)
    entradas_largo = pd.Series(False, index=zscore.index)
    salidas_largo = pd.Series(False, index=zscore.index)
    entradas_corto = pd.Series(False, index=zscore.index)
    salidas_corto = pd.Series(False, index=zscore.index)

    regimen_estable = vol_rank < vol_pct

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = zscore.to_numpy()
    estable_vals = regimen_estable.to_numpy()

    for i in range(n):
        z = z_vals[i]
        estable = estable_vals[i]

        if np.isnan(z):
            continue

        if posicion == 0:
            if estable and z < -z_in:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif estable and z > z_in:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            if posicion == 1:
                if z >= -z_out or barras_en_pos >= hold_max:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0
            elif posicion == -1:
                if z <= z_out or barras_en_pos >= hold_max:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto