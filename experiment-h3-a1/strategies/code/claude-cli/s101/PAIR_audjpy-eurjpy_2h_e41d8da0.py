import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (15, 150, "int"),
    "entry_z": (1.0, 3.5, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (5, 80, "int"),
}


def _spread_stats(df_a, df_b, ventana):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    zscore = (spread - media) / desv

    ventana_vol = ventana * 4
    desv_mediana = desv.rolling(window=ventana_vol, min_periods=ventana_vol).median()
    vol_ok = desv > desv_mediana

    out = pd.DataFrame(index=idx)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    out["desv_mediana"] = desv_mediana
    out["vol_ok"] = vol_ok.fillna(False)
    return out


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    return _spread_stats(df_a, df_b, ventana)


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    stats = _spread_stats(df_a, df_b, ventana)
    idx = stats.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = stats["zscore"].values
    vol_ok_vals = stats["vol_ok"].values

    for i in range(len(idx)):
        z = z_vals[i]
        vol_ok = vol_ok_vals[i]

        if np.isnan(z):
            continue

        if posicion == 0:
            if vol_ok and z < -entry_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif vol_ok and z > entry_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            if posicion == 1:
                if abs(z) < exit_z or barras_en_pos >= hold_max:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0
            elif posicion == -1:
                if abs(z) < exit_z or barras_en_pos >= hold_max:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto