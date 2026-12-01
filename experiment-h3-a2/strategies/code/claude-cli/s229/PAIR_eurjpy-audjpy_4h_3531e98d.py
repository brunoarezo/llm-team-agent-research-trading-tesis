import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 100, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, z_entry, z_exit, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desviacion

    vol_mediana = desviacion.rolling(window=200, min_periods=200).median()
    vol_expandida = desviacion > vol_mediana

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["vol_mediana"] = vol_mediana
    out["vol_expandida"] = vol_expandida

    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entry, z_exit, hold_max)
    z = ind["z"]
    vol_expandida = ind["vol_expandida"].fillna(False)

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    vol_ok = vol_expandida.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        valido = not np.isnan(zi)
        ok_vol = bool(vol_ok[i])

        if posicion == 0:
            if valido and ok_vol:
                if zi < -z_entry:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > z_entry:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if (valido and abs(zi) < z_exit) or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if (valido and abs(zi) < z_exit) or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto