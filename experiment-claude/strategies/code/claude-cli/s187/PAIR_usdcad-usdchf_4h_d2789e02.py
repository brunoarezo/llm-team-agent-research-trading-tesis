import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.5, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, z_win, z_entrada, z_salida, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=z_win, min_periods=z_win).mean()
    desv = spread.rolling(window=z_win, min_periods=z_win).std()
    z = (spread - media) / desv

    desv_mediana = desv.rolling(window=z_win, min_periods=z_win).median()
    filtro_vol = desv > desv_mediana

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "z": z,
            "desv_mediana": desv_mediana,
            "filtro_vol": filtro_vol,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, z_win, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, z_win, z_entrada, z_salida, hold_max)
    z = ind["z"]
    filtro_vol = ind["filtro_vol"]

    idx = ind.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    filtro_vals = filtro_vol.to_numpy()

    posicion = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(len(idx)):
        zi = z_vals[i]
        fi = bool(filtro_vals[i])
        zi_valido = not np.isnan(zi)

        if posicion == 0:
            if zi_valido and fi:
                if zi < -z_entrada:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > z_entrada:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = (zi_valido and abs(zi) < z_salida) or (barras_en_pos >= hold_max)

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto