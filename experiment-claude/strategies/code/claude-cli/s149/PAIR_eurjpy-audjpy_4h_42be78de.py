import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 80, "int"),
    "amp_min": (0.002, 0.02, "float"),
}


def indicators(df_a, df_b, ventana, z_entry, z_exit, hold_max, amp_min):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].loc[idx]
    close_b = df_b["close"].loc[idx]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std(ddof=0)
    desv_valida = desv.where(desv > 0)
    z = (spread - media) / desv_valida

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "z": z,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, hold_max, amp_min):
    ind = indicators(df_a, df_b, ventana, z_entry, z_exit, hold_max, amp_min)
    z_vals = ind["z"].values
    desv_vals = ind["desv"].values
    n = len(ind)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        di = desv_vals[i]
        valido = not (np.isnan(zi) or np.isnan(di))

        if posicion == 0:
            if valido and di >= amp_min:
                if zi <= -z_entry:
                    entradas_largo[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi >= z_entry:
                    entradas_corto[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            agotado = barras_en_pos >= hold_max
            revertido = valido and abs(zi) <= z_exit
            if revertido or agotado or not valido:
                if posicion == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=ind.index)
    salidas_largo = pd.Series(salidas_largo, index=ind.index)
    entradas_corto = pd.Series(entradas_corto, index=ind.index)
    salidas_corto = pd.Series(salidas_corto, index=ind.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto