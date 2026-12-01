import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ma": (100, 500, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.5, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, n_ma, z_entrada, z_salida, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    # Spread en log del cruce implícito audusd/nzdusd (log-audnzd)
    spread = np.log(close_a) - np.log(close_b)

    # Media y desviacion de largo plazo, calculadas solo con datos pasados
    # y la barra actual (sin centrar, sin fugas de informacion futura)
    media = spread.rolling(window=n_ma, min_periods=n_ma).mean()
    desv = spread.rolling(window=n_ma, min_periods=n_ma).std()

    z = (spread - media) / desv
    z_prev = z.shift(1)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["z_prev"] = z_prev
    return out


def generate_signals(df_a, df_b, n_ma, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, n_ma, z_entrada, z_salida, hold_max)

    z_vals = ind["z"].values
    zp_vals = ind["z_prev"].values
    n = len(ind)

    entradas_largo = pd.Series(False, index=ind.index)
    salidas_largo = pd.Series(False, index=ind.index)
    entradas_corto = pd.Series(False, index=ind.index)
    salidas_corto = pd.Series(False, index=ind.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        zpi = zp_vals[i]

        if np.isnan(zi) or np.isnan(zpi):
            continue

        if posicion == 0:
            # Spread barato: por debajo de la banda y la dislocacion ya
            # dejo de ampliarse (z subio respecto de la barra previa)
            entra_largo = (zi <= -z_entrada) and (zi > zpi)
            # Simetrico: spread caro y la dislocacion ya dejo de ampliarse
            entra_corto = (zi >= z_entrada) and (zi < zpi)

            if entra_largo and not entra_corto:
                entradas_largo.iat[i] = True
                posicion = 1
                barras_en_pos = 0
            elif entra_corto and not entra_largo:
                entradas_corto.iat[i] = True
                posicion = -1
                barras_en_pos = 0

        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) <= z_salida or barras_en_pos >= hold_max:
                salidas_largo.iat[i] = True
                posicion = 0
                barras_en_pos = 0

        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) <= z_salida or barras_en_pos >= hold_max:
                salidas_corto.iat[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto