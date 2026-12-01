import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_stop": (2.5, 5.0, "float"),
    "n_confirm": (2, 8, "int"),
    "h_barras": (10, 100, "int"),
}


def indicators(df_a, df_b, ventana, z_in, z_stop, n_confirm, h_barras):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    std = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / std

    # Variación absoluta del spread en las últimas n_confirm barras
    var_reciente = (spread - spread.shift(n_confirm)).abs()
    # Mayor magnitud de variación de las últimas n_confirm barras dentro de una
    # ventana móvil de n_confirm barras (confirma movimiento brusco, no deriva lenta)
    max_var_ventana = var_reciente.rolling(window=n_confirm, min_periods=n_confirm).max()
    es_movimiento_brusco = var_reciente >= max_var_ventana

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["std"] = std
    out["z"] = z
    out["var_reciente"] = var_reciente
    out["max_var_ventana"] = max_var_ventana
    out["es_movimiento_brusco"] = es_movimiento_brusco
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_stop, n_confirm, h_barras):
    ind = indicators(df_a, df_b, ventana, z_in, z_stop, n_confirm, h_barras)
    z = ind["z"]
    brusco = ind["es_movimiento_brusco"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    brusco_vals = brusco.to_numpy()
    valid = ~np.isnan(z_vals)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        if not valid[i]:
            continue

        zi = z_vals[i]
        bi = bool(brusco_vals[i])

        if en_largo:
            barras_en_pos += 1
            # salida por reversión a la media, por tiempo o por seguir ampliándose (stop)
            if zi >= 0 or barras_en_pos >= h_barras or zi <= -z_stop:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if zi <= 0 or barras_en_pos >= h_barras or zi >= z_stop:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            # Entrada largo: spread barato + movimiento brusco reciente
            if zi < -z_in and bi:
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            # Entrada corto: spread caro + movimiento brusco reciente
            elif zi > z_in and bi:
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto