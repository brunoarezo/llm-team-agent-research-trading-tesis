import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_beta": (20, 200, "int"),
    "n_z": (10, 100, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "hold_max": (3, 40, "int"),
    "hora_inicio_solape": (8, 16, "int"),
}


def _ventana_solape(index, hora_inicio_solape):
    # 4 barras de 2h a partir de hora_inicio_solape (ancho fijo de 8h == 4 barras).
    horas = index.hour
    ancho = 8  # 4 barras de 2h
    fin = (hora_inicio_solape + ancho) % 24
    if fin > hora_inicio_solape:
        return (horas >= hora_inicio_solape) & (horas < fin)
    else:
        return (horas >= hora_inicio_solape) | (horas < fin)


def _residuo_z(df_a, df_b, n_beta, n_z):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    ret_a = log_a.diff()
    ret_b = log_b.diff()

    # Beta rodante de los retornos de b sobre los de a (cov/var), solo con barras
    # cerradas anteriores a la actual: se usan ret_a y ret_b ya desplazados de forma
    # natural por diff(), y rolling termina en la barra actual (que ya está cerrada
    # en el momento de decidir la entrada de la SIGUIENTE barra en generate_signals).
    cov = ret_a.rolling(n_beta).cov(ret_b)
    var_b = ret_b.rolling(n_beta).var()
    beta = cov / var_b.replace(0.0, np.nan)

    residuo = log_a - beta * log_b

    media = residuo.rolling(n_z).mean()
    desv = residuo.rolling(n_z).std()
    z = (residuo - media) / desv.replace(0.0, np.nan)

    out = pd.DataFrame({
        "log_a": log_a,
        "log_b": log_b,
        "beta": beta,
        "residuo": residuo,
        "media_residuo": media,
        "desv_residuo": desv,
        "z": z,
    }, index=idx)
    return out


def indicators(df_a, df_b, n_beta, n_z, z_entrada, hold_max, hora_inicio_solape):
    out = _residuo_z(df_a, df_b, n_beta, n_z)
    en_solape = _ventana_solape(out.index, hora_inicio_solape)
    out["en_solape"] = en_solape
    out["z_entrada"] = z_entrada
    out["hold_max"] = hold_max
    return out


def generate_signals(df_a, df_b, n_beta, n_z, z_entrada, hold_max, hora_inicio_solape):
    ind = indicators(df_a, df_b, n_beta, n_z, z_entrada, hold_max, hora_inicio_solape)
    idx = ind.index

    z_prev = ind["z"].shift(1)
    en_solape_prev = ind["en_solape"].shift(1).fillna(False).astype(bool)
    z_valido = z_prev.notna()

    z_stop = 2.0 * z_entrada

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    en_posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z_prev.values
    solape_vals = en_solape_prev.values
    valido_vals = z_valido.values

    for i in range(len(idx)):
        z_i = z_vals[i]
        valido_i = valido_vals[i]
        solape_i = solape_vals[i]

        if en_posicion == 0:
            if valido_i and solape_i:
                if z_i < -z_entrada:
                    entradas_largo.iloc[i] = True
                    en_posicion = 1
                    barras_en_posicion = 0
                elif z_i > z_entrada:
                    entradas_corto.iloc[i] = True
                    en_posicion = -1
                    barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir = False
            if valido_i:
                if en_posicion == 1 and z_i >= 0:
                    salir = True
                elif en_posicion == -1 and z_i <= 0:
                    salir = True
                elif abs(z_i) >= z_stop:
                    salir = True
            if not salir and barras_en_posicion >= hold_max:
                salir = True

            if salir:
                if en_posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                en_posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto