import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_acum": (3, 30, "int"),
    "ventana_z": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (3, 40, "int"),
}


def _log_ret(df):
    return np.log(df["close"]).diff()


def _sesion(index):
    # Etiqueta cada barra con su fecha de sesión (solo barras de sesión regular)
    return pd.Series(index.date, index=index)


def _posicion_en_sesion(index):
    # Número de orden de la barra dentro de su sesión (0 = primera barra)
    dias = pd.Series(index.date, index=index)
    return dias.groupby(dias).cumcount()


def indicators(df_a, df_b, ventana_acum, ventana_z, umbral_z, umbral_salida, hold_max):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    ret_a = _log_ret(a)
    ret_b = _log_ret(b)
    ret_rel = ret_a - ret_b

    d = ret_rel.rolling(window=ventana_acum, min_periods=ventana_acum).sum()

    media = d.rolling(window=ventana_z, min_periods=ventana_z).mean()
    desv = d.rolling(window=ventana_z, min_periods=ventana_z).std()

    z = (d - media) / desv.replace(0, np.nan)

    pos_sesion = _posicion_en_sesion(idx)
    barra_valida = pos_sesion >= 1

    out = pd.DataFrame(index=idx)
    out["ret_rel"] = ret_rel
    out["d"] = d
    out["media_d"] = media
    out["desv_d"] = desv
    out["z"] = z
    out["pos_sesion"] = pos_sesion.values
    out["barra_valida"] = barra_valida.values

    return out


def generate_signals(df_a, df_b, ventana_acum, ventana_z, umbral_z, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana_acum, ventana_z, umbral_z, umbral_salida, hold_max)
    idx = ind.index

    z = ind["z"]
    valida = ind["barra_valida"]
    pos_sesion = ind["pos_sesion"]

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_valido = z.notna() & valida

    entrada_largo_bruta = z_valido & (z <= -umbral_z)
    entrada_corto_bruta = z_valido & (z >= umbral_z)
    salida_generica_bruta = z.notna() & (z.abs() <= umbral_salida)

    en_largo = False
    en_corto = False
    barras_en_pos = 0
    sesion_entrada = None
    dias = pd.Series(idx.date, index=idx)

    for i in range(len(idx)):
        t = idx[i]
        dia_actual = dias.iloc[i]

        if en_largo or en_corto:
            barras_en_pos += 1
            # Determinar si esta barra es la última de la sesión siguiente a la entrada
            fin_por_sesion = False
            if sesion_entrada is not None:
                dias_transcurridos = 0
                if dia_actual != sesion_entrada:
                    # ya estamos en una sesión distinta a la de entrada
                    # comprobar si es la última barra de esa sesión (siguiente barra cambia de día o es la última fila)
                    if i == len(idx) - 1:
                        fin_por_sesion = True
                    else:
                        dia_sig = dias.iloc[i + 1]
                        if dia_sig != dia_actual:
                            fin_por_sesion = True

            salir_generica = bool(salida_generica_bruta.iloc[i])
            salir_por_hold = barras_en_pos >= hold_max

            if en_largo:
                if salir_generica or salir_por_hold or fin_por_sesion:
                    salidas_largo.iloc[i] = True
                    en_largo = False
                    barras_en_pos = 0
                    sesion_entrada = None
            elif en_corto:
                if salir_generica or salir_por_hold or fin_por_sesion:
                    salidas_corto.iloc[i] = True
                    en_corto = False
                    barras_en_pos = 0
                    sesion_entrada = None

        if not en_largo and not en_corto:
            if bool(entrada_largo_bruta.iloc[i]):
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
                sesion_entrada = dia_actual
            elif bool(entrada_corto_bruta.iloc[i]):
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_pos = 0
                sesion_entrada = dia_actual

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto