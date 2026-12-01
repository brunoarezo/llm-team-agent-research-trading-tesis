import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (2.5, 5.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _spread_z(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv
    return spread, media, desv, z


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    spread, media, desv, z = _spread_z(df_a, df_b, ventana)

    # Marca de barra de sesión (no la primera barra del día -> evita el gap de apertura)
    fecha = pd.Series(df_a.index.date, index=df_a.index)
    es_primera_barra_sesion = fecha != fecha.shift(1)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["es_primera_barra_sesion"] = es_primera_barra_sesion
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max)
    z = ind["z"]
    valido = z.notna()
    no_apertura = ~ind["es_primera_barra_sesion"]

    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    z_vals = z.values
    valido_vals = valido.values
    no_apertura_vals = no_apertura.values
    idx = df_a.index

    for i in range(len(idx)):
        zi = z_vals[i]
        es_valido = valido_vals[i]
        puede_entrar = es_valido and no_apertura_vals[i]

        salir_largo = False
        salir_corto = False

        if en_largo:
            barras_en_pos += 1
            if not es_valido:
                salir_largo = True
            elif abs(zi) < umbral_salida:
                salir_largo = True
            elif zi <= -umbral_stop:
                salir_largo = True
            elif barras_en_pos >= hold_max:
                salir_largo = True

        if en_corto:
            barras_en_pos += 1
            if not es_valido:
                salir_corto = True
            elif abs(zi) < umbral_salida:
                salir_corto = True
            elif zi >= umbral_stop:
                salir_corto = True
            elif barras_en_pos >= hold_max:
                salir_corto = True

        if salir_largo:
            salidas_largo.iloc[i] = True
            en_largo = False
            barras_en_pos = 0

        if salir_corto:
            salidas_corto.iloc[i] = True
            en_corto = False
            barras_en_pos = 0

        if not en_largo and not en_corto and puede_entrar:
            if zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto