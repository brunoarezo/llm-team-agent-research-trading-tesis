import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (60, 800, "int"),
    "umbral_z": (1.0, 3.5, "float"),
    "z_salida": (0.05, 1.0, "float"),
    "max_barras": (20, 300, "int"),
    "percentil_min": (5.0, 40.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, z_salida, max_barras, percentil_min):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # Residuo: suma de logs (usdcad + audusd) para cancelar el factor dólar,
    # ya que usdcad cotiza el dólar como base y audusd como cotizada.
    residuo = log_a + log_b

    media = residuo.rolling(ventana, min_periods=ventana).mean()
    desviacion = residuo.rolling(ventana, min_periods=ventana).std(ddof=0)

    z = (residuo - media) / desviacion.replace(0.0, np.nan)

    # Percentil histórico (causal, sin mirar al futuro) de la desviación
    # sobre una ventana de 500 barras, para filtrar regímenes de compresión.
    ventana_percentil = 500
    percentil_desv = desviacion.rolling(ventana_percentil, min_periods=ventana_percentil).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )

    df = pd.DataFrame(index=df_a.index)
    df["log_a"] = log_a
    df["log_b"] = log_b
    df["residuo"] = residuo
    df["media"] = media
    df["desviacion"] = desviacion
    df["z"] = z
    df["percentil_desv"] = percentil_desv

    return df


def generate_signals(df_a, df_b, ventana, umbral_z, z_salida, max_barras, percentil_min):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_salida, max_barras, percentil_min)

    z = ind["z"]
    percentil_desv = ind["percentil_desv"]

    valido = z.notna() & percentil_desv.notna()
    regimen_ok = percentil_desv > percentil_min

    n = len(df_a.index)
    entradas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    valido_vals = valido.values
    regimen_vals = regimen_ok.values

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        es_valido = bool(valido_vals[i])
        ok_regimen = bool(regimen_vals[i]) if es_valido else False

        if posicion == 0:
            if es_valido and ok_regimen:
                if zi < -umbral_z:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_posicion = 0
                elif zi > umbral_z:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir_por_tiempo = barras_en_posicion >= max_barras
            salir_por_z = False

            if es_valido:
                if posicion == 1 and zi >= -z_salida:
                    salir_por_z = True
                elif posicion == -1 and zi <= z_salida:
                    salir_por_z = True

            if salir_por_z or salir_por_tiempo:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto