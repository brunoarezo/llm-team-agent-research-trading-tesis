import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 0.9, "float"),
    "z_stop": (3.5, 6.0, "float"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, z_stop):
    # df_a = usdcad, df_b = usdchf. Cociente y su banda de desviacion.
    ratio = df_a["close"] / df_b["close"]
    media = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (ratio - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)
    z_prev = z.shift(1)

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["z_prev"] = z_prev
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, z_stop):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, z_stop)
    z = ind["z"]
    z_prev = ind["z_prev"]

    # Zonas de entrada: spread barato (z muy negativo) o caro (z muy positivo),
    # confirmadas solo cuando el z ya no se aleja mas del cero (cruce hacia dentro).
    zona_barata = z < -z_in
    zona_cara = z > z_in
    ya_no_empeora_abajo = z >= z_prev
    ya_no_empeora_arriba = z <= z_prev

    # Condiciones de salida (independientes del lado, se usan tambien para
    # excluir la entrada correspondiente si coinciden en la misma barra).
    salida_larga_reversion = z > -z_out
    salida_larga_stop = z < -z_stop
    salidas_largo = salida_larga_reversion | salida_larga_stop

    salida_corta_reversion = z < z_out
    salida_corta_stop = z > z_stop
    salidas_corto = salida_corta_reversion | salida_corta_stop

    entradas_largo = zona_barata & ya_no_empeora_abajo & (~salidas_largo)
    entradas_corto = zona_cara & ya_no_empeora_arriba & (~salidas_corto)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto