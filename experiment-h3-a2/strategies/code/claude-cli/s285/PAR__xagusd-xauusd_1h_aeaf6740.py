import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (60, 200, "int"),
    "z_in": (1.2, 3.0, "float"),
    "z_out": (0.2, 1.2, "float"),
    "z_stop": (2.5, 5.0, "float"),
    "ventana_amplitud": (500, 1500, "int"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, z_stop, ventana_amplitud):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) - np.log(close_b)

    media = s.rolling(ventana, min_periods=ventana).mean()
    desv = s.rolling(ventana, min_periods=ventana).std()
    z = (s - media) / desv

    desv_mediana_larga = desv.rolling(
        ventana_amplitud, min_periods=ventana_amplitud
    ).median()
    amplitud_ok = desv > desv_mediana_larga

    idx = s.index
    hora_utc = pd.Series(idx.hour, index=idx)
    en_sesion = (hora_utc >= 12) & (hora_utc < 20)

    out = pd.DataFrame(index=idx)
    out["s"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana_larga"] = desv_mediana_larga
    out["amplitud_ok"] = amplitud_ok
    out["en_sesion"] = en_sesion
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, z_stop, ventana_amplitud):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, z_stop, ventana_amplitud)
    z = ind["z"]
    amplitud_ok = ind["amplitud_ok"]
    en_sesion = ind["en_sesion"]

    valido = z.notna() & amplitud_ok.notna()

    barato = valido & en_sesion & amplitud_ok & (z <= -z_in)
    caro = valido & en_sesion & amplitud_ok & (z >= z_in)

    salida_por_reversion_larga = valido & (z >= -z_out)
    salida_por_reversion_corta = valido & (z <= z_out)

    salida_por_stop_larga = valido & (z <= -z_stop)
    salida_por_stop_corta = valido & (z >= z_stop)

    entradas_largo = barato & ~caro
    entradas_corto = caro & ~barato

    salidas_largo = (salida_por_reversion_larga | salida_por_stop_larga).fillna(False)
    salidas_corto = (salida_por_reversion_corta | salida_por_stop_corta).fillna(False)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    # Garantizar exclusividad estricta entre las cuatro señales en la misma barra
    salidas_largo = salidas_largo & ~entradas_largo
    salidas_corto = salidas_corto & ~entradas_corto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto