import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (2.5, 6.0, "float"),
    "max_hold": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, max_hold):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    desv_pct10 = desv.rolling(500, min_periods=ventana).quantile(0.10)
    desv_valida = desv >= desv_pct10

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_pct10"] = desv_pct10
    out["desv_valida"] = desv_valida

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, max_hold):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, max_hold)

    z = ind["z"]
    desv_valida = ind["desv_valida"].fillna(False)

    z_valido = z.notna()

    entradas_largo = (z < -umbral_entrada) & desv_valida & z_valido
    entradas_corto = (z > umbral_entrada) & desv_valida & z_valido

    # Exclusividad estricta en la misma barra (por construcción no pueden
    # coincidir, pero se fuerza explícitamente por seguridad)
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    salidas_por_reversion = (z.abs() < umbral_salida) & z_valido
    salidas_por_ruptura = (z.abs() > umbral_stop) & z_valido

    # Salida por tiempo máximo en posición: se calcula por separado para
    # largo y corto, contando barras desde la última entrada de cada tipo,
    # sin usar información futura (solo estado acumulado hasta la barra actual).
    n = len(z)
    barras_desde_entrada_largo = np.full(n, np.nan)
    barras_desde_entrada_corto = np.full(n, np.nan)

    en_largo = False
    en_corto = False
    contador_largo = 0
    contador_corto = 0

    el = entradas_largo.to_numpy()
    ec = entradas_corto.to_numpy()
    sr = salidas_por_reversion.to_numpy()
    sb = salidas_por_ruptura.to_numpy()

    salida_tiempo_largo = np.zeros(n, dtype=bool)
    salida_tiempo_corto = np.zeros(n, dtype=bool)

    for i in range(n):
        # Actualizar estado de posición larga
        if en_largo:
            contador_largo += 1
            if contador_largo >= max_hold:
                salida_tiempo_largo[i] = True
                en_largo = False
                contador_largo = 0
            elif sr[i] or sb[i]:
                en_largo = False
                contador_largo = 0
        if not en_largo and el[i]:
            en_largo = True
            contador_largo = 0

        # Actualizar estado de posición corta
        if en_corto:
            contador_corto += 1
            if contador_corto >= max_hold:
                salida_tiempo_corto[i] = True
                en_corto = False
                contador_corto = 0
            elif sr[i] or sb[i]:
                en_corto = False
                contador_corto = 0
        if not en_corto and ec[i]:
            en_corto = True
            contador_corto = 0

    salidas_largo = salidas_por_reversion | salidas_por_ruptura | pd.Series(salida_tiempo_largo, index=z.index)
    salidas_corto = salidas_por_reversion | salidas_por_ruptura | pd.Series(salida_tiempo_corto, index=z.index)

    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)
    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto