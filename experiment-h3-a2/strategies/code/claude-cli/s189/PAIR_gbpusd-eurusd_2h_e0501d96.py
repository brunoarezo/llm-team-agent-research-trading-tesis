import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (50, 220, "int"),        # barras para media/desv del spread log(gbpusd/eurusd)
    "z_entrada": (1.0, 2.6, "float"),   # umbral de z-score para abrir el spread
    "z_salida": (0.1, 0.7, "float"),    # umbral de z-score (cruce de media) para cerrar
    "hold_max": (20, 100, "float"),     # barras máximas en posición antes de forzar salida
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    """
    df_a = gbpusd, df_b = eurusd.
    Calcula el spread s_t = log(close_gbpusd) - log(close_eurusd),
    su media y desviación móviles (solo con barras pasadas y la actual)
    y el z-score resultante. z_entrada, z_salida y hold_max no participan
    en el cálculo del indicador continuo (solo en las reglas de entrada/
    salida), pero se declaran para respetar el contrato de firma.
    """
    ventana = int(ventana)

    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (spread - media) / desv

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "z": z,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    """
    Señales sobre el SPREAD (largo = comprar gbpusd / vender eurusd).

    Entrada largo spread:  z < -z_entrada  (spread barato)
    Entrada corto spread:  z >  z_entrada  (spread caro)
    Salida (cualquiera):   |z| < z_salida  (cruce hacia la media)
                           o han pasado hold_max barras desde la entrada.

    Se implementa como una máquina de estados que recorre las barras en
    orden cronológico usando únicamente z_t (que a su vez solo usa datos
    hasta t): en cada barra solo se evalúa apertura si está plano, o
    cierre si está en posición, nunca ambas cosas en la misma barra, con
    lo que las cuatro series resultan mutuamente excluyentes por
    construcción.
    """
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max)
    z = ind["z"]

    n = len(z)
    idx = z.index

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    hold_max_bars = int(round(hold_max))

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            # sin datos suficientes todavia (calentamiento de la ventana):
            # no se puede decidir nada con esta barra.
            continue

        if position == 0:
            if zi < -z_entrada:
                entradas_largo[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_entrada:
                entradas_corto[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            salida_por_media = abs(zi) < z_salida
            salida_por_tiempo = bars_in_pos >= hold_max_bars

            if position == 1 and (salida_por_media or salida_por_tiempo):
                salidas_largo[i] = True
                position = 0
                bars_in_pos = 0
            elif position == -1 and (salida_por_media or salida_por_tiempo):
                salidas_corto[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto