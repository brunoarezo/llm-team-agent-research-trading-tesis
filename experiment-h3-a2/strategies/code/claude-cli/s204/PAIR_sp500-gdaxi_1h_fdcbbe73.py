import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Prima de reversión del spread SP500-DAX en 1h
# Solo se consideran ENTRADAS cerrables durante el solapamiento horario
# Fráncfort/Nueva York (14:00-18:00 CET) y solo cuando el residuo del spread
# está en fase de compresión de varianza (mean-reverting real, no ruido).
# Las SALIDAS no están restringidas por horario ni por compresión.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "ventana": (60, 300, "int"),        # ventana de media/desv del spread (z-score)
    "z_entrada": (1.0, 3.0, "float"),   # umbral de entrada por dislocación
    "z_salida": (0.1, 1.0, "float"),    # umbral de reversión para cerrar
    "hold_max": (4, 30, "int"),         # barras máximas en posición
    "z_estructural": (2.5, 5.0, "float"),  # |z| por encima del cual se asume ruptura estructural
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max, z_estructural):
    idx = df_a.index

    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    # Filtro de residuo cerrable: compresión de la volatilidad de corto plazo
    # del propio spread frente a su nivel reciente (ventanas fijas 24/120,
    # no son parámetros libres porque definen la propia noción de "compresión").
    desv_corta = spread.rolling(window=24, min_periods=24).std()
    desv_corta_media = desv_corta.rolling(window=120, min_periods=120).mean()
    compresion = desv_corta < desv_corta_media

    # Filtro horario amplio: solapamiento de mercados (14:00-18:00, hora de la barra)
    hora = pd.Series(idx.hour, index=idx)
    solapamiento = (hora >= 14) & (hora < 18)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "z": z,
            "desv_corta": desv_corta,
            "desv_corta_media": desv_corta_media,
            "compresion": compresion.astype(bool),
            "solapamiento": solapamiento.astype(bool),
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max, z_estructural):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max, z_estructural)

    z = ind["z"].to_numpy()
    filtro_entrada = (ind["compresion"] & ind["solapamiento"]).to_numpy()

    n = len(ind)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    # Condiciones crudas de entrada (spread barato / spread caro), solo
    # válidas dentro del solapamiento y con residuo comprimido.
    entrada_larga_cruda = (z < -z_entrada) & filtro_entrada
    entrada_corta_cruda = (z > z_entrada) & filtro_entrada

    # Simulación secuencial (sin usar información futura) para poder aplicar
    # la salida por tiempo máximo en posición (hold_max), que es intrínsecamente
    # dependiente de cuándo se abrió la posición.
    position = 0          # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_position = 0

    for i in range(n):
        zi = z[i]
        zi_valida = not np.isnan(zi)

        if position == 0:
            if entrada_larga_cruda[i]:
                entradas_largo[i] = True
                position = 1
                bars_in_position = 0
            elif entrada_corta_cruda[i]:
                entradas_corto[i] = True
                position = -1
                bars_in_position = 0
        else:
            bars_in_position += 1
            salida_por_reversion = zi_valida and (abs(zi) < z_salida)
            salida_por_ruptura = zi_valida and (abs(zi) > z_estructural)
            salida_por_tiempo = bars_in_position >= hold_max
            debe_salir = salida_por_reversion or salida_por_ruptura or salida_por_tiempo

            if debe_salir:
                if position == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                position = 0
                bars_in_position = 0

    entradas_largo = pd.Series(entradas_largo, index=ind.index)
    salidas_largo = pd.Series(salidas_largo, index=ind.index)
    entradas_corto = pd.Series(entradas_corto, index=ind.index)
    salidas_corto = pd.Series(salidas_corto, index=ind.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto