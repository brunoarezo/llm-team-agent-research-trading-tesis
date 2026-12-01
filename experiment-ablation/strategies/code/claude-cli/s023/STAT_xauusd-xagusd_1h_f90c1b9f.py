import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "ventana": (20, 250, "int"),
    "umbral_entrada_z": (1.0, 3.0, "float"),
    "umbral_salida_z": (0.1, 1.0, "float"),
    "max_barras": (10, 120, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada_z, umbral_salida_z, max_barras):
    """
    df_a = xauusd (oro), df_b = xagusd (plata)
    Devuelve el log-spread, su media móvil, su desviación móvil y el z-score,
    calculados únicamente con información hasta la barra actual (rolling
    causal, sin center=True ni shift negativo).
    """
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desviacion
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media_spread": media,
            "desviacion_spread": desviacion,
            "z": z,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada_z, umbral_salida_z, max_barras):
    """
    Señales sobre el SPREAD (largo = largo oro / corto plata):
      entrada_largo  -> z < -umbral_entrada_z   (spread barato)
      entrada_corto  -> z >  umbral_entrada_z   (spread caro)
      salida         -> |z| < umbral_salida_z  O  max_barras en posición
    Simulación causal barra a barra: en cada instante se conoce únicamente
    z en la barra actual y anteriores, nunca información futura.
    """
    ind = indicators(df_a, df_b, ventana, umbral_entrada_z, umbral_salida_z, max_barras)
    z = ind["z"]
    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_bar = None

    z_vals = z.values

    for i in range(n):
        zi = z_vals[i]
        if math.isnan(zi):
            continue

        if position == 0:
            if zi < -umbral_entrada_z:
                entradas_largo.iloc[i] = True
                position = 1
                entry_bar = i
            elif zi > umbral_entrada_z:
                entradas_corto.iloc[i] = True
                position = -1
                entry_bar = i
        else:
            bars_held = i - entry_bar
            debe_salir = (abs(zi) < umbral_salida_z) or (bars_held >= max_barras)
            if debe_salir:
                if position == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                position = 0
                entry_bar = None

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto