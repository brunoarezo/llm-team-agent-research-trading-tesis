import numpy as np
import pandas as pd

# La estrategia opera sobre el spread "sintético" eurgbp implícito en dos
# pares que comparten el dólar (eurusd = A, gbpusd = B). Se mide el retorno
# acumulado de cada pata en una ventana corta (k barras) para capturar el
# desfase de microestructura (una pata reacciona antes que la otra al mismo
# flujo de dólar) y se normaliza esa diferencia con un z-score sobre una
# ventana más larga (ventana) para saber cuándo la dislocación es extrema.

PARAM_SPACE = {
    "ventana": (20, 200, "int"),    # ventana para media/desviación del spread de retornos
    "k": (5, 60, "int"),            # barras de retorno acumulado por pata (retardo a explotar)
    "umbral_z": (1.0, 3.0, "float"),  # umbral de entrada en desviaciones estándar
    "hold_max": (5, 100, "int"),    # barras máximas en posición antes de forzar salida
}


def indicators(df_a, df_b, ventana, k, umbral_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # Retorno acumulado de cada pata sobre las últimas k barras cerradas.
    re = log_a - log_a.shift(k)
    rg = log_b - log_b.shift(k)

    d = re - rg
    media = d.rolling(window=ventana, min_periods=ventana).mean()
    sigma = d.rolling(window=ventana, min_periods=ventana).std()

    z = (d - media) / sigma
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(
        {
            "re": re,
            "rg": rg,
            "d": d,
            "media_d": media,
            "sigma_d": sigma,
            "z": z,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, k, umbral_z, hold_max):
    ind = indicators(df_a, df_b, ventana, k, umbral_z, hold_max)
    z = ind["z"]

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0
    prev_z = np.nan

    z_values = z.values

    for i in range(n):
        zi = z_values[i]

        if np.isnan(zi):
            prev_z = zi
            continue

        if position == 0:
            if zi < -umbral_z:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > umbral_z:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            salir = False

            if position == 1:
                # salida cuando el z cruza cero hacia arriba (spread ya no está barato)
                if not np.isnan(prev_z) and prev_z < 0 and zi >= 0:
                    salir = True
                if bars_in_pos >= hold_max:
                    salir = True
                if salir:
                    salidas_largo.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
            else:  # position == -1
                # salida cuando el z cruza cero hacia abajo (spread ya no está caro)
                if not np.isnan(prev_z) and prev_z > 0 and zi <= 0:
                    salir = True
                if bars_in_pos >= hold_max:
                    salir = True
                if salir:
                    salidas_corto.iloc[i] = True
                    position = 0
                    bars_in_pos = 0

        prev_z = zi

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto