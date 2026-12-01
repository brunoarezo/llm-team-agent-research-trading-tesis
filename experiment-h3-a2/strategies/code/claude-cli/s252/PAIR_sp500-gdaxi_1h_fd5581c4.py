import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Prima de reversión del spread sp500-gdaxi por desfase de sesión
#
# Instrumentos: df_a = sp500 (índice A), df_b = gdaxi (índice B)
# Timeframe:    1h
#
# rel = log(close_sp500) - log(close_gdaxi)   -> retorno relativo acumulado
# d   = (rel - media_movil(rel, ventana)) / desviacion(rel, ventana)
#
# d > entry_z  -> el S&P se ha adelantado demasiado al DAX (DAX "barato"
#                 relativo, típico de la ventana de baja liquidez europea):
#                 spread CORTO -> vender A (sp500) / comprar B (gdaxi).
# d < -entry_z -> lo contrario: spread LARGO -> comprar A / vender B.
#
# Cierre: cuando |d| vuelve por debajo de exit_z, o cuando se agotan
# hold_max barras desde la entrada (lo que ocurra primero).
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "ventana": (24, 168, "int"),     # lookback de la media/desv. del spread (1 a 7 días en barras 1h)
    "entry_z": (1.0, 3.0, "float"),  # umbral de dislocación para entrar
    "exit_z": (0.1, 1.5, "float"),   # umbral de reversión para salir
    "hold_max": (6, 120, "int"),     # barras máximas en posición (hasta 5 días)
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    # Alinear ambos instrumentos sobre el índice temporal común, usando solo
    # información pasada (ffill) para cubrir huecos de liquidez sin mirar al futuro.
    idx = df_a.index.intersection(df_b.index).sort_values()

    close_a = df_a["close"].reindex(idx).ffill()
    close_b = df_b["close"].reindex(idx).ffill()

    rel = np.log(close_a) - np.log(close_b)

    media_movil = rel.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = rel.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    d = (rel - media_movil) / desviacion
    d = d.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(
        {
            "rel": rel,
            "media_movil": media_movil,
            "desviacion": desviacion,
            "d": d,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max)
    d = ind["d"].to_numpy()
    idx = ind.index
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    in_long = False
    in_short = False
    bars_in_pos = 0

    # Recorrido secuencial y causal: en cada barra solo se usa d[i], que a su
    # vez solo depende de barras hasta i inclusive (rolling estándar, sin
    # center ni shift negativo). El estado de la posición se simula aquí
    # mismo para poder aplicar la regla de hold_max de forma determinista.
    for i in range(n):
        di = d[i]

        if np.isnan(di):
            continue

        if in_long:
            bars_in_pos += 1
            if abs(di) < exit_z or bars_in_pos >= hold_max:
                salidas_largo[i] = True
                in_long = False
                bars_in_pos = 0
        elif in_short:
            bars_in_pos += 1
            if abs(di) < exit_z or bars_in_pos >= hold_max:
                salidas_corto[i] = True
                in_short = False
                bars_in_pos = 0
        else:
            if di < -entry_z:
                entradas_largo[i] = True
                in_long = True
                bars_in_pos = 0
            elif di > entry_z:
                entradas_corto[i] = True
                in_short = True
                bars_in_pos = 0

    return (
        pd.Series(entradas_largo, index=idx, name="entradas_largo"),
        pd.Series(salidas_largo, index=idx, name="salidas_largo"),
        pd.Series(entradas_corto, index=idx, name="entradas_corto"),
        pd.Series(salidas_corto, index=idx, name="salidas_corto"),
    )