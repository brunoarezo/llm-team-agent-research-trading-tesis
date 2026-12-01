import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, z_entry, z_exit, hold_max):
    close_a = df_a["close"].astype(float).copy()
    close_b = df_b["close"].astype(float).copy()

    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx].copy()
    close_b = close_b.loc[idx].copy()

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = (log_a - log_b).copy()
    spread.name = "spread"

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (spread - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["z_prev"] = z.shift(1)

    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entry, z_exit, hold_max)
    idx = ind.index

    z = ind["z"]
    z_prev = ind["z_prev"]

    valido = z.notna() & z_prev.notna()

    # Condiciones crudas de entrada según la idea:
    # spread barato -> largo: z < -z_entry y z dejó de ampliarse (z > z_prev)
    raw_entry_long = valido & (z < -z_entry) & (z > z_prev)
    # spread caro -> corto: z > z_entry y z dejó de ampliarse (z < z_prev)
    raw_entry_short = valido & (z > z_entry) & (z < z_prev)

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy(copy=True)
    entry_long_vals = raw_entry_long.to_numpy(copy=True)
    entry_short_vals = raw_entry_short.to_numpy(copy=True)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        z_es_valido = not np.isnan(zi)

        if posicion == 0:
            if entry_long_vals[i]:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif entry_short_vals[i]:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            salir_por_reversion = z_es_valido and abs(zi) < z_exit
            salir_por_tiempo = barras_en_pos >= hold_max
            if salir_por_reversion or salir_por_tiempo:
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir_por_reversion = z_es_valido and abs(zi) < z_exit
            salir_por_tiempo = barras_en_pos >= hold_max
            if salir_por_reversion or salir_por_tiempo:
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto