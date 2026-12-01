import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana_larga": (60, 240, "int"),
    "ventana_corta": (10, 40, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "min_disp": (0.5, 1.5, "float"),
    "hold_max": (20, 60, "int"),
}


def indicators(df_a, df_b, ventana_larga, ventana_corta, umbral_z, min_disp, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    # Spread en niveles (no ratio): coste de transporte / capacidad de export.
    spread = close_a - close_b

    # Ancla estructural: media móvil larga del spread (nivel lento, "físico").
    mean_larga = spread.rolling(window=ventana_larga, min_periods=ventana_larga).mean()

    # Volatilidad de ventana corta del propio spread, usada para normalizar.
    std_corta = spread.rolling(window=ventana_corta, min_periods=ventana_corta).std()

    z = (spread - mean_larga) / std_corta

    # Mediana histórica (ventana larga) de la dispersión corta, para exigir
    # que el residuo tenga amplitud suficiente sobre el coste de las patas.
    disp_median = std_corta.rolling(window=ventana_larga, min_periods=ventana_larga).median()
    disp_ok = std_corta >= (min_disp * disp_median)

    out = pd.DataFrame(
        {
            "spread": spread,
            "mean_larga": mean_larga,
            "std_corta": std_corta,
            "z": z,
            "disp_median": disp_median,
            "disp_ok": disp_ok,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana_larga, ventana_corta, umbral_z, min_disp, hold_max):
    ind = indicators(df_a, df_b, ventana_larga, ventana_corta, umbral_z, min_disp, hold_max)

    z_vals = ind["z"].to_numpy()
    disp_vals = ind["disp_ok"].fillna(False).to_numpy()
    n = len(z_vals)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    state = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_held = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if state == 1:
            bars_held += 1
            # Salida: el z-score cruza cero (reversión) o se agota hold_max.
            if zi >= 0.0 or bars_held >= hold_max:
                exits_long[i] = True
                state = 0
                bars_held = 0
        elif state == -1:
            bars_held += 1
            if zi <= 0.0 or bars_held >= hold_max:
                exits_short[i] = True
                state = 0
                bars_held = 0
        else:
            if disp_vals[i] and zi <= -umbral_z:
                # Spread barato: comprar xbrusd, vender xtiusd.
                entries_long[i] = True
                state = 1
                bars_held = 0
            elif disp_vals[i] and zi >= umbral_z:
                # Spread caro: posición inversa.
                entries_short[i] = True
                state = -1
                bars_held = 0

    idx = ind.index
    entradas_largo = pd.Series(entries_long, index=idx)
    salidas_largo = pd.Series(exits_long, index=idx)
    entradas_corto = pd.Series(entries_short, index=idx)
    salidas_corto = pd.Series(exits_short, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto