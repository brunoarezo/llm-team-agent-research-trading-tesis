import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_ancla": (100, 1000, "int"),
    "z_entrada": (2.0, 5.0, "float"),
    "z_salida": (0.2, 1.5, "float"),
    "hold_max": (10, 300, "int"),
}


def indicators(df_a, df_b, n_ancla, z_entrada, z_salida, hold_max):
    # df_a = xtiusd, df_b = xbrusd. Solo barras comunes a ambos instrumentos.
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]

    # Diferencial en niveles (dolares), no ratio: la banda de transporte
    # Cushing-costa del Golfo es un diferencial en dolares.
    d = close_b - close_a

    # Ancla larga: media y desviacion sobre una ventana estructural, no una
    # media movil corta. Sin datos futuros: rolling con min_periods=n_ancla.
    media = d.rolling(window=n_ancla, min_periods=n_ancla).mean()
    desv = d.rolling(window=n_ancla, min_periods=n_ancla).std()

    z = (d - media) / desv

    out = pd.DataFrame(index=common_idx)
    out["d"] = d
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, n_ancla, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, n_ancla, z_entrada, z_salida, hold_max)
    z = ind["z"]
    idx = z.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.values

    # Maquina de estados explicita: garantiza exclusividad entre las cuatro
    # series y permite combinar la condicion de reversion (|z| < z_salida)
    # con la salida por tiempo (hold_max) sin ambiguedad.
    state = 0        # 0 = plano, 1 = largo spread (compra A, vende B), -1 = corto spread
    bars_held = 0

    for i in range(n):
        zi = z_vals[i]
        if not np.isfinite(zi):
            continue

        if state == 0:
            # Spread barato -> largo el spread: comprar xtiusd (A), vender xbrusd (B)
            if zi > z_entrada:
                entries_long.iloc[i] = True
                state = 1
                bars_held = 0
            # Spread caro -> corto el spread: comprar xbrusd (B), vender xtiusd (A)
            elif zi < -z_entrada:
                entries_short.iloc[i] = True
                state = -1
                bars_held = 0

        elif state == 1:
            bars_held += 1
            if abs(zi) < z_salida or bars_held >= hold_max:
                exits_long.iloc[i] = True
                state = 0
                bars_held = 0

        elif state == -1:
            bars_held += 1
            if abs(zi) < z_salida or bars_held >= hold_max:
                exits_short.iloc[i] = True
                state = 0
                bars_held = 0

    return entries_long, exits_long, entries_short, exits_short