import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.5, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    # Spread de log-precios entre las dos energías (Brent - WTI en escala log)
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=1)
    desv_segura = desv.mask(desv == 0, np.nan)
    z = (spread - media) / desv_segura

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max)
    z = ind["z"]
    z_prev = z.shift(1)

    # Cruce hacia abajo del umbral negativo -> spread "barato", largo el spread
    cruce_abajo = (z < -z_entrada) & (z_prev >= -z_entrada)
    # Cruce hacia arriba del umbral positivo -> spread "caro", corto el spread
    cruce_arriba = (z > z_entrada) & (z_prev <= z_entrada)

    entrada_largo_trigger = cruce_abajo.fillna(False).to_numpy(copy=True)
    entrada_corto_trigger = cruce_arriba.fillna(False).to_numpy(copy=True)
    z_vals = z.to_numpy(copy=True)

    n = len(z_vals)
    entradas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    state = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_idx = -1

    for i in range(n):
        prev_state = state
        zi = z_vals[i]

        if prev_state == 1:
            hold_excedido = (i - entry_idx) >= hold_max
            z_dentro = (not math.isnan(zi)) and (abs(zi) < z_salida)
            if z_dentro or hold_excedido:
                salidas_largo[i] = True
                state = 0
                entry_idx = -1
        elif prev_state == -1:
            hold_excedido = (i - entry_idx) >= hold_max
            z_dentro = (not math.isnan(zi)) and (abs(zi) < z_salida)
            if z_dentro or hold_excedido:
                salidas_corto[i] = True
                state = 0
                entry_idx = -1

        # Las entradas solo se evalúan si ya estábamos planos ANTES de esta
        # barra: así una salida y una entrada nunca coinciden en la misma barra.
        if prev_state == 0:
            if entrada_largo_trigger[i]:
                entradas_largo[i] = True
                state = 1
                entry_idx = i
            elif entrada_corto_trigger[i]:
                entradas_corto[i] = True
                state = -1
                entry_idx = i

    idx = df_a.index
    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )