import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.0, 1.5, "float"),
    "impulso_min": (0.3, 3.0, "float"),
    "hold_max": (10, 150, "int"),
}

# Ventana fija (en barras) para medir la velocidad de la dislocación reciente.
# No es un parámetro libre: solo define "reciente", no cambia el umbral de
# fuerza del movimiento (eso lo hace impulso_min, que sí es libre).
_IMPULSO_WIN = 6


def indicators(df_a, df_b, z_win, z_entrada, z_salida, impulso_min, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    media = log_ratio.rolling(z_win, min_periods=z_win).mean()
    desviacion = log_ratio.rolling(z_win, min_periods=z_win).std()
    zscore = (log_ratio - media) / desviacion

    # Cambio del z-score en las últimas _IMPULSO_WIN barras: usa solo
    # información pasada (shift positivo), nunca futura.
    impulso = zscore - zscore.shift(_IMPULSO_WIN)

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media": media,
            "desviacion": desviacion,
            "zscore": zscore,
            "impulso": impulso,
        },
        index=log_ratio.index,
    )
    return out


def generate_signals(df_a, df_b, z_win, z_entrada, z_salida, impulso_min, hold_max):
    ind = indicators(df_a, df_b, z_win, z_entrada, z_salida, impulso_min, hold_max)
    z = ind["zscore"]
    impulso = ind["impulso"]

    # Condiciones "crudas" de entrada (spread barato / caro) con confirmación
    # de que la dislocación es reciente y brusca (comportamiento forzado).
    entrada_largo_cond = (z < -z_entrada) & (impulso < -impulso_min)
    entrada_corto_cond = (z > z_entrada) & (impulso > impulso_min)

    entrada_largo_cond = entrada_largo_cond.fillna(False).to_numpy()
    entrada_corto_cond = entrada_corto_cond.fillna(False).to_numpy()
    z_vals = z.to_numpy()

    n = len(z)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    pos = 0  # 0 = plano, 1 = largo el spread, 2 = corto el spread
    bars_in_trade = 0

    for i in range(n):
        zv = z_vals[i]
        if np.isnan(zv):
            continue

        pos_antes = pos  # estado ANTES de procesar la salida de esta barra

        if pos == 1:
            bars_in_trade += 1
            # Salida por reversión consumada, por tope temporal, o porque
            # la dislocación ya se dio vuelta de golpe hacia el otro lado
            # (así la salida siempre se emite en la MISMA barra en que el
            # giro ocurre, nunca después de una entrada contraria).
            if (zv >= -z_salida) or (bars_in_trade >= hold_max) or entrada_corto_cond[i]:
                salidas_largo[i] = True
                pos = 0
                bars_in_trade = 0
        elif pos == 2:
            bars_in_trade += 1
            if (zv <= z_salida) or (bars_in_trade >= hold_max) or entrada_largo_cond[i]:
                salidas_corto[i] = True
                pos = 0
                bars_in_trade = 0

        # Las entradas solo se evalúan si YA estábamos planos antes de esta
        # barra: nunca se emite una entrada en la misma barra que su propia
        # salida, y nunca se emiten entrada_largo y entrada_corto juntas.
        if pos_antes == 0:
            if entrada_largo_cond[i]:
                entradas_largo[i] = True
                pos = 1
                bars_in_trade = 0
            elif entrada_corto_cond[i]:
                entradas_corto[i] = True
                pos = 2
                bars_in_trade = 0

    idx = z.index
    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )