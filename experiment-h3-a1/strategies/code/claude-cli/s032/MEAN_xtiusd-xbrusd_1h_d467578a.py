import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (10, 150, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "max_barras": (5, 120, "int"),
    "stop_z": (2.0, 6.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, stop_z):
    # Spread log-precio entre las dos patas, alineado por índice (no se reindexa
    # ni se rellena hacia adelante ni hacia atrás: se asume que ambos marcos
    # comparten calendario de 1h).
    spread = np.log(df_a["close"] / df_b["close"])

    spread_mean = spread.rolling(window=ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    zscore = (spread - spread_mean) / spread_std
    zscore_prev = zscore.shift(1)
    zscore_delta = zscore - zscore_prev

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "zscore_prev": zscore_prev,
            "zscore_delta": zscore_delta,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, stop_z):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, stop_z)
    idx = ind.index

    z = ind["zscore"].to_numpy()
    z_prev = ind["zscore_prev"].to_numpy()

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    # Condiciones crudas de entrada: spread barato/caro y el z-score ya
    # revirtiendo hacia cero respecto a la barra anterior (no seguimos
    # ampliando el desacople).
    zt = z
    zt_prev = z_prev
    cond_barato = (zt < -umbral_entrada) & (zt > zt_prev)
    cond_caro = (zt > umbral_entrada) & (zt < zt_prev)

    # NaN al inicio de la ventana producen comparaciones False de forma
    # natural, así que no generan señales.
    cond_barato = np.where(np.isnan(zt) | np.isnan(zt_prev), False, cond_barato)
    cond_caro = np.where(np.isnan(zt) | np.isnan(zt_prev), False, cond_caro)

    estado = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_trade = 0

    for t in range(n):
        zt_now = z[t]
        if estado == 0:
            if cond_barato[t]:
                entradas_largo[t] = True
                estado = 1
                barras_en_trade = 0
            elif cond_caro[t]:
                entradas_corto[t] = True
                estado = -1
                barras_en_trade = 0
        elif estado == 1:
            barras_en_trade += 1
            if np.isnan(zt_now):
                continue
            reversion = zt_now >= -umbral_salida
            stop = zt_now <= -stop_z
            tiempo = barras_en_trade >= max_barras
            if reversion or stop or tiempo:
                salidas_largo[t] = True
                estado = 0
                barras_en_trade = 0
        elif estado == -1:
            barras_en_trade += 1
            if np.isnan(zt_now):
                continue
            reversion = zt_now <= umbral_salida
            stop = zt_now >= stop_z
            tiempo = barras_en_trade >= max_barras
            if reversion or stop or tiempo:
                salidas_corto[t] = True
                estado = 0
                barras_en_trade = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto