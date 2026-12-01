import pandas as pd
import numpy as np

# Instrumentos: df_a = nzdusd (pata "larga" del spread), df_b = eurusd (pata "corta" del spread)
# Spread: s_t = log(close_nzdusd) - beta_t * log(close_eurusd)
# beta_t se estima con una regresión rodante (cov/var) sobre `beta_lb` barras cerradas.
# z_t mide cuánto se aparta el spread de su media móvil de `z_lb` barras, en desvíos estándar.

PARAM_SPACE = {
    "beta_lb": (20, 150, "int"),    # ventana de la regresión rodante para beta (log_nzdusd ~ beta * log_eurusd)
    "z_lb": (20, 200, "int"),       # ventana de media/desvest móvil del spread para el z-score
    "z_entry": (1.0, 3.0, "float"), # umbral de z-score para entrar (dislocación por liquidez del kiwi)
    "hold_max": (10, 150, "int"),   # barras máximas en posición antes de forzar salida por tiempo
}


def indicators(df_a, df_b, beta_lb, z_lb, z_entry, hold_max):
    # z_entry y hold_max no intervienen en el cálculo de los indicadores continuos
    # (solo se usan al generar señales), pero se declaran para mantener la firma
    # idéntica a generate_signals, como exige el contrato.
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    # Beta rodante vía covarianza/varianza sobre barras cerradas (sin mirar al futuro).
    cov_ab = log_a.rolling(beta_lb).cov(log_b)
    var_b = log_b.rolling(beta_lb).var()
    beta = cov_ab / var_b

    spread = log_a - beta * log_b
    spread_mean = spread.rolling(z_lb).mean()
    spread_std = spread.rolling(z_lb).std()
    zscore = (spread - spread_mean) / spread_std

    out = pd.DataFrame(
        {
            "log_nzdusd": log_a,
            "log_eurusd": log_b,
            "beta": beta,
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, beta_lb, z_lb, z_entry, hold_max):
    ind = indicators(df_a, df_b, beta_lb, z_lb, z_entry, hold_max)
    z = ind["zscore"]
    n = len(z)

    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.values
    state = 0  # 0 = plano, 1 = largo el spread (comprar nzdusd/vender eurusd), -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if state == 0:
            # Spread barato: comprar nzdusd / vender eurusd
            if zi < -z_entry:
                state = 1
                bars_in_pos = 0
                entradas_largo.iloc[i] = True
            # Spread caro: vender nzdusd / comprar eurusd
            elif zi > z_entry:
                state = -1
                bars_in_pos = 0
                entradas_corto.iloc[i] = True

        elif state == 1:
            bars_in_pos += 1
            # Cierre principal: el z-score cruza de nuevo la media (z >= 0).
            # Cierre de cola: se agotó el tiempo máximo de mantenimiento.
            if zi >= 0.0 or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                state = 0
                bars_in_pos = 0

        elif state == -1:
            bars_in_pos += 1
            if zi <= 0.0 or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                state = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto