import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Reversión del spread de dólares europeos (EURUSD vs GBPUSD)
# Estrategia de pares: largo el spread = comprar EURUSD / vender GBPUSD
#                       corto el spread = vender EURUSD / comprar GBPUSD
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "ventana": (20, 200, "int"),      # nº de barras de 2h para media/desv. del spread
    "z_entrada": (1.0, 3.0, "float"),  # umbral de |z| para abrir posición
    "z_salida": (0.0, 1.5, "float"),   # umbral de |z| para cerrar por reversión
    "h_max": (5, 100, "int"),          # barras máximas en posición antes de cierre forzado
}


def _spread_zscore(df_a, df_b, ventana):
    """Alinea las dos patas y calcula el spread de log-precios y su z-score."""
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    spread_mean = spread.rolling(window=ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(window=ventana, min_periods=ventana).std()
    zscore = (spread - spread_mean) / spread_std

    out = pd.DataFrame(
        {
            "log_eurusd": log_a,
            "log_gbpusd": log_b,
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
        },
        index=idx,
    )
    return out


def indicators(df_a, df_b, ventana, z_entrada, z_salida, h_max):
    # z_entrada, z_salida y h_max no intervienen en el cálculo de estos valores
    # continuos, pero se declaran para respetar el contrato de parámetros.
    return _spread_zscore(df_a, df_b, ventana)


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, h_max):
    ind = _spread_zscore(df_a, df_b, ventana)
    z = ind["zscore"]
    idx = ind.index
    n = len(idx)

    long_entries = np.zeros(n, dtype=bool)
    long_exits = np.zeros(n, dtype=bool)
    short_entries = np.zeros(n, dtype=bool)
    short_exits = np.zeros(n, dtype=bool)

    state = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_values = z.to_numpy()

    for i in range(n):
        zi = z_values[i]
        if np.isnan(zi):
            continue

        if state == 0:
            if zi < -z_entrada:
                long_entries[i] = True
                state = 1
                bars_in_pos = 0
            elif zi > z_entrada:
                short_entries[i] = True
                state = -1
                bars_in_pos = 0

        elif state == 1:
            bars_in_pos += 1
            if abs(zi) < z_salida or bars_in_pos >= h_max:
                long_exits[i] = True
                state = 0
                bars_in_pos = 0

        elif state == -1:
            bars_in_pos += 1
            if abs(zi) < z_salida or bars_in_pos >= h_max:
                short_exits[i] = True
                state = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(long_entries, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(long_exits, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(short_entries, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(short_exits, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto