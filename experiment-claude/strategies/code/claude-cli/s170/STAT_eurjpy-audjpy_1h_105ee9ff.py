import numpy as np
import pandas as pd

# Constantes fijas (no forman parte de la búsqueda de parámetros):
# franja horaria de sesión asiática en horas del índice (UTC aprox. 00:00-08:00,
# ventana en la que se concentra el desapalancamiento del margin trader japonés)
ASIAN_HOUR_INI = 0
ASIAN_HOUR_FIN = 8
# ruptura estructural del spread (repricing, no inventario)
Z_STOP = 4.0

PARAM_SPACE = {
    "ventana": (12, 96, "int"),
    "ventana_z": (150, 900, "int"),
    "umbral_entrada": (1.2, 3.2, "float"),
    "frac_salida": (0.2, 0.8, "float"),
    "max_barras": (24, 160, "int"),
}


def _base_series(df_a, df_b, ventana, ventana_z):
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(common_idx)
    close_b = df_b["close"].reindex(common_idx)

    logret_a = np.log(close_a / close_a.shift(1))
    logret_b = np.log(close_b / close_b.shift(1))

    ret_sum_a = logret_a.rolling(ventana).sum()
    ret_sum_b = logret_b.rolling(ventana).sum()

    spread = ret_sum_a - ret_sum_b
    spread_mean = spread.rolling(ventana_z).mean()
    spread_std = spread.rolling(ventana_z).std().replace(0.0, np.nan)
    zscore = (spread - spread_mean) / spread_std

    hour = pd.Series(common_idx.hour, index=common_idx)
    asian_session = (hour >= ASIAN_HOUR_INI) & (hour <= ASIAN_HOUR_FIN)

    return common_idx, logret_a, logret_b, spread, spread_mean, spread_std, zscore, hour, asian_session


def indicators(df_a, df_b, ventana, ventana_z, umbral_entrada, frac_salida, max_barras):
    (common_idx, logret_a, logret_b, spread, spread_mean,
     spread_std, zscore, hour, asian_session) = _base_series(df_a, df_b, ventana, ventana_z)

    umbral_salida = frac_salida * umbral_entrada

    out = pd.DataFrame(index=common_idx)
    out["logret_a"] = logret_a
    out["logret_b"] = logret_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["hour"] = hour
    out["asian_session"] = asian_session.astype(int)
    out["umbral_entrada"] = umbral_entrada
    out["umbral_salida"] = umbral_salida
    out["z_stop"] = Z_STOP
    out["max_barras"] = max_barras

    return out.reindex(df_a.index)


def generate_signals(df_a, df_b, ventana, ventana_z, umbral_entrada, frac_salida, max_barras):
    (common_idx, logret_a, logret_b, spread, spread_mean,
     spread_std, zscore, hour, asian_session) = _base_series(df_a, df_b, ventana, ventana_z)

    umbral_salida = frac_salida * umbral_entrada

    z = zscore.to_numpy()
    asian = asian_session.to_numpy()
    n = len(common_idx)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for t in range(n):
        zt = z[t]
        if np.isnan(zt):
            continue

        prev_pos = position

        if position == 1:
            bars_held += 1
            should_exit = (
                zt >= -umbral_salida
                or bars_held >= max_barras
                or abs(zt) >= Z_STOP
                or zt >= umbral_entrada
            )
            if should_exit:
                exits_long[t] = True
                position = 0
                bars_held = 0

        elif position == -1:
            bars_held += 1
            should_exit = (
                zt <= umbral_salida
                or bars_held >= max_barras
                or abs(zt) >= Z_STOP
                or zt <= -umbral_entrada
            )
            if should_exit:
                exits_short[t] = True
                position = 0
                bars_held = 0

        if position == 0 and asian[t]:
            if zt <= -umbral_entrada and prev_pos != 1:
                entries_long[t] = True
                position = 1
                bars_held = 0
            elif zt >= umbral_entrada and prev_pos != -1:
                entries_short[t] = True
                position = -1
                bars_held = 0

    entradas_largo = pd.Series(entries_long, index=common_idx).reindex(df_a.index, fill_value=False)
    salidas_largo = pd.Series(exits_long, index=common_idx).reindex(df_a.index, fill_value=False)
    entradas_corto = pd.Series(entries_short, index=common_idx).reindex(df_a.index, fill_value=False)
    salidas_corto = pd.Series(exits_short, index=common_idx).reindex(df_a.index, fill_value=False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto