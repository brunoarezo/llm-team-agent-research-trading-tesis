import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (10, 100, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    idx = df_a.index.intersection(df_b.index).sort_values()

    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    spread_mean = spread.rolling(window=ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    spread_std_safe = spread_std.replace(0.0, np.nan)
    zscore = (spread - spread_mean) / spread_std_safe

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "umbral_entrada": umbral_entrada,
            "umbral_salida": umbral_salida,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    z = ind["zscore"]
    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    state = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0
    z_prev = np.nan

    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if state == 0:
            if not np.isnan(zi) and not np.isnan(z_prev):
                if zi < -umbral_entrada and z_prev < -umbral_entrada:
                    entradas_largo.iloc[i] = True
                    state = 1
                    bars_in_pos = 0
                elif zi > umbral_entrada and z_prev > umbral_entrada:
                    entradas_corto.iloc[i] = True
                    state = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            if state == 1:
                revertido = (not np.isnan(zi)) and (zi >= -umbral_salida)
                if revertido or bars_in_pos >= hold_max:
                    salidas_largo.iloc[i] = True
                    state = 0
                    bars_in_pos = 0
            elif state == -1:
                revertido = (not np.isnan(zi)) and (zi <= umbral_salida)
                if revertido or bars_in_pos >= hold_max:
                    salidas_corto.iloc[i] = True
                    state = 0
                    bars_in_pos = 0

        z_prev = zi

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto