import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.05, 1.0, "float"),
    "beta_cap": (0.2, 1.0, "float"),
    "hold_max": (5, 100, "int"),
}


def _preparar(df_a, df_b, ventana):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    spread = np.log(close_a) - np.log(close_b)
    spread_mean = spread.rolling(window=ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(window=ventana, min_periods=ventana).std()
    zscore = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    div_n = max(3, ventana // 10)
    ret_a = close_a.pct_change(div_n)
    ret_b = close_b.pct_change(div_n)

    return idx, spread, spread_mean, spread_std, zscore, ret_a, ret_b, div_n


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, beta_cap, hold_max):
    idx, spread, spread_mean, spread_std, zscore, ret_a, ret_b, div_n = _preparar(
        df_a, df_b, ventana
    )

    idiosincratico = ret_b.abs() < (beta_cap * ret_a.abs())

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "ret_a_divn": ret_a,
            "ret_b_divn": ret_b,
            "idiosincratico": idiosincratico.astype(float),
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, beta_cap, hold_max):
    idx, spread, spread_mean, spread_std, zscore, ret_a, ret_b, div_n = _preparar(
        df_a, df_b, ventana
    )

    idiosincratico = (ret_b.abs() < (beta_cap * ret_a.abs())).fillna(False)
    z_valido = zscore.notna()

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_arr = zscore.to_numpy()
    filtro_arr = idiosincratico.to_numpy()
    valido_arr = z_valido.to_numpy()

    estado = None  # None, "largo", "corto"
    barras_en_pos = 0

    for i in range(n):
        if not valido_arr[i]:
            continue

        z = z_arr[i]

        if estado is None:
            if z < -umbral_z and filtro_arr[i]:
                entradas_largo[i] = True
                estado = "largo"
                barras_en_pos = 0
            elif z > umbral_z and filtro_arr[i]:
                entradas_corto[i] = True
                estado = "corto"
                barras_en_pos = 0

        elif estado == "largo":
            barras_en_pos += 1
            if abs(z) < umbral_salida or barras_en_pos >= hold_max:
                salidas_largo[i] = True
                estado = None
                barras_en_pos = 0

        elif estado == "corto":
            barras_en_pos += 1
            if abs(z) < umbral_salida or barras_en_pos >= hold_max:
                salidas_corto[i] = True
                estado = None
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto