import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "max_bars": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, max_bars):
    """
    df_a = xauusd, df_b = xagusd.
    Calcula el spread log(oro) - log(plata), su media/desviación móviles,
    el z-score resultante y un flag de sesión líquida Londres-Nueva York
    (08:00-17:00 UTC), único filtro con razón económica de la estrategia.
    """
    common_index = df_a.index.intersection(df_b.index).sort_values()

    close_a = df_a.loc[common_index, "close"].astype(float)
    close_b = df_b.loc[common_index, "close"].astype(float)

    spread = np.log(close_a) - np.log(close_b)
    media_spread = spread.rolling(window=ventana, min_periods=ventana).mean()
    std_spread = spread.rolling(window=ventana, min_periods=ventana).std()
    zscore = (spread - media_spread) / std_spread

    horas = pd.Series(common_index.hour, index=common_index)
    sesion_liquida = ((horas >= 8) & (horas < 17)).astype(int)

    df = pd.DataFrame(
        {
            "spread": spread,
            "media_spread": media_spread,
            "std_spread": std_spread,
            "zscore": zscore,
            "sesion_liquida": sesion_liquida,
        },
        index=common_index,
    )
    return df


def generate_signals(df_a, df_b, ventana, z_in, z_out, max_bars):
    """
    Largo del spread = comprar xauusd y vender xagusd (spread barato, z < -z_in).
    Corto del spread = vender xauusd y comprar xagusd (spread caro, z > +z_in).
    Salida cuando |z| < z_out o al agotar max_bars en posición.
    Solo se abre posición dentro de la sesión líquida Londres-Nueva York.
    """
    ind = indicators(df_a, df_b, ventana, z_in, z_out, max_bars)

    z_vals = ind["zscore"].to_numpy()
    sesion_vals = ind["sesion_liquida"].to_numpy().astype(bool)
    valid_vals = ind["zscore"].notna().to_numpy()
    n = len(ind.index)

    entradas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        if not valid_vals[i]:
            continue

        zi = z_vals[i]
        exited = False

        if position == 1:
            bars_in_pos += 1
            if abs(zi) < z_out or bars_in_pos >= max_bars:
                salidas_largo_arr[i] = True
                position = 0
                bars_in_pos = 0
                exited = True
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < z_out or bars_in_pos >= max_bars:
                salidas_corto_arr[i] = True
                position = 0
                bars_in_pos = 0
                exited = True

        if position == 0 and not exited and sesion_vals[i]:
            if zi < -z_in:
                entradas_largo_arr[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_in:
                entradas_corto_arr[i] = True
                position = -1
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=ind.index)
    salidas_largo = pd.Series(salidas_largo_arr, index=ind.index)
    entradas_corto = pd.Series(entradas_corto_arr, index=ind.index)
    salidas_corto = pd.Series(salidas_corto_arr, index=ind.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto