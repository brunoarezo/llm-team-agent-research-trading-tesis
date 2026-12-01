import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (3, 15, "int"),
    "norm_window": (100, 900, "int"),
    "entry_k": (0.8, 2.5, "float"),
    "exit_k": (0.1, 1.0, "float"),
    "max_bars": (4, 30, "int"),
}


def indicators(df_a, df_b, k, norm_window, entry_k, exit_k, max_bars):
    close_a = df_a["close"]
    close_b = df_b["close"]

    # Retorno log de K barras de cada pata (oro = A, plata = B)
    ret_k_a = np.log(close_a / close_a.shift(k))
    ret_k_b = np.log(close_b / close_b.shift(k))

    # Desviacion tipica de esos retornos K-barras sobre norm_window barras pasadas
    std_k_a = ret_k_a.rolling(norm_window, min_periods=norm_window).std()
    std_k_b = ret_k_b.rolling(norm_window, min_periods=norm_window).std()

    # z-score de cada pata (normaliza por su propia volatilidad)
    zr_a = ret_k_a / std_k_a
    zr_b = ret_k_b / std_k_b

    # Desfase: exceso de la pata fragil (plata) sobre la pata rapida (oro)
    d = zr_b - zr_a

    # Filtro: volatilidad realizada 24h del oro por encima de su mediana de norm_window barras
    ret1_a = np.log(close_a / close_a.shift(1))
    vol24_a = ret1_a.rolling(24, min_periods=24).std()
    vol24_a_median = vol24_a.rolling(norm_window, min_periods=norm_window).median()
    vol_filter = (vol24_a > vol24_a_median).astype(float)

    out = pd.DataFrame(index=df_a.index)
    out["ret_k_a"] = ret_k_a
    out["ret_k_b"] = ret_k_b
    out["std_k_a"] = std_k_a
    out["std_k_b"] = std_k_b
    out["zr_a"] = zr_a
    out["zr_b"] = zr_b
    out["d"] = d
    out["vol24_a"] = vol24_a
    out["vol24_a_median"] = vol24_a_median
    out["vol_filter"] = vol_filter
    return out


def generate_signals(df_a, df_b, k, norm_window, entry_k, exit_k, max_bars):
    ind = indicators(df_a, df_b, k, norm_window, entry_k, exit_k, max_bars)
    d = ind["d"].to_numpy()
    vol_ok = ind["vol_filter"].to_numpy() == 1.0
    n = len(d)

    STOP_WIDEN = 0.6
    stop_k = entry_k + STOP_WIDEN

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    for t in range(n):
        dt = d[t]
        if np.isnan(dt):
            continue

        if position == 0:
            if vol_ok[t] and dt > entry_k:
                entradas_largo[t] = True
                position = 1
                bars_in_trade = 0
            elif vol_ok[t] and dt < -entry_k:
                entradas_corto[t] = True
                position = -1
                bars_in_trade = 0

        elif position == 1:
            bars_in_trade += 1
            if dt <= exit_k or dt >= stop_k or bars_in_trade >= max_bars:
                salidas_largo[t] = True
                position = 0
                bars_in_trade = 0

        elif position == -1:
            bars_in_trade += 1
            if dt >= -exit_k or dt <= -stop_k or bars_in_trade >= max_bars:
                salidas_corto[t] = True
                position = 0
                bars_in_trade = 0

    idx = df_a.index
    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto