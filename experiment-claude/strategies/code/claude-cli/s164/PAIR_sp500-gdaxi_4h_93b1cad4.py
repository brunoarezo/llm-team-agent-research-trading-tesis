import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.5, "float"),
    "n_disloc": (2, 20, "int"),
    "d_disloc": (0.5, 3.0, "float"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, n_disloc, d_disloc):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    spread_mean = spread.rolling(ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(ventana, min_periods=ventana).std(ddof=0)
    zscore = (spread - spread_mean) / spread_std

    # Dislocación atribuible a la pata gdaxi (df_b): retorno log acumulado
    # de las últimas n_disloc barras frente a su propia volatilidad reciente.
    ret_b = log_b.diff()
    ret_b_std = ret_b.rolling(ventana, min_periods=ventana).std(ddof=0)
    disloc_b = ret_b.rolling(n_disloc, min_periods=n_disloc).sum()
    disloc_threshold = d_disloc * ret_b_std * np.sqrt(n_disloc)

    out = pd.DataFrame(index=idx)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["ret_b_n"] = disloc_b
    out["ret_b_std"] = ret_b_std
    out["disloc_threshold"] = disloc_threshold
    out["dislocation_down"] = disloc_b <= -disloc_threshold
    out["dislocation_up"] = disloc_b >= disloc_threshold
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, n_disloc, d_disloc):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, n_disloc, d_disloc)
    idx = ind.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    # Límite de barras en posición ligado a la propia ventana de estimación
    # del spread (no es un parámetro libre adicional).
    hold_max = max(ventana, 1)

    z = ind["zscore"]
    disloc_down = ind["dislocation_down"]
    disloc_up = ind["dislocation_up"]

    state = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    for i in range(len(idx)):
        zi = z.iloc[i]
        if pd.isna(zi):
            continue

        if state == 0:
            if zi <= -z_entrada and bool(disloc_down.iloc[i]):
                entradas_largo.iloc[i] = True
                state = 1
                bars_in_trade = 0
            elif zi >= z_entrada and bool(disloc_up.iloc[i]):
                entradas_corto.iloc[i] = True
                state = -1
                bars_in_trade = 0
        elif state == 1:
            bars_in_trade += 1
            if zi >= -z_salida or bars_in_trade >= hold_max:
                salidas_largo.iloc[i] = True
                state = 0
                bars_in_trade = 0
        elif state == -1:
            bars_in_trade += 1
            if zi <= z_salida or bars_in_trade >= hold_max:
                salidas_corto.iloc[i] = True
                state = 0
                bars_in_trade = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto