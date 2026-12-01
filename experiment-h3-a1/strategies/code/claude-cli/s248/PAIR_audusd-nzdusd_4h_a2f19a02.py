import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_vol": (20, 200, "int"),
    "k_disloc": (1.0, 4.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (2, 30, "int"),
}


def indicators(df_a, df_b, n_vol, k_disloc, z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r_a = close_a.pct_change()
    r_n = close_b.pct_change()
    d = r_a - r_n

    std_d = d.rolling(window=n_vol, min_periods=n_vol).std()
    std_med = std_d.rolling(window=n_vol, min_periods=n_vol).median()

    umbral = k_disloc * std_d

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_n"] = r_n
    out["d"] = d
    out["std_d"] = std_d
    out["std_med"] = std_med
    out["umbral"] = umbral
    out["vol_alta"] = std_d > std_med

    return out


def generate_signals(df_a, df_b, n_vol, k_disloc, z_salida, hold_max):
    ind = indicators(df_a, df_b, n_vol, k_disloc, z_salida, hold_max)

    d = ind["d"]
    std_d = ind["std_d"]
    umbral = ind["umbral"]
    vol_alta = ind["vol_alta"].fillna(False)

    idx = df_a.index
    n = len(idx)

    valid = std_d.notna() & umbral.notna() & vol_alta

    baratos = valid & (d < -umbral)
    caros = valid & (d > umbral)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    baratos_arr = baratos.to_numpy()
    caros_arr = caros.to_numpy()
    std_d_arr = std_d.to_numpy()

    close_a = df_a["close"].to_numpy()
    close_b = df_b["close"].to_numpy()

    pos = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_idx = -1
    cum_a_entry = 0.0
    cum_b_entry = 0.0

    en_l = np.zeros(n, dtype=bool)
    sa_l = np.zeros(n, dtype=bool)
    en_c = np.zeros(n, dtype=bool)
    sa_c = np.zeros(n, dtype=bool)

    for i in range(n):
        if pos == 0:
            if baratos_arr[i]:
                pos = 1
                entry_idx = i
                en_l[i] = True
            elif caros_arr[i]:
                pos = -1
                entry_idx = i
                en_c[i] = True
        else:
            bars_held = i - entry_idx
            # retorno acumulado del diferencial desde la entrada (barra siguiente
            # a la entrada en adelante, usando cierres, sin mirar al futuro)
            if entry_idx >= 0 and not math.isnan(close_a[entry_idx]) and not math.isnan(close_b[entry_idx]) \
                    and close_a[entry_idx] != 0 and close_b[entry_idx] != 0:
                ret_a_cum = close_a[i] / close_a[entry_idx] - 1.0
                ret_n_cum = close_b[i] / close_b[entry_idx] - 1.0
                d_cum = ret_a_cum - ret_n_cum
            else:
                d_cum = 0.0

            ref_std = std_d_arr[i]
            revertido = False
            if not math.isnan(ref_std):
                umbral_salida = z_salida * ref_std
                if pos == 1:
                    # entramos porque d era muy negativo; sale al revertir hacia/por
                    # encima de -umbral_salida (se acerca a cero o cruza)
                    if d_cum > -umbral_salida:
                        revertido = True
                else:
                    if d_cum < umbral_salida:
                        revertido = True

            if revertido or bars_held >= hold_max:
                if pos == 1:
                    sa_l[i] = True
                else:
                    sa_c[i] = True
                pos = 0
                entry_idx = -1

    entradas_largo = pd.Series(en_l, index=idx)
    salidas_largo = pd.Series(sa_l, index=idx)
    entradas_corto = pd.Series(en_c, index=idx)
    salidas_corto = pd.Series(sa_c, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto