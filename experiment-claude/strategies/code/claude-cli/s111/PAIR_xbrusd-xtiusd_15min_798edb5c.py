import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_bars": (2, 12, "int"),
    "vol_n": (10, 120, "int"),
    "d_entry": (1.0, 3.5, "float"),
    "hold_max": (4, 60, "int"),
}


def _desajuste_estandarizado(df_a, df_b, k_bars, vol_n):
    ret_a = np.log(df_a["close"]).diff()
    ret_b = np.log(df_b["close"]).diff()

    desajuste = (ret_a - ret_b).rolling(window=k_bars, min_periods=k_bars).sum()

    vol = desajuste.rolling(window=vol_n, min_periods=vol_n).std()
    vol_safe = vol.replace(0.0, np.nan)

    z = desajuste / vol_safe
    return desajuste, vol, z


def indicators(df_a, df_b, k_bars, vol_n, d_entry, hold_max):
    desajuste, vol, z = _desajuste_estandarizado(df_a, df_b, k_bars, vol_n)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a_k"] = np.log(df_a["close"]).diff().rolling(window=k_bars, min_periods=k_bars).sum()
    out["ret_b_k"] = np.log(df_b["close"]).diff().rolling(window=k_bars, min_periods=k_bars).sum()
    out["desajuste"] = desajuste
    out["vol_desajuste"] = vol
    out["z_desajuste"] = z
    return out


def generate_signals(df_a, df_b, k_bars, vol_n, d_entry, hold_max):
    _, _, z = _desajuste_estandarizado(df_a, df_b, k_bars, vol_n)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    z_prev = np.roll(z_vals, 1)
    z_prev[0] = np.nan

    cruza_cero = np.zeros(n, dtype=bool)
    valid_cross = ~np.isnan(z_vals) & ~np.isnan(z_prev)
    cruza_cero[valid_cross] = (
        (z_prev[valid_cross] <= 0) & (z_vals[valid_cross] > 0)
    ) | (
        (z_prev[valid_cross] >= 0) & (z_vals[valid_cross] < 0)
    )

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]

        if position != 0:
            bars_in_pos += 1
            salir_por_cruce = cruza_cero[i]
            salir_por_tiempo = bars_in_pos >= hold_max
            if salir_por_cruce or salir_por_tiempo:
                if position == 1:
                    sal_l[i] = True
                else:
                    sal_c[i] = True
                position = 0
                bars_in_pos = 0
                continue

        if position == 0 and not np.isnan(zi):
            if zi < -d_entry:
                ent_l[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > d_entry:
                ent_c[i] = True
                position = -1
                bars_in_pos = 0

    entradas_largo = pd.Series(ent_l, index=idx)
    salidas_largo = pd.Series(sal_l, index=idx)
    entradas_corto = pd.Series(ent_c, index=idx)
    salidas_corto = pd.Series(sal_c, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto