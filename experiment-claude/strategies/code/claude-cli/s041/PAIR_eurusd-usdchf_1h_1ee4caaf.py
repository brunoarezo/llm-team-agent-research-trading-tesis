import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "k_ent": (1.0, 3.0, "float"),
    "k_sal": (0.1, 1.0, "float"),
    "vol_pct": (50.0, 95.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, n_z, k_ent, k_sal, vol_pct, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_spread = np.log(close_a) + np.log(close_b)

    media = log_spread.rolling(window=n_z, min_periods=n_z).mean()
    sigma = log_spread.rolling(window=n_z, min_periods=n_z).std()

    z = (log_spread - media) / sigma.replace(0, np.nan)

    vol_umbral = sigma.rolling(window=250, min_periods=n_z).quantile(vol_pct / 100.0)
    vol_ok = sigma <= vol_umbral

    out = pd.DataFrame(index=df_a.index)
    out["log_spread"] = log_spread
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    out["vol_umbral"] = vol_umbral
    out["vol_ok"] = vol_ok

    return out


def generate_signals(df_a, df_b, n_z, k_ent, k_sal, vol_pct, hold_max):
    ind = indicators(df_a, df_b, n_z, k_ent, k_sal, vol_pct, hold_max)
    z = ind["z"]
    vol_ok = ind["vol_ok"].fillna(False)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    vol_vals = vol_ok.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        vi = vol_vals[i]

        if np.isnan(zi):
            if posicion != 0:
                barras_en_pos += 1
            continue

        if posicion == 0:
            if vi and zi < -k_ent:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif vi and zi > k_ent:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < k_sal or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < k_sal or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto