import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "vol_max": (1.2, 4.0, "float"),
    "hold_max": (10, 120, "int"),
}


def _residuo(df_a, df_b):
    # df_a = usdchf, df_b = eurusd
    log_a = np.log(df_a["close"])
    log_b_inv = -np.log(df_b["close"])  # log(1/eurusd)
    idx = log_a.index.union(log_b_inv.index)
    log_a = log_a.reindex(idx).ffill()
    log_b_inv = log_b_inv.reindex(idx).ffill()
    residuo = log_a - log_b_inv
    return residuo


def indicators(df_a, df_b, n_z, z_entrada, vol_max, hold_max):
    residuo = _residuo(df_a, df_b)

    media = residuo.rolling(n_z, min_periods=n_z).mean()
    desv = residuo.rolling(n_z, min_periods=n_z).std(ddof=0)
    z = (residuo - media) / desv.replace(0, np.nan)

    ret_residuo = residuo.diff()
    vol_real = ret_residuo.rolling(n_z, min_periods=n_z).std(ddof=0)
    # mediana larga de la vol realizada, solo con datos pasados (expanding)
    vol_mediana_larga = vol_real.expanding(min_periods=n_z).median()
    vol_ratio = vol_real / vol_mediana_larga.replace(0, np.nan)

    out = pd.DataFrame(index=residuo.index)
    out["residuo"] = residuo
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_real"] = vol_real
    out["vol_mediana_larga"] = vol_mediana_larga
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df_a, df_b, n_z, z_entrada, vol_max, hold_max):
    ind = indicators(df_a, df_b, n_z, z_entrada, vol_max, hold_max)
    z = ind["z"]
    vol_ratio = ind["vol_ratio"]

    idx = z.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valido = z.notna() & vol_ratio.notna()
    regimen_ok = vol_ratio <= vol_max

    z_vals = z.values
    valido_vals = valido.values
    regimen_ok_vals = regimen_ok.values

    n = len(idx)
    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    for i in range(n):
        z_i = z_vals[i]
        es_valido = valido_vals[i]
        ok_regimen = regimen_ok_vals[i]

        if posicion == 0:
            if es_valido and ok_regimen:
                if z_i < -z_entrada:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif z_i > z_entrada:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            cruzo_cero = False
            if es_valido:
                if posicion == 1 and z_i >= 0:
                    cruzo_cero = True
                elif posicion == -1 and z_i <= 0:
                    cruzo_cero = True

            tiempo_agotado = barras_en_pos >= hold_max

            if cruzo_cero or tiempo_agotado:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto