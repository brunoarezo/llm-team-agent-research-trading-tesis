import numpy as np
import pandas as pd

PARAM_SPACE = {
    "beta_n": (20, 200, "int"),
    "z_n": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, beta_n, z_n, z_entry, z_exit, hold_max):
    close_usdchf = df_a["close"]
    close_eurusd = df_b["close"]

    log_chfusd = -np.log(close_usdchf)
    log_eurusd = np.log(close_eurusd)

    cov = log_chfusd.rolling(beta_n).cov(log_eurusd)
    var = log_eurusd.rolling(beta_n).var()
    beta = cov / var

    residuo = log_chfusd - beta * log_eurusd

    media = residuo.rolling(z_n).mean()
    desv = residuo.rolling(z_n).std()
    z = (residuo - media) / desv

    desv_mediana = desv.rolling(200, min_periods=50).median()
    filtro_vol = desv > desv_mediana

    out = pd.DataFrame(index=df_a.index)
    out["log_chfusd"] = log_chfusd
    out["log_eurusd"] = log_eurusd
    out["beta"] = beta
    out["residuo"] = residuo
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["filtro_vol"] = filtro_vol
    return out


def generate_signals(df_a, df_b, beta_n, z_n, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, beta_n, z_n, z_entry, z_exit, hold_max)
    z = ind["z"]
    filtro_vol = ind["filtro_vol"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    filtro_vals = filtro_vol.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        fi = filtro_vals[i]
        valido = not (np.isnan(zi)) and bool(fi) if not np.isnan(zi) else False

        if posicion == 0:
            if valido:
                if zi < -z_entry:
                    ent_l[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > z_entry:
                    ent_c[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = False
            if not np.isnan(zi) and abs(zi) < z_exit:
                salir = True
            if barras_en_pos >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    sal_l[i] = True
                else:
                    sal_c[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_l, index=idx)
    salidas_largo = pd.Series(sal_l, index=idx)
    entradas_corto = pd.Series(ent_c, index=idx)
    salidas_corto = pd.Series(sal_c, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto