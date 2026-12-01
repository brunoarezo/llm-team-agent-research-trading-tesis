import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "ventana_z": (10, 80, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (10, 80, "int"),
}


def _spread(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    norm_a = log_a - log_a.rolling(ventana, min_periods=ventana).mean()
    norm_b = log_b - log_b.rolling(ventana, min_periods=ventana).mean()
    return norm_a - norm_b


def indicators(df_a, df_b, ventana, ventana_z, umbral_z, z_stop, hold_max):
    spread = _spread(df_a, df_b, ventana)

    media = spread.rolling(ventana_z, min_periods=ventana_z).mean()
    desv = spread.rolling(ventana_z, min_periods=ventana_z).std()
    zscore = (spread - media) / desv.replace(0, np.nan)

    ret_spread = spread.diff()
    vol_realizada = ret_spread.rolling(ventana_z, min_periods=ventana_z).std()
    vol_mediana = vol_realizada.rolling(250, min_periods=50).median()

    idx = df_a.index
    hora = pd.Series(idx, index=idx).apply(lambda ts: ts.hour)
    en_ventana_horaria = (hora >= 7) & (hora <= 17)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    out["vol_realizada"] = vol_realizada
    out["vol_mediana"] = vol_mediana
    out["en_ventana_horaria"] = en_ventana_horaria
    return out


def generate_signals(df_a, df_b, ventana, ventana_z, umbral_z, z_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, ventana_z, umbral_z, z_stop, hold_max)

    zscore = ind["zscore"]
    en_ventana = ind["en_ventana_horaria"]
    vol_ok = ind["vol_realizada"] <= (2.0 * ind["vol_mediana"])

    valido = zscore.notna() & vol_ok.fillna(False) & en_ventana

    cond_barato = valido & (zscore < -umbral_z)
    cond_caro = valido & (zscore > umbral_z)

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    zscore_vals = zscore.to_numpy()
    cond_barato_vals = cond_barato.to_numpy()
    cond_caro_vals = cond_caro.to_numpy()

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        z = zscore_vals[i]
        z_valido = not np.isnan(z)

        if posicion == 0:
            if cond_barato_vals[i]:
                ent_l[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif cond_caro_vals[i]:
                ent_c[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            cierre = False
            if z_valido and z >= 0:
                cierre = True
            elif z_valido and z <= -z_stop:
                cierre = True
            elif barras_en_posicion >= hold_max:
                cierre = True
            if cierre:
                sal_l[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            cierre = False
            if z_valido and z <= 0:
                cierre = True
            elif z_valido and z >= z_stop:
                cierre = True
            elif barras_en_posicion >= hold_max:
                cierre = True
            if cierre:
                sal_c[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(ent_l, index=idx)
    salidas_largo = pd.Series(sal_l, index=idx)
    entradas_corto = pd.Series(ent_c, index=idx)
    salidas_corto = pd.Series(sal_c, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto