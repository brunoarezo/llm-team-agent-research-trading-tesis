import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_len": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hora_corte": (12, 20, "int"),
    "hold_max": (3, 48, "int"),
}


def indicators(df_a, df_b, z_len, z_entrada, z_salida, hora_corte, hold_max):
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(common_idx)
    close_b = df_b["close"].reindex(common_idx)

    log_ratio = np.log(close_a) - np.log(close_b)

    media = log_ratio.rolling(window=z_len, min_periods=z_len).mean()
    desv = log_ratio.rolling(window=z_len, min_periods=z_len).std()

    z_score = (log_ratio - media) / desv.replace(0, np.nan)

    hora = pd.Series(common_idx.hour, index=common_idx)
    en_tramo = hora >= hora_corte

    out = pd.DataFrame(index=common_idx)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z_score"] = z_score
    out["en_tramo"] = en_tramo

    return out


def generate_signals(df_a, df_b, z_len, z_entrada, z_salida, hora_corte, hold_max):
    ind = indicators(df_a, df_b, z_len, z_entrada, z_salida, hora_corte, hold_max)

    z = ind["z_score"]
    en_tramo = ind["en_tramo"]

    z_valido = z.notna()

    cond_barato = (z < -z_entrada) & en_tramo & z_valido
    cond_caro = (z > z_entrada) & en_tramo & z_valido
    cond_cierre_zona = (z.abs() <= z_salida) & z_valido

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    cond_barato_arr = cond_barato.to_numpy()
    cond_caro_arr = cond_caro.to_numpy()
    cond_cierre_arr = cond_cierre_zona.to_numpy()
    z_valido_arr = z_valido.to_numpy()

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if not z_valido_arr[i]:
            continue

        if posicion == 1:
            barras_en_pos += 1
            if cond_cierre_arr[i] or barras_en_pos >= hold_max:
                sl[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if cond_cierre_arr[i] or barras_en_pos >= hold_max:
                sc[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if cond_barato_arr[i]:
                el[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cond_caro_arr[i]:
                ec[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=z.index)
    salidas_largo = pd.Series(sl, index=z.index)
    entradas_corto = pd.Series(ec, index=z.index)
    salidas_corto = pd.Series(sc, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto