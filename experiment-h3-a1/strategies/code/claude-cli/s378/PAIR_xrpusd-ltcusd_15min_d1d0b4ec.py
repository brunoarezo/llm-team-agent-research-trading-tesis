import pandas as pd
import numpy as np

PARAM_SPACE = {
    "acum_win": (10, 80, "int"),
    "z_win": (20, 150, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
}


def _spread_zscore(df_a, df_b, acum_win, z_win):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    ret_a = log_a - log_a.shift(acum_win)
    ret_b = log_b - log_b.shift(acum_win)

    spread = ret_a - ret_b

    media = spread.rolling(z_win).mean()
    desv = spread.rolling(z_win).std(ddof=0)

    zscore = (spread - media) / desv.replace(0.0, np.nan)

    return spread, media, desv, zscore


def indicators(df_a, df_b, acum_win, z_win, z_entrada, z_salida, hold_max):
    spread, media, desv, zscore = _spread_zscore(df_a, df_b, acum_win, z_win)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = np.log(df_a["close"]) - np.log(df_a["close"]).shift(acum_win)
    out["ret_b"] = np.log(df_b["close"]) - np.log(df_b["close"]).shift(acum_win)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, acum_win, z_win, z_entrada, z_salida, hold_max):
    _, _, _, zscore = _spread_zscore(df_a, df_b, acum_win, z_win)

    n = len(zscore)
    idx = zscore.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z = zscore.to_numpy()
    valid = ~np.isnan(z)

    estado = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if not valid[i]:
            continue

        zi = z[i]

        if estado == 0:
            if zi < -z_entrada:
                estado = 1
                barras_en_pos = 0
                entradas_largo.iat[i] = True
            elif zi > z_entrada:
                estado = -1
                barras_en_pos = 0
                entradas_corto.iat[i] = True
        elif estado == 1:
            barras_en_pos += 1
            if zi > -z_salida or barras_en_pos >= hold_max:
                salidas_largo.iat[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if zi < z_salida or barras_en_pos >= hold_max:
                salidas_corto.iat[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto