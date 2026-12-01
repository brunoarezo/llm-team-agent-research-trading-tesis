import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (10, 100, "int"),
    "z_n": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 300, "int"),
}


def _ratio_zscore(df_a, df_b, lookback, z_n):
    close_a = df_a["close"]
    close_b = df_b["close"]

    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.reindex(idx)
    close_b = close_b.reindex(idx)

    norm_a = close_a / close_a.shift(lookback)
    norm_b = close_b / close_b.shift(lookback)

    log_ratio = np.log(norm_a / norm_b)

    media = log_ratio.rolling(window=z_n).mean()
    desv = log_ratio.rolling(window=z_n).std()

    zscore = (log_ratio - media) / desv.replace(0, np.nan)

    return idx, log_ratio, media, desv, zscore


def indicators(df_a, df_b, lookback, z_n, z_entrada, z_salida, hold_max):
    idx, log_ratio, media, desv, zscore = _ratio_zscore(df_a, df_b, lookback, z_n)

    out = pd.DataFrame(index=idx)
    out["norm_a"] = df_a["close"].reindex(idx) / df_a["close"].reindex(idx).shift(lookback)
    out["norm_b"] = df_b["close"].reindex(idx) / df_b["close"].reindex(idx).shift(lookback)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, lookback, z_n, z_entrada, z_salida, hold_max):
    idx, log_ratio, media, desv, zscore = _ratio_zscore(df_a, df_b, lookback, z_n)

    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z = zscore.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z[i]

        if np.isnan(zi):
            if posicion != 0:
                barras_en_pos += 1
            continue

        if posicion == 0:
            if zi < -z_entrada:
                el[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > z_entrada:
                ec[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if zi >= -z_salida or barras_en_pos >= hold_max:
                sl[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if zi <= z_salida or barras_en_pos >= hold_max:
                sc[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=idx)
    salidas_largo = pd.Series(sl, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_corto = pd.Series(sc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto