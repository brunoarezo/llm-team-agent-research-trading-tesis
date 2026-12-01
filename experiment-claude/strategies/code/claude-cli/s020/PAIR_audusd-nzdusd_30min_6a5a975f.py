import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "k_ent": (0.5, 3.5, "float"),
    "hold_bars": (4, 96, "int"),
}


def indicators(df_a, df_b, ventana, k_ent, hold_bars):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    media_a = log_a.rolling(ventana).mean()
    std_a = log_a.rolling(ventana).std()
    media_b = log_b.rolling(ventana).mean()
    std_b = log_b.rolling(ventana).std()

    norm_a = (log_a - media_a) / std_a
    norm_b = (log_b - media_b) / std_b

    spread = norm_a - norm_b

    mediana = spread.rolling(ventana).median()
    q75 = spread.rolling(ventana).quantile(0.75)
    q25 = spread.rolling(ventana).quantile(0.25)
    iqr = q75 - q25

    banda_inf = mediana - k_ent * iqr
    banda_sup = mediana + k_ent * iqr

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mediana"] = mediana
    out["iqr"] = iqr
    out["banda_inf"] = banda_inf
    out["banda_sup"] = banda_sup
    return out


def generate_signals(df_a, df_b, ventana, k_ent, hold_bars):
    ind = indicators(df_a, df_b, ventana, k_ent, hold_bars)

    idx = df_a.index
    n = len(idx)

    spread_v = ind["spread"].values
    mediana_v = ind["mediana"].values
    banda_inf_v = ind["banda_inf"].values
    banda_sup_v = ind["banda_sup"].values
    valido_v = (
        ind["spread"].notna()
        & ind["mediana"].notna()
        & ind["banda_inf"].notna()
        & ind["banda_sup"].notna()
    ).values

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    estado = 0
    barras_en_pos = 0

    for i in range(n):
        if not valido_v[i]:
            continue

        s = spread_v[i]
        m = mediana_v[i]
        bi = banda_inf_v[i]
        bs = banda_sup_v[i]

        cerrado_ahora = False

        if estado == 1:
            barras_en_pos += 1
            if s >= m or barras_en_pos >= hold_bars:
                sl[i] = True
                estado = 0
                barras_en_pos = 0
                cerrado_ahora = True
        elif estado == -1:
            barras_en_pos += 1
            if s <= m or barras_en_pos >= hold_bars:
                sc[i] = True
                estado = 0
                barras_en_pos = 0
                cerrado_ahora = True

        if estado == 0 and not cerrado_ahora:
            if s < bi:
                el[i] = True
                estado = 1
                barras_en_pos = 0
            elif s > bs:
                ec[i] = True
                estado = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=idx)
    salidas_largo = pd.Series(sl, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_corto = pd.Series(sc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto