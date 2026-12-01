import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (50, 250, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, hold_max):
    # df_a = xbrusd (Brent), df_b = xtiusd (WTI)
    close_b = df_b["close"].reindex(df_a.index)

    log_ratio = np.log(df_a["close"] / close_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    std = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    banda_superior = media + umbral_entrada * std
    banda_inferior = media - umbral_entrada * std

    z = (log_ratio - media) / std

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media": media,
            "std": std,
            "banda_superior": banda_superior,
            "banda_inferior": banda_inferior,
            "z": z,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, hold_max)

    log_ratio = ind["log_ratio"]
    media = ind["media"]
    banda_superior = ind["banda_superior"]
    banda_inferior = ind["banda_inferior"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_posicion = 0

    for i in range(n):
        lr = log_ratio.iloc[i]
        m = media.iloc[i]
        bs = banda_superior.iloc[i]
        bi = banda_inferior.iloc[i]

        if pd.isna(lr) or pd.isna(m) or pd.isna(bs) or pd.isna(bi):
            continue

        if posicion == 0:
            if lr < bi:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif lr > bs:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0

        elif posicion == 1:
            barras_en_posicion += 1
            if lr >= m or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

        elif posicion == -1:
            barras_en_posicion += 1
            if lr <= m or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto