import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_media": (20, 200, "int"),
    "n_rango": (10, 100, "int"),
    "umbral_entrada": (1.0, 4.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _true_range_relativo(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr / prev_close


def indicators(df_a, df_b, n_media, n_rango, umbral_entrada, umbral_salida, hold_max):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    residuo = np.log(a["close"]) - np.log(b["close"])
    media = residuo.rolling(n_media, min_periods=n_media).mean()

    tr_rel_a = _true_range_relativo(a)
    tr_rel_b = _true_range_relativo(b)
    tr_rel_medio = (tr_rel_a + tr_rel_b) / 2.0
    escala = tr_rel_medio.rolling(n_rango, min_periods=n_rango).mean()

    escala_segura = escala.replace(0.0, np.nan)
    dislocacion = (residuo - media) / escala_segura

    out = pd.DataFrame(
        {
            "residuo": residuo,
            "media": media,
            "tr_rel_medio": tr_rel_medio,
            "escala": escala,
            "dislocacion": dislocacion,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, n_media, n_rango, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, n_media, n_rango, umbral_entrada, umbral_salida, hold_max)
    dislocacion = ind["dislocacion"]
    idx = dislocacion.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 plano, 1 largo spread, -1 corto spread
    barras_en_posicion = 0

    valores = dislocacion.to_numpy()
    n = len(valores)

    for i in range(n):
        v = valores[i]

        if np.isnan(v):
            if posicion == 1:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
            elif posicion == -1:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
            continue

        if posicion == 0:
            if v < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif v > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(v) < umbral_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(v) < umbral_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto