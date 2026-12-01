import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "k_desv": (1.0, 3.0, "float"),
    "k_stop": (3.0, 6.0, "float"),
    "hold_max": (10, 200, "int"),
    "amplitud_pct": (0.3, 0.7, "float"),
}


def _true_range_norm(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr / df["close"]


def indicators(df_a, df_b, ventana, k_desv, k_stop, hold_max, amplitud_pct):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    ratio = np.log(a["close"]) - np.log(b["close"])
    media = ratio.rolling(ventana, min_periods=ventana).mean()
    desviacion = ratio.rolling(ventana, min_periods=ventana).std()

    z = (ratio - media) / desviacion

    tr_a = _true_range_norm(a)
    tr_b = _true_range_norm(b)
    amplitud = (tr_a + tr_b) / 2.0
    amplitud_mediana = amplitud.rolling(ventana, min_periods=ventana).median()
    amplitud_ok = amplitud > amplitud_mediana

    barato = z <= -k_desv
    caro = z >= k_desv

    out = pd.DataFrame(
        {
            "ratio": ratio,
            "media": media,
            "desviacion": desviacion,
            "z": z,
            "amplitud": amplitud,
            "amplitud_mediana": amplitud_mediana,
            "amplitud_ok": amplitud_ok,
            "barato": barato,
            "caro": caro,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, k_desv, k_stop, hold_max, amplitud_pct):
    ind = indicators(df_a, df_b, ventana, k_desv, k_stop, hold_max, amplitud_pct)
    idx = ind.index

    ratio = ind["ratio"]
    media = ind["media"]
    z = ind["z"]
    amplitud_ok = ind["amplitud_ok"]

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = media.notna() & z.notna()

    cruza_arriba = (ratio > media) & (ratio.shift(1) <= media.shift(1))
    cruza_abajo = (ratio < media) & (ratio.shift(1) >= media.shift(1))

    # amplitud_pct actúa como umbral relativo adicional sobre el filtro de
    # amplitud: exige que la amplitud actual supere en (1+margen) su mediana,
    # donde el margen depende de amplitud_pct, endureciendo o relajando el filtro.
    amplitud_filtro = ind["amplitud"] > ind["amplitud_mediana"] * (1.0 + (amplitud_pct - 0.5))

    señal_barato = valid & ind["barato"] & amplitud_ok & amplitud_filtro
    señal_caro = valid & ind["caro"] & amplitud_ok & amplitud_filtro

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    ratio_vals = ratio.values
    media_vals = media.values
    z_vals = z.values
    barato_vals = señal_barato.values
    caro_vals = señal_caro.values
    cruza_arriba_vals = cruza_arriba.values
    cruza_abajo_vals = cruza_abajo.values

    el = np.zeros(len(idx), dtype=bool)
    sl = np.zeros(len(idx), dtype=bool)
    ec = np.zeros(len(idx), dtype=bool)
    sc = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        if np.isnan(z_vals[i]):
            continue

        if en_largo:
            barras_en_pos += 1
            salir = False
            if cruza_arriba_vals[i]:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            elif z_vals[i] <= -k_stop:
                salir = True
            if salir:
                sl[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            salir = False
            if cruza_abajo_vals[i]:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            elif z_vals[i] >= k_stop:
                salir = True
            if salir:
                sc[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            if barato_vals[i]:
                el[i] = True
                en_largo = True
                barras_en_pos = 0
            elif caro_vals[i]:
                ec[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=idx)
    salidas_largo = pd.Series(sl, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_corto = pd.Series(sc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto