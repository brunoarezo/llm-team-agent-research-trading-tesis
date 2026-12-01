import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 300, "int"),
    "z_entrada": (1.0, 4.0, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "hold_max": (4, 100, "int"),
    "desv_min_bps": (10, 120, "float"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max, desv_min_bps):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = (log_a - log_b).reindex(close_a.index.union(close_b.index)).dropna()
    spread = spread.loc[close_a.index.intersection(close_b.index)]
    spread = spread.sort_index()

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    desv_bps = desv * 10000.0

    out = pd.DataFrame({
        "spread": spread,
        "media": media,
        "desv": desv,
        "z": z,
        "desv_bps": desv_bps,
    })

    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max, desv_min_bps):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max, desv_min_bps)

    z = ind["z"]
    desv_bps = ind["desv_bps"]

    idx = z.index

    valido = z.notna() & desv_bps.notna() & (desv_bps > desv_min_bps)

    cheap = valido & (z < -z_entrada)
    expensive = valido & (z > z_entrada)
    cerca_media = z.abs() < z_salida

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    cheap_vals = cheap.values
    expensive_vals = expensive.values
    cerca_vals = cerca_media.values
    valido_vals = valido.values

    el = np.zeros(len(idx), dtype=bool)
    sl = np.zeros(len(idx), dtype=bool)
    ec = np.zeros(len(idx), dtype=bool)
    sc = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        if not valido_vals[i] and posicion == 0:
            continue

        if posicion == 1:
            barras_en_pos += 1
            salir = bool(cerca_vals[i]) if not np.isnan(z_vals[i]) else False
            if salir or barras_en_pos >= hold_max:
                sl[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir = bool(cerca_vals[i]) if not np.isnan(z_vals[i]) else False
            if salir or barras_en_pos >= hold_max:
                sc[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if cheap_vals[i]:
                el[i] = True
                posicion = 1
                barras_en_pos = 0
            elif expensive_vals[i]:
                ec[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=idx)
    salidas_largo = pd.Series(sl, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_corto = pd.Series(sc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto