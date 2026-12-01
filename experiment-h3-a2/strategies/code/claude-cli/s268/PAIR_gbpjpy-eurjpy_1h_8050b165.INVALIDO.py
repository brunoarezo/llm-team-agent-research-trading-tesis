import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ancla": (300, 1200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "min_amplitud": (0.002, 0.02, "float"),
    "hold_max": (100, 500, "int"),
}


def indicators(df_a, df_b, n_ancla, umbral_entrada, umbral_salida, min_amplitud, hold_max):
    # df_a = gbpjpy, df_b = eurjpy (orden declarado en "Instrumentos")
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = close_a / close_b
    logr = np.log(ratio)

    media = logr.rolling(window=n_ancla, min_periods=n_ancla).mean()
    desv = logr.rolling(window=n_ancla, min_periods=n_ancla).std(ddof=0)

    z = (logr - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    amplitud = (logr - media).abs()

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["logr"] = logr
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["amplitud"] = amplitud
    return out


def generate_signals(df_a, df_b, n_ancla, umbral_entrada, umbral_salida, min_amplitud, hold_max):
    ind = indicators(df_a, df_b, n_ancla, umbral_entrada, umbral_salida, min_amplitud, hold_max)

    z = ind["z"].to_numpy()
    amplitud = ind["amplitud"].to_numpy()
    n = len(z)

    idx = df_a.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    # 0 = plano, 1 = largo el spread (comprar gbpjpy / vender eurjpy),
    # -1 = corto el spread (vender gbpjpy / comprar eurjpy)
    position = 0
    bars_in_pos = 0

    el = entradas_largo.to_numpy()
    sl = salidas_largo.to_numpy()
    ec = entradas_corto.to_numpy()
    sc = salidas_corto.to_numpy()

    for i in range(n):
        zi = z[i]
        ampi = amplitud[i]
        if np.isnan(zi) or np.isnan(ampi):
            continue

        if position == 0:
            # Spread BARATO: ratio por debajo de su media de largo plazo,
            # y la dislocación cubre el filtro de amplitud mínima.
            if zi < -umbral_entrada and ampi > min_amplitud:
                el[i] = True
                position = 1
                bars_in_pos = 0
            # Spread CARO: condición simétrica.
            elif zi > umbral_entrada and ampi > min_amplitud:
                ec[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if position == 1:
                if abs(zi) < umbral_salida or bars_in_pos >= hold_max:
                    sl[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                if abs(zi) < umbral_salida or bars_in_pos >= hold_max:
                    sc[i] = True
                    position = 0
                    bars_in_pos = 0

    entradas_largo = pd.Series(el, index=idx)
    salidas_largo = pd.Series(sl, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_corto = pd.Series(sc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto