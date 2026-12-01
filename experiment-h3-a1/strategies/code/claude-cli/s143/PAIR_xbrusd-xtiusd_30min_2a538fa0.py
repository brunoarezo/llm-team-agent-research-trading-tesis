import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "ratio_tics": (1.2, 4.0, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, ratio_tics, hold_max):
    # df_a = xbrusd, df_b = xtiusd
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media_spread = spread.rolling(ventana, min_periods=ventana).mean()
    desv_spread = spread.rolling(ventana, min_periods=ventana).std(ddof=0)
    desv_valida = desv_spread.replace(0.0, np.nan)
    z = (spread - media_spread) / desv_valida

    vol_a = df_a["volume"]
    vol_b = df_b["volume"]
    vol_ma_a = vol_a.rolling(50, min_periods=50).mean().replace(0.0, np.nan)
    vol_ma_b = vol_b.rolling(50, min_periods=50).mean().replace(0.0, np.nan)

    r_a = vol_a / vol_ma_a
    r_b = vol_b / vol_ma_b

    r_max = pd.concat([r_a, r_b], axis=1).max(axis=1)
    r_min = pd.concat([r_a, r_b], axis=1).min(axis=1)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media_spread"] = media_spread
    out["desv_spread"] = desv_spread
    out["z"] = z
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["r_max"] = r_max
    out["r_min"] = r_min
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, ratio_tics, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, ratio_tics, hold_max)
    z = ind["z"]
    r_max = ind["r_max"]
    r_min = ind["r_min"]

    valid = z.notna() & r_max.notna() & r_min.notna()

    divergencia = (r_max >= ratio_tics) & (r_min < ratio_tics)
    barato = valid & divergencia & (z <= -z_entrada)
    caro = valid & divergencia & (z >= z_entrada)
    reversion = valid & (z.abs() <= z_salida)

    n = len(z)
    idx = z.index

    barato_v = barato.to_numpy()
    caro_v = caro.to_numpy()
    reversion_v = reversion.to_numpy()

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if posicion == 0:
            if barato_v[i]:
                posicion = 1
                barras_en_pos = 0
                el[i] = True
            elif caro_v[i]:
                posicion = -1
                barras_en_pos = 0
                ec[i] = True
        else:
            barras_en_pos += 1
            if posicion == 1:
                if reversion_v[i] or barras_en_pos >= hold_max:
                    sl[i] = True
                    posicion = 0
                    barras_en_pos = 0
            else:  # posicion == -1
                if reversion_v[i] or barras_en_pos >= hold_max:
                    sc[i] = True
                    posicion = 0
                    barras_en_pos = 0

    entradas_largo = pd.Series(el, index=idx)
    salidas_largo = pd.Series(sl, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_corto = pd.Series(sc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto