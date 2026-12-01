import pandas as pd
import numpy as np

# Instrumentos: A = audjpy, B = audusd
# Spread = log(audjpy) - log(audusd) (aisla el eje USD/JPY visto a través de AUD)
# "Largo" = comprar audjpy / vender audusd (spread barato, z muy negativo)
# "Corto" = vender audjpy / comprar audusd (spread caro, z muy positivo)

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 100, "int"),
    "vol_mult": (1.0, 4.0, "float"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max, vol_mult):
    idx = df_a.index.intersection(df_b.index).sort_values()
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    log_a = np.log(a["close"])
    log_b = np.log(b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (spread - media) / desv

    prev_close_a = a["close"].shift(1)
    tr = pd.concat(
        [
            a["high"] - a["low"],
            (a["high"] - prev_close_a).abs(),
            (a["low"] - prev_close_a).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(window=20, min_periods=20).mean()
    limite_tr = atr20 * vol_mult

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["tr"] = tr
    out["atr20"] = atr20
    out["limite_tr"] = limite_tr
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max, vol_mult):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max, vol_mult)
    idx = ind.index
    n = len(idx)

    # Copiamos a arrays numpy nuevos (escribibles) para evitar tocar
    # buffers de solo lectura provenientes de las columnas del DataFrame.
    z_vals = np.array(ind["z"].tolist(), dtype=float)
    tr_vals = np.array(ind["tr"].tolist(), dtype=float)
    atr_vals = np.array(ind["atr20"].tolist(), dtype=float)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        tri = tr_vals[i]
        atri = atr_vals[i]

        if np.isnan(zi) or np.isnan(tri) or np.isnan(atri):
            if posicion != 0:
                barras_en_posicion += 1
            continue

        filtro_vol = tri <= vol_mult * atri

        if posicion == 0:
            if zi < -z_entrada and filtro_vol:
                entradas_largo[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > z_entrada and filtro_vol:
                entradas_corto[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < z_salida or barras_en_posicion >= hold_max:
                salidas_largo[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < z_salida or barras_en_posicion >= hold_max:
                salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto