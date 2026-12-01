import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.0, 1.0, "float"),
    "stop_z": (3.0, 6.0, "float"),
    "hold_max": (5, 120, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) + np.log(close_b)
    media = s.rolling(window=ventana, min_periods=ventana).mean()
    sigma = s.rolling(window=ventana, min_periods=ventana).std()

    z = (s - media) / sigma

    barato = z < -entry_z
    caro = z > entry_z

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    out["barato"] = barato
    out["caro"] = caro
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max)
    z = ind["z"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    # primer cruce de umbral: z ahora rebasa el nivel y en la barra previa no lo hacia
    z_prev = z.shift(1)

    barato_ahora = z < -entry_z
    caro_ahora = z > entry_z
    barato_antes = z_prev < -entry_z
    caro_antes = z_prev > entry_z

    primer_cruce_barato = barato_ahora & (~barato_antes.fillna(False))
    primer_cruce_caro = caro_ahora & (~caro_antes.fillna(False))

    valid = z.notna() & z_prev.notna()
    primer_cruce_barato = primer_cruce_barato & valid
    primer_cruce_caro = primer_cruce_caro & valid

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    entrar_largo_vals = primer_cruce_barato.values
    entrar_corto_vals = primer_cruce_caro.values

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        zi_valid = not np.isnan(zi) if zi is not None else False

        if position == 1:
            barras_en_pos += 1
            salir = False
            if zi_valid and zi >= -exit_z:
                salir = True
            if zi_valid and abs(zi) > stop_z:
                salir = True
            if barras_en_pos >= hold_max:
                salir = True
            if salir:
                sl[i] = True
                position = 0
                barras_en_pos = 0
        elif position == -1:
            barras_en_pos += 1
            salir = False
            if zi_valid and zi <= exit_z:
                salir = True
            if zi_valid and abs(zi) > stop_z:
                salir = True
            if barras_en_pos >= hold_max:
                salir = True
            if salir:
                sc[i] = True
                position = 0
                barras_en_pos = 0

        if position == 0:
            if zi_valid and entrar_largo_vals[i]:
                el[i] = True
                position = 1
                barras_en_pos = 0
            elif zi_valid and entrar_corto_vals[i]:
                ec[i] = True
                position = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=z.index)
    salidas_largo = pd.Series(sl, index=z.index)
    entradas_corto = pd.Series(ec, index=z.index)
    salidas_corto = pd.Series(sc, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto