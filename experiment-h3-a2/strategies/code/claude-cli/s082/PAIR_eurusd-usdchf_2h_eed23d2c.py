import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),      # lookback para media/desviación del log-ratio
    "entrada_z": (1.0, 3.0, "float"), # umbral de z-score para abrir el spread
    "salida_z": (0.1, 1.5, "float"),  # umbral de z-score para cerrar por reversión
    "hold_max": (5, 60, "int"),       # barras máximas en la operación
}


def indicators(df_a, df_b, ventana, entrada_z, salida_z, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    # r = log(eurusd) + log(usdchf); usdchf invertido equivale a franco corto,
    # así que la suma cancela el dólar y deja el residuo tipo eurchf.
    r = np.log(close_a) + np.log(close_b)
    media = r.rolling(ventana).mean()
    sd = r.rolling(ventana).std()
    z = (r - media) / sd
    z_prev = z.shift(1)

    out = pd.DataFrame(
        {
            "r": r,
            "media": media,
            "sd": sd,
            "z": z,
            "z_prev": z_prev,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, entrada_z, salida_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entrada_z, salida_z, hold_max)
    idx = ind.index
    z = ind["z"]
    z_prev = ind["z_prev"]

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for t in idx:
        zt = z.loc[t]
        zt_prev = z_prev.loc[t]

        if pd.isna(zt) or pd.isna(zt_prev):
            continue

        # spread barato, primer giro al alza tras el extremo bajo
        raw_long_entry = (zt < -entrada_z) and (zt > zt_prev)
        # spread caro, primer giro a la baja tras el extremo alto
        raw_short_entry = (zt > entrada_z) and (zt < zt_prev)
        raw_reversion_exit = abs(zt) < salida_z

        if position == 1:
            bars_held += 1
            # Se fuerza el cierre en esta misma barra si toca reversión, si se
            # agota el tiempo máximo, o si aparece la señal contraria: así el
            # giro directo de largo a corto nunca se pierde sin salir antes.
            if raw_reversion_exit or bars_held >= hold_max or raw_short_entry:
                salidas_largo.loc[t] = True
                position = 0
                bars_held = 0
        elif position == -1:
            bars_held += 1
            if raw_reversion_exit or bars_held >= hold_max or raw_long_entry:
                salidas_corto.loc[t] = True
                position = 0
                bars_held = 0

        if position == 0:
            if raw_long_entry:
                entradas_largo.loc[t] = True
                position = 1
                bars_held = 0
            elif raw_short_entry:
                entradas_corto.loc[t] = True
                position = -1
                bars_held = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto