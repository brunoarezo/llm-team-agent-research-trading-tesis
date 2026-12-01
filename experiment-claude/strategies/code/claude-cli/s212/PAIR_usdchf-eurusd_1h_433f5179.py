import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "vol_win": (10, 100, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (10, 300, "int"),
}


def _log_spread(df_a, df_b):
    # df_a: eurusd (EUR por USD), df_b: usdchf (CHF por USD)
    # Invertimos usdchf para que exprese USD por CHF -> misma dirección
    # (divisa europea por dólar) que eurusd.
    inv_b = 1.0 / df_b["close"]
    spread = np.log(df_a["close"]) - np.log(inv_b)
    return spread


def indicators(df_a, df_b, z_win, vol_win, z_in, z_out, hold_max):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    log_spread = _log_spread(a, b)

    media = log_spread.rolling(window=z_win, min_periods=z_win).mean()
    desvio = log_spread.rolling(window=z_win, min_periods=z_win).std()

    residuo = log_spread - media
    vol_residuo = residuo.rolling(window=vol_win, min_periods=vol_win).std()

    z_bruto = residuo / desvio.replace(0, np.nan)
    z_norm = residuo / vol_residuo.replace(0, np.nan)

    out = pd.DataFrame(index=idx)
    out["log_spread"] = log_spread
    out["media"] = media
    out["desvio"] = desvio
    out["residuo"] = residuo
    out["vol_residuo"] = vol_residuo
    out["z_bruto"] = z_bruto
    out["z_norm"] = z_norm
    return out


def generate_signals(df_a, df_b, z_win, vol_win, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, z_win, vol_win, z_in, z_out, hold_max)
    idx = ind.index

    z = ind["z_norm"]
    z_prev = z.shift(1)

    valido = z.notna() & z_prev.notna()

    # Entrada largo spread: z cae por debajo de -z_in (cruce hacia abajo)
    entradas_largo = valido & (z_prev >= -z_in) & (z < -z_in)

    # Entrada corto spread: z sube por encima de +z_in (cruce hacia arriba)
    entradas_corto = valido & (z_prev <= z_in) & (z > z_in)

    # Salida largo: z cruza de vuelta hacia cero superando -z_out (desde abajo)
    salidas_largo_z = valido & (z_prev <= -z_out) & (z > -z_out)

    # Salida corto: z cruza de vuelta hacia cero por debajo de +z_out (desde arriba)
    salidas_corto_z = valido & (z_prev >= z_out) & (z < z_out)

    n = len(idx)
    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salidas_largo_z_arr = salidas_largo_z.to_numpy()
    salidas_corto_z_arr = salidas_corto_z.to_numpy()

    salidas_largo = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    for i in range(n):
        if posicion == 1:
            barras_en_pos += 1
            if salidas_largo_z_arr[i] or barras_en_pos >= hold_max:
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
                continue
        elif posicion == -1:
            barras_en_pos += 1
            if salidas_corto_z_arr[i] or barras_en_pos >= hold_max:
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0
                continue

        if posicion == 0:
            if entradas_largo_arr[i] and not entradas_corto_arr[i]:
                posicion = 1
                barras_en_pos = 0
            elif entradas_corto_arr[i] and not entradas_largo_arr[i]:
                posicion = -1
                barras_en_pos = 0

    entradas_largo_final = entradas_largo & (~pd.Series(entradas_corto, index=idx))
    entradas_corto_final = entradas_corto & (~pd.Series(entradas_largo, index=idx))

    # Aseguramos exclusividad estricta también respecto a entradas simultaneas
    # (si ambas condiciones coinciden en la misma barra, no se emite ninguna)
    ambas = entradas_largo & entradas_corto
    entradas_largo_final = entradas_largo_final & (~ambas)
    entradas_corto_final = entradas_corto_final & (~ambas)

    salidas_largo_s = pd.Series(salidas_largo, index=idx)
    salidas_corto_s = pd.Series(salidas_corto, index=idx)

    return entradas_largo_final, salidas_largo_s, entradas_corto_final, salidas_corto_s