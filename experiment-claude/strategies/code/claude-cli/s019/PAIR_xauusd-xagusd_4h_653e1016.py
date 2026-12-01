import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vent": (20, 200, "int"),
    "k_banda": (1.5, 4.0, "float"),
    "k_salida": (0.0, 1.5, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, n_vent, k_banda, k_salida, hold_max):
    # k_banda, k_salida y hold_max no participan en el cálculo de los
    # indicadores continuos (solo afectan a las señales), pero se declaran
    # para respetar el contrato de firma idéntica a PARAM_SPACE.
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    r = log_a - log_b
    media = r.rolling(window=n_vent, min_periods=n_vent).mean()
    sigma = r.rolling(window=n_vent, min_periods=n_vent).std()
    z = (r - media) / sigma
    sigma_mediana = sigma.rolling(window=n_vent * 2, min_periods=n_vent * 2).median()
    regimen_ok = sigma > sigma_mediana

    # Todo el bloque (r, media, desviación, z, filtro de régimen) se desplaza
    # una barra: la señal usada en la barra t solo conoce información
    # disponible hasta el cierre de la barra t-1.
    out = pd.DataFrame(index=df_a.index)
    out["r"] = r.shift(1)
    out["media"] = media.shift(1)
    out["sigma"] = sigma.shift(1)
    out["z"] = z.shift(1)
    out["sigma_mediana"] = sigma_mediana.shift(1)
    out["regimen_ok"] = regimen_ok.shift(1).fillna(False).astype(bool)

    return out


def generate_signals(df_a, df_b, n_vent, k_banda, k_salida, hold_max):
    ind = indicators(df_a, df_b, n_vent, k_banda, k_salida, hold_max)

    n = len(df_a)
    idx = df_a.index

    # Copias explícitas en arrays nuevos: nunca se muta el array subyacente
    # de un objeto pandas (eso es lo que provocaba el "read-only" del intento
    # anterior). Los arrays de salida se crean desde cero con np.zeros.
    z_arr = ind["z"].to_numpy(dtype="float64", copy=True)
    reg_arr = ind["regimen_ok"].to_numpy(dtype="bool", copy=True)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_arr[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if reg_arr[i] and zi < -k_banda:
                entradas_largo[i] = True
                position = 1
                bars_in_pos = 0
            elif reg_arr[i] and zi > k_banda:
                entradas_corto[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if zi > -k_salida or bars_in_pos >= hold_max:
                salidas_largo[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if zi < k_salida or bars_in_pos >= hold_max:
                salidas_corto[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto