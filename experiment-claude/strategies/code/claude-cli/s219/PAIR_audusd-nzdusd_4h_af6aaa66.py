import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_media": (60, 240, "int"),      # ventana larga (SMA/STD) del ratio, en barras de 4h
    "n_corta": (5, 40, "int"),        # ventana corta para medir dispersión reciente
    "z_entrada": (1.0, 3.0, "float"), # umbral de z-score para abrir posición
    "z_salida": (0.0, 1.5, "float"),  # umbral de z-score para cerrar posición
    "hold_max": (20, 240, "int"),     # barras máximas en posición antes de forzar salida
}


def indicators(df_a, df_b, n_media, n_corta, z_entrada, z_salida, hold_max):
    # Ratio log entre AUDUSD (a) y NZDUSD (b) sobre barras cerradas.
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    r = (log_a - log_b).rename("r")

    media = r.rolling(window=n_media, min_periods=n_media).mean()
    std_media = r.rolling(window=n_media, min_periods=n_media).std(ddof=0)
    std_corta = r.rolling(window=n_corta, min_periods=n_corta).std(ddof=0)

    z = (r - media) / std_media

    dispersion_activa = std_corta > std_media

    out = pd.DataFrame(
        {
            "r": r,
            "media": media,
            "std_media": std_media,
            "std_corta": std_corta,
            "z": z,
            "dispersion_activa": dispersion_activa,
        },
        index=r.index,
    )
    return out


def generate_signals(df_a, df_b, n_media, n_corta, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, n_media, n_corta, z_entrada, z_salida, hold_max)
    z_vals = ind["z"].to_numpy(copy=True)
    disp_vals = ind["dispersion_activa"].to_numpy(copy=True)

    n = len(ind)
    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_position = 0

    for i in range(n):
        zi = z_vals[i]
        di = disp_vals[i]

        if not np.isfinite(zi):
            continue

        if position == 0:
            if di and zi < -z_entrada:
                entradas_largo_arr[i] = True
                position = 1
                bars_in_position = 0
            elif di and zi > z_entrada:
                entradas_corto_arr[i] = True
                position = -1
                bars_in_position = 0
        else:
            bars_in_position += 1
            if position == 1:
                if abs(zi) < z_salida or bars_in_position >= hold_max:
                    salidas_largo_arr[i] = True
                    position = 0
                    bars_in_position = 0
            elif position == -1:
                if abs(zi) < z_salida or bars_in_position >= hold_max:
                    salidas_corto_arr[i] = True
                    position = 0
                    bars_in_position = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=ind.index, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo_arr, index=ind.index, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto_arr, index=ind.index, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto_arr, index=ind.index, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto