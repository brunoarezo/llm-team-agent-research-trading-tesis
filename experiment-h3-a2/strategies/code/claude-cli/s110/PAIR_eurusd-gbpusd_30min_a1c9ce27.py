import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),        # ventana larga para media/desviacion del log-ratio
    "z_entrada": (1.0, 3.0, "float"),   # umbral de z-score para entrar
    "z_salida": (0.0, 1.5, "float"),    # umbral de z-score para salir (reversion a la media)
    "hold_max": (10, 120, "int"),       # barras maximas en posicion (30min -> 5h a 60h aprox)
    "vol_ventana": (500, 3000, "int"),  # barras para la mediana anual de volatilidad del residuo
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max, vol_ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    log_ratio = log_a - log_b
    media = log_ratio.rolling(ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(ventana, min_periods=ventana).std()
    z = (log_ratio - media) / desv

    # regimen de volatilidad: solo operar cuando la desviacion del residuo
    # esta por encima de su mediana de largo plazo (evita ruido sub-costo)
    vol_mediana = desv.rolling(vol_ventana, min_periods=vol_ventana).median()
    vol_ok = desv > vol_mediana

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media": media,
            "desv": desv,
            "z": z,
            "vol_mediana": vol_mediana,
            "vol_ok": vol_ok,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max, vol_ventana):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max, vol_ventana)

    z_vals = ind["z"].to_numpy()
    vol_vals = ind["vol_ok"].to_numpy()
    n = len(z_vals)

    idx = df_a.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread (largo A / corto B), -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        voli = vol_vals[i]
        zi_valid = not np.isnan(zi)

        if position == 1:
            bars_in_pos += 1
            if (zi_valid and abs(zi) < z_salida) or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
            continue

        if position == -1:
            bars_in_pos += 1
            if (zi_valid and abs(zi) < z_salida) or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0
            continue

        # position == 0: buscar entrada, solo con residuo suficientemente volatil
        if zi_valid and bool(voli):
            if zi < -z_entrada:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_entrada:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto