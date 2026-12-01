import numpy as np
import pandas as pd

# Estrategia: reversión del spread log(audjpy) - log(gbpjpy) en 4h.
# "Largo" = largo audjpy / corto gbpjpy (comprar el spread).
# "Corto" = corto audjpy / largo gbpjpy (vender el spread).

PARAM_SPACE = {
    "ventana": (20, 120, "int"),          # ventana de la media/desv. del spread (barras 4h)
    "z_entrada": (1.0, 3.0, "float"),     # umbral de z-score para abrir posición
    "z_salida": (0.1, 1.5, "float"),      # umbral de z-score para cerrar posición
    "hold_max": (10, 150, "int"),         # barras máximas en posición antes de forzar salida
    "ventana_regimen": (30, 200, "int"),  # ventana de la mediana de la desv. (filtro de régimen)
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max, ventana_regimen):
    # df_a = audjpy, df_b = gbpjpy. Ambos comparten la pata corta en yen.
    spread = np.log(df_a["close"]) - np.log(df_b["close"])

    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std(ddof=0)
    z = (spread - media) / desv

    # Filtro de régimen: la desviación actual debe superar su propia mediana
    # histórica reciente, para evitar operar cuando el spread está "muerto".
    desv_mediana = desv.rolling(ventana_regimen, min_periods=ventana_regimen).median()
    regimen_activo = desv > desv_mediana

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "z": z,
            "desv_mediana": desv_mediana,
            "regimen_activo": regimen_activo.astype(float),
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max, ventana_regimen):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max, ventana_regimen)
    z = ind["z"]
    regimen_activo = ind["regimen_activo"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_held = 0

    z_vals = z.to_numpy()
    reg_vals = regimen_activo.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        regi = reg_vals[i]

        if np.isnan(zi) or np.isnan(regi):
            # Datos aún no disponibles (calentamiento de las ventanas rolling).
            continue

        if position == 0:
            if regi > 0.5 and zi < -z_entrada:
                entradas_largo.iloc[i] = True
                position = 1
                bars_held = 0
            elif regi > 0.5 and zi > z_entrada:
                entradas_corto.iloc[i] = True
                position = -1
                bars_held = 0
        else:
            bars_held += 1
            if position == 1:
                if abs(zi) < z_salida or bars_held >= hold_max:
                    salidas_largo.iloc[i] = True
                    position = 0
                    bars_held = 0
            elif position == -1:
                if abs(zi) < z_salida or bars_held >= hold_max:
                    salidas_corto.iloc[i] = True
                    position = 0
                    bars_held = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto