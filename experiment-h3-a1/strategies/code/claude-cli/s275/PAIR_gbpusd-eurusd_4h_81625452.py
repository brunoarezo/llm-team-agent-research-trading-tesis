import pandas as pd
import numpy as np

# Contrato de instrumentos: df_a = gbpusd, df_b = eurusd (ese es el orden en
# que se listan en la idea: "Instrumentos: gbpusd, eurusd").
# El cociente r(t) = gbpusd(t) / eurusd(t) es la pata dólar compartida.
# "Largo el spread" = comprar gbpusd (A) y vender eurusd (B).
# "Corto el spread" = vender gbpusd (A) y comprar eurusd (B).

PARAM_SPACE = {
    "ventana": (50, 300, "int"),        # ventana LARGA del ancla del cociente (SMA/STD)
    "z_entrada": (1.0, 3.0, "float"),   # umbral de z para abrir por dislocación
    "z_salida": (0.0, 1.5, "float"),    # umbral de z para cerrar por reversión a la media
    "z_stop": (2.5, 5.0, "float"),      # umbral de z para cortar si la dislocación se amplía
    "hold_max": (10, 120, "int"),       # barras máximas en posición (decaimiento temporal)
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, hold_max):
    close_a = df_a["close"]  # gbpusd
    close_b = df_b["close"]  # eurusd

    ratio = close_a / close_b
    media_ratio = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desvio_ratio = ratio.rolling(window=ventana, min_periods=ventana).std()
    z = (ratio - media_ratio) / desvio_ratio
    z_prev = z.shift(1)  # valor de la barra anterior, no del futuro

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media_ratio"] = media_ratio
    out["desvio_ratio"] = desvio_ratio
    out["z"] = z
    out["z_prev"] = z_prev
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, z_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, hold_max)
    z_vals = ind["z"].values
    zprev_vals = ind["z_prev"].values
    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        zpi = zprev_vals[i]
        if np.isnan(zi) or np.isnan(zpi):
            continue

        if posicion == 0:
            cond_largo = (zi < -z_entrada) and (zi > zpi)
            cond_corto = (zi > z_entrada) and (zi < zpi)
            if cond_largo and not cond_corto:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif cond_corto and not cond_largo:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir = (abs(zi) < z_salida) or (abs(zi) > z_stop) or (barras_en_posicion >= hold_max)
            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto