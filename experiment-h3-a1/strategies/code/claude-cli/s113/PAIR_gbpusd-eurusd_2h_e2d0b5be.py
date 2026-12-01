import numpy as np
import pandas as pd

# Instrumentos: df_a = gbpusd, df_b = eurusd (timeframe 2h)
#
# d = log(gbpusd) - log(eurusd)              -> nivel del cruce implícito euro-libra
# r = d - d.shift(vel_n)                     -> velocidad del spread (cambio en vel_n barras)
# z = (r - media_móvil(r)) / std_móvil(r)    -> desviación de esa velocidad respecto a su propio
#                                                comportamiento reciente (no del nivel del spread)
#
# Largo del spread  (comprar gbpusd, vender eurusd): z <= -z_in  (la libra se rezagó demasiado rápido)
# Corto del spread  (vender gbpusd, comprar eurusd): z >=  z_in  (la libra se adelantó demasiado rápido)
# Salida: |z| vuelve a cruzar z_out hacia cero, o se alcanzan hold_max barras en la posición.

PARAM_SPACE = {
    "vel_n": (1, 10, "int"),
    "ma_n": (20, 150, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 1.5, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, vel_n, ma_n, z_in, z_out, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    d = np.log(close_a) - np.log(close_b)
    r = d - d.shift(vel_n)
    media_r = r.rolling(ma_n).mean()
    std_r = r.rolling(ma_n).std()
    z = (r - media_r) / std_r

    out = pd.DataFrame(index=idx)
    out["d"] = d
    out["r"] = r
    out["media_r"] = media_r
    out["std_r"] = std_r
    out["z"] = z
    out["z_in"] = float(z_in)
    out["z_out"] = float(z_out)
    out["hold_max"] = int(hold_max)
    return out


def generate_signals(df_a, df_b, vel_n, ma_n, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, vel_n, ma_n, z_in, z_out, hold_max)
    idx = ind.index
    z = ind["z"].to_numpy()
    n = len(z)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    estado = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z[i]
        if not np.isfinite(zi):
            continue

        if estado == 0:
            if zi <= -z_in:
                entradas_largo[i] = True
                estado = 1
                barras_en_pos = 0
            elif zi >= z_in:
                entradas_corto[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            if zi >= -z_out or barras_en_pos >= hold_max:
                salidas_largo[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if zi <= z_out or barras_en_pos >= hold_max:
                salidas_corto[i] = True
                estado = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto