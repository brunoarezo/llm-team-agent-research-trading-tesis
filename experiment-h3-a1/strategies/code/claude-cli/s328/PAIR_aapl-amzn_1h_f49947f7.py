import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std()

    z = (log_ratio - media) / desv

    ventana_completa = log_ratio.rolling(window=ventana, min_periods=ventana).count() >= ventana

    out = pd.DataFrame(index=log_ratio.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["ventana_completa"] = ventana_completa
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, z_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, hold_max)
    z = ind["z"]
    ventana_completa = ind["ventana_completa"]

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    # Detectar última barra de cada sesión (cambio de día calendario en el índice)
    dias = pd.Series(idx.date, index=idx)
    ultima_barra_sesion = dias.ne(dias.shift(-1))
    ultima_barra_sesion = ultima_barra_sesion.fillna(True)

    z_vals = z.to_numpy()
    ventana_ok = ventana_completa.to_numpy()
    ultima_barra = ultima_barra_sesion.to_numpy()

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        valido = ventana_ok[i] and not np.isnan(zi)

        if posicion != 0:
            barras_en_pos += 1
            salir = False
            if valido:
                if abs(zi) < z_salida:
                    salir = True
                elif abs(zi) > z_stop:
                    salir = True
            if barras_en_pos >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    sal_l[i] = True
                else:
                    sal_c[i] = True
                posicion = 0
                barras_en_pos = 0
            continue

        # Plana: evaluar entrada, salvo en la última barra de la sesión
        if valido and not ultima_barra[i]:
            if zi < -z_entrada:
                ent_l[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > z_entrada:
                ent_c[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_l, index=idx)
    salidas_largo = pd.Series(sal_l, index=idx)
    entradas_corto = pd.Series(ent_c, index=idx)
    salidas_corto = pd.Series(sal_c, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto