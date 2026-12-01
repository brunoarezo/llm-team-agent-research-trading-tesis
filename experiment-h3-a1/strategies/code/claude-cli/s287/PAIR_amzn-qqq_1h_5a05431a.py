import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)
    media = r.rolling(ventana, min_periods=ventana).mean()
    desv = r.rolling(ventana, min_periods=ventana).std()

    z = (r - media) / desv.replace(0.0, np.nan)

    # Datos cerrados hasta la barra anterior: todo desplazado un periodo.
    r_prev = r.shift(1)
    z_prev = z.shift(1)

    # Condición de "no comprar/vender en caída/subida libre intrabarra":
    # la barra previa de amzn cerró por encima de su mínimo (o por debajo de su máximo).
    close_above_low_prev = (df_a["close"] > df_a["low"]).shift(1)
    close_below_high_prev = (df_a["close"] < df_a["high"]).shift(1)

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["r_prev"] = r_prev
    out["z_prev"] = z_prev
    out["close_above_low_prev"] = close_above_low_prev
    out["close_below_high_prev"] = close_below_high_prev
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, z_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, hold_max)
    z_prev = ind["z_prev"]
    close_above_low_prev = ind["close_above_low_prev"].fillna(False)
    close_below_high_prev = ind["close_below_high_prev"].fillna(False)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z_prev.to_numpy()
    cal_ok = close_above_low_prev.to_numpy()
    cah_ok = close_below_high_prev.to_numpy()

    en_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    en_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        z = z_vals[i]
        if np.isnan(z):
            posicion_actualizada = False
        else:
            posicion_actualizada = True

        if posicion == 1:
            barras_en_pos += 1
            salir = False
            if posicion_actualizada:
                if abs(z) < z_salida:
                    salir = True
                elif abs(z) > z_stop:
                    salir = True
            if not salir and barras_en_pos >= hold_max:
                salir = True
            if salir:
                sal_l[i] = True
                posicion = 0
                barras_en_pos = 0
                # Evaluar reentrada inmediata en dirección contraria solo si
                # la reversión ya se salió antes de considerar nueva entrada;
                # una barra que gira directo de largo a corto primero cierra.
                if posicion_actualizada and z > z_entrada and cah_ok[i]:
                    en_c[i] = True
                    posicion = -1
                    barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir = False
            if posicion_actualizada:
                if abs(z) < z_salida:
                    salir = True
                elif abs(z) > z_stop:
                    salir = True
            if not salir and barras_en_pos >= hold_max:
                salir = True
            if salir:
                sal_c[i] = True
                posicion = 0
                barras_en_pos = 0
                if posicion_actualizada and z < -z_entrada and cal_ok[i]:
                    en_l[i] = True
                    posicion = 1
                    barras_en_pos = 0
        else:
            if posicion_actualizada:
                if z < -z_entrada and cal_ok[i]:
                    en_l[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif z > z_entrada and cah_ok[i]:
                    en_c[i] = True
                    posicion = -1
                    barras_en_pos = 0

    entradas_largo[:] = en_l
    salidas_largo[:] = sal_l
    entradas_corto[:] = en_c
    salidas_corto[:] = sal_c

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto