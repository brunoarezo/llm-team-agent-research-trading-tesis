import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.15, 1.2, "float"),
    "k_vol": (1.2, 4.0, "float"),
    "hold_max": (5, 80, "int"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, k_vol, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    vol_mediana = desv.rolling(250, min_periods=1).median()
    filtro_vol_ok = desv <= (k_vol * vol_mediana)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_mediana"] = vol_mediana
    out["filtro_vol_ok"] = filtro_vol_ok
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, k_vol, hold_max):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, k_vol, hold_max)
    z = ind["z"]
    filtro_ok = ind["filtro_vol_ok"].fillna(False)

    n = len(z)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_prev = z.shift(1)

    valid = z.notna() & z_prev.notna()

    # Entrada largo spread: z cruza hacia abajo por debajo de -z_in
    # (estaba por encima de -z_in en la barra previa, ahora por debajo)
    cond_entrada_largo = valid & filtro_ok & (z < -z_in) & (z_prev >= -z_in)

    # Entrada corto spread: z cruza hacia arriba por encima de +z_in
    cond_entrada_corto = valid & filtro_ok & (z > z_in) & (z_prev <= z_in)

    # Salidas por umbral de reversión o por extremo de stop
    cond_salida_umbral = z.notna() & ((z.abs() < z_out) | (z.abs() > 4.0))

    # Simulación secuencial de estado para aplicar hold_max y exclusividad
    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    cond_el = cond_entrada_largo.values
    cond_ec = cond_entrada_corto.values
    cond_su = cond_salida_umbral.values

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if posicion == 0:
            if cond_el[i]:
                posicion = 1
                barras_en_pos = 0
                el[i] = True
            elif cond_ec[i]:
                posicion = -1
                barras_en_pos = 0
                ec[i] = True
        elif posicion == 1:
            barras_en_pos += 1
            if cond_su[i] or barras_en_pos >= hold_max:
                sl[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if cond_su[i] or barras_en_pos >= hold_max:
                sc[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=idx)
    salidas_largo = pd.Series(sl, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_corto = pd.Series(sc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto