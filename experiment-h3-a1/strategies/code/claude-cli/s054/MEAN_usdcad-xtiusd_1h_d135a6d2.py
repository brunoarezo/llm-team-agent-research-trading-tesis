import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_ret": (5, 30, "int"),
    "ventana_vol": (250, 750, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "stop_z": (2.5, 5.0, "float"),
    "barras_max": (10, 48, "int"),
}


def indicators(df_a, df_b, ventana_ret, ventana_vol, umbral_z, stop_z, barras_max):
    ventana_ret = int(ventana_ret)
    ventana_vol = int(ventana_vol)
    barras_max = int(barras_max)

    ret_a = df_a["close"].pct_change()
    ret_b = df_b["close"].pct_change()

    cum_ret_a = df_a["close"] / df_a["close"].shift(ventana_ret) - 1.0
    cum_ret_b = df_b["close"] / df_b["close"].shift(ventana_ret) - 1.0

    std_a = ret_a.rolling(ventana_vol, min_periods=ventana_vol).std()
    std_b = ret_b.rolling(ventana_vol, min_periods=ventana_vol).std()

    z_a = cum_ret_a / (std_a * math.sqrt(ventana_ret))
    z_b = cum_ret_b / (std_b * math.sqrt(ventana_ret))

    # d = z_usdcad + z_xti (df_a = usdcad, df_b = xtiusd), en equilibrio d ~ 0
    d = z_a + z_b

    # volatilidad realizada 24h del crudo (df_b = xtiusd) y su mediana movil de 500 barras
    vol_24h = ret_b.rolling(24, min_periods=24).std()
    vol_24h_mediana = vol_24h.rolling(ventana_vol, min_periods=ventana_vol).median()

    out = pd.DataFrame(index=df_a.index)
    out["z_usdcad"] = z_a
    out["z_xti"] = z_b
    out["d"] = d
    out["vol_24h_xti"] = vol_24h
    out["vol_24h_xti_mediana"] = vol_24h_mediana
    out["vol_filtro_ok"] = vol_24h > vol_24h_mediana
    return out


def generate_signals(df_a, df_b, ventana_ret, ventana_vol, umbral_z, stop_z, barras_max):
    ventana_ret = int(ventana_ret)
    ventana_vol = int(ventana_vol)
    barras_max = int(barras_max)

    ind = indicators(df_a, df_b, ventana_ret, ventana_vol, umbral_z, stop_z, barras_max)
    d = ind["d"]
    vol_ok = ind["vol_filtro_ok"].fillna(False)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valido = d.notna() & vol_ok

    # Señales crudas de entrada (spread barato -> largo; spread caro -> corto)
    entrada_larga_cruda = valido & (d < -umbral_z)
    entrada_corta_cruda = valido & (d > umbral_z)

    # Estado de posición para simular gestion de entrada/salida barra a barra,
    # sin usar informacion futura: solo datos hasta la barra actual.
    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    d_vals = d.values
    entrada_larga_vals = entrada_larga_cruda.values
    entrada_corta_vals = entrada_corta_cruda.values

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        dv = d_vals[i]
        dv_valida = not np.isnan(dv)

        if posicion == 0:
            if dv_valida and entrada_larga_vals[i]:
                el[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif dv_valida and entrada_corta_vals[i]:
                ec[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            salir = False
            if dv_valida and dv >= 0.0:
                salir = True
            elif dv_valida and dv < -stop_z:
                salir = True
            elif barras_en_posicion >= barras_max:
                salir = True
            if salir:
                sl[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            salir = False
            if dv_valida and dv <= 0.0:
                salir = True
            elif dv_valida and dv > stop_z:
                salir = True
            elif barras_en_posicion >= barras_max:
                salir = True
            if salir:
                sc[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(el, index=idx)
    salidas_largo = pd.Series(sl, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_corto = pd.Series(sc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto