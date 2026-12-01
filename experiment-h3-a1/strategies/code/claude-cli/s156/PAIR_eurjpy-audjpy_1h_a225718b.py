import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "tick_mult": (1.2, 4.0, "float"),
}

# Constantes fijas (no son parámetros libres: no se tunean, solo sirven de
# infraestructura del filtro de régimen y del tope de mantenimiento).
_VOL_WINDOW = 500     # barras sobre las que se mide el decil superior de sigma
_VOL_QUANTILE = 0.90  # decil superior: régimen del diferencial "roto"
_HOLD_MAX_BARS = 24   # tope de mantenimiento: la reversión es de horas, no de días


def indicators(df_a, df_b, ventana, z_entry, z_exit, z_stop, tick_mult):
    a, b = df_a.align(df_b, join="inner")

    log_a = np.log(a["close"])
    log_b = np.log(b["close"])
    resid = log_a - log_b

    media = resid.rolling(ventana, min_periods=ventana).mean()
    sigma = resid.rolling(ventana, min_periods=ventana).std()
    sigma_safe = sigma.replace(0.0, np.nan)
    z = (resid - media) / sigma_safe

    vol_a = a["volume"]
    vol_b = b["volume"]
    vol_a_media = vol_a.rolling(ventana, min_periods=ventana).mean()
    vol_b_media = vol_b.rolling(ventana, min_periods=ventana).mean()
    vol_a_ratio = vol_a / vol_a_media.replace(0.0, np.nan)
    vol_b_ratio = vol_b / vol_b_media.replace(0.0, np.nan)
    tick_spike = (vol_a_ratio >= tick_mult) | (vol_b_ratio >= tick_mult)

    # Filtro de régimen: no operar reversión si la propia volatilidad del
    # residuo está en su decil superior reciente (está redefiniendo nivel).
    sigma_umbral = sigma.rolling(_VOL_WINDOW, min_periods=ventana).quantile(_VOL_QUANTILE)
    regimen_estable = sigma <= sigma_umbral

    # Exclusión del hueco de fin de semana: lunes y las dos primeras barras
    # de cada lunes (desajuste de cotización, no flujo real).
    tmp = pd.DataFrame(index=a.index)
    tmp["dia"] = a.index.normalize()
    orden_en_dia = tmp.groupby("dia").cumcount()
    es_lunes = pd.Series(a.index.dayofweek == 0, index=a.index)
    excluir_apertura_lunes = es_lunes & (orden_en_dia < 2)

    resultado = pd.DataFrame(
        {
            "resid": resid,
            "media": media,
            "sigma": sigma,
            "z": z,
            "vol_a_ratio": vol_a_ratio,
            "vol_b_ratio": vol_b_ratio,
            "tick_spike": tick_spike,
            "sigma_umbral": sigma_umbral,
            "regimen_estable": regimen_estable,
            "excluir_apertura_lunes": excluir_apertura_lunes,
        },
        index=a.index,
    )
    return resultado


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, z_stop, tick_mult):
    ind = indicators(df_a, df_b, ventana, z_entry, z_exit, z_stop, tick_mult)

    z = ind["z"]
    condicion_base = ind["tick_spike"] & ind["regimen_estable"] & (~ind["excluir_apertura_lunes"])

    spread_barato = (z < -z_entry) & condicion_base  # largo spread: comprar A / vender B
    spread_caro = (z > z_entry) & condicion_base      # corto spread: vender A / comprar B

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    barato_vals = spread_barato.to_numpy()
    caro_vals = spread_caro.to_numpy()

    posicion = 0       # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        hay_z = not np.isnan(zi)

        if posicion == 1:
            barras_en_pos += 1
            cerrar = False
            if hay_z:
                if abs(zi) <= z_exit:
                    cerrar = True
                elif zi <= -z_stop:
                    cerrar = True
            if barras_en_pos >= _HOLD_MAX_BARS:
                cerrar = True
            if cerrar:
                salidas_largo.iat[i] = True
                posicion = 0
                barras_en_pos = 0
            continue

        if posicion == -1:
            barras_en_pos += 1
            cerrar = False
            if hay_z:
                if abs(zi) <= z_exit:
                    cerrar = True
                elif zi >= z_stop:
                    cerrar = True
            if barras_en_pos >= _HOLD_MAX_BARS:
                cerrar = True
            if cerrar:
                salidas_corto.iat[i] = True
                posicion = 0
                barras_en_pos = 0
            continue

        if hay_z:
            if barato_vals[i]:
                entradas_largo.iat[i] = True
                posicion = 1
                barras_en_pos = 0
            elif caro_vals[i]:
                entradas_corto.iat[i] = True
                posicion = -1
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto