import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (10, 60, "int"),        # ventana para retorno acumulado del spread y para vol relativa
    "z_ventana": (20, 200, "int"),     # ventana para media/desvest del spread (z-score)
    "z_entrada": (1.0, 3.0, "float"),  # umbral de entrada en desviaciones estandar
    "z_salida": (0.3, 1.5, "float"),   # umbral de salida por semi-reversion
    "vr_min": (1.0, 1.5, "float"),     # dislocacion minima de volatilidad relativa ndx/sp500
}

# Tenencia maxima fija en barras (no es parametro libre optimizable)
_MAX_HOLD = 30


def _alinear(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]
    return a, b


def indicators(df_a, df_b, ventana, umbral_z=None, ventana2=None, **_ignore):
    # Firma real de parametros (ver mas abajo generate_signals); se deja indicators
    # con la firma explicita completa igual que generate_signals para consistencia.
    raise NotImplementedError


def indicators(df_a, df_b, ventana, z_ventana, z_entrada, z_salida, vr_min):
    a, b = _alinear(df_a, df_b)

    ret_a = np.log(a["close"]).diff()
    ret_b = np.log(b["close"]).diff()

    spr = ret_a.rolling(ventana, min_periods=ventana).sum() - \
          ret_b.rolling(ventana, min_periods=ventana).sum()

    spr_media = spr.rolling(z_ventana, min_periods=z_ventana).mean()
    spr_std = spr.rolling(z_ventana, min_periods=z_ventana).std()

    z = (spr - spr_media) / spr_std.replace(0.0, np.nan)

    vol_a = ret_a.rolling(ventana, min_periods=ventana).std()
    vol_b = ret_b.rolling(ventana, min_periods=ventana).std()
    ratio_vol = vol_b / vol_a.replace(0.0, np.nan)

    out = pd.DataFrame({
        "ret_a": ret_a,
        "ret_b": ret_b,
        "spr": spr,
        "spr_media": spr_media,
        "spr_std": spr_std,
        "z": z,
        "vol_a": vol_a,
        "vol_b": vol_b,
        "ratio_vol": ratio_vol,
        "z_entrada": z_entrada,
        "z_salida": z_salida,
        "vr_min": vr_min,
    }, index=a.index)

    return out


def generate_signals(df_a, df_b, ventana, z_ventana, z_entrada, z_salida, vr_min):
    ind = indicators(df_a, df_b, ventana, z_ventana, z_entrada, z_salida, vr_min)

    z = ind["z"]
    ratio_vol = ind["ratio_vol"]

    dislocado = (ratio_vol >= vr_min).fillna(False)

    cond_entrada_largo = ((z <= -z_entrada) & dislocado).fillna(False)
    cond_entrada_corto = ((z >= z_entrada) & dislocado).fillna(False)

    # Salida por semi-reversion: el z-score vuelve a estar dentro de la banda
    # [-z_salida, z_salida], sin exigir de nuevo el filtro de dislocacion.
    cond_salida_por_reversion = (z.abs() <= z_salida).fillna(False)

    idx = ind.index
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    cel = cond_entrada_largo.to_numpy()
    cec = cond_entrada_corto.to_numpy()
    csr = cond_salida_por_reversion.to_numpy()

    pos = 0          # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if pos == 0:
            # Las dos condiciones son mutuamente excluyentes (z no puede ser
            # a la vez <= -z_entrada y >= z_entrada con z_entrada > 0), pero
            # se prioriza explicitamente para garantizar exclusividad.
            if cel[i] and not cec[i]:
                entradas_largo[i] = True
                pos = 1
                barras_en_pos = 0
            elif cec[i] and not cel[i]:
                entradas_corto[i] = True
                pos = -1
                barras_en_pos = 0
        elif pos == 1:
            barras_en_pos += 1
            if csr[i] or barras_en_pos >= _MAX_HOLD:
                salidas_largo[i] = True
                pos = 0
                barras_en_pos = 0
        elif pos == -1:
            barras_en_pos += 1
            if csr[i] or barras_en_pos >= _MAX_HOLD:
                salidas_corto[i] = True
                pos = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto