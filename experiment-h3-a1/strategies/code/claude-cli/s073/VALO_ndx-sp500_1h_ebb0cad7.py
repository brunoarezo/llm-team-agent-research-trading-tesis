import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dif_umbral": (0.0005, 0.03, "float"),
    "hora_cierre": (14, 22, "int"),
    "hora_apertura": (6, 13, "int"),
    "max_hold_bars": (4, 40, "int"),
}


def indicators(df_a, df_b, dif_umbral, hora_cierre, hora_apertura, max_hold_bars):
    # Alinear ambos marcos por marca temporal común (solo barras que existen en los dos)
    idx = df_a.index.intersection(df_b.index).sort_values()
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    dia = idx.normalize()

    # Apertura de la sesión de contado en curso para cada barra (primera barra del día,
    # ya conocida en el momento de la barra actual: no mira al futuro)
    apertura_sesion_a = a["open"].groupby(dia).transform("first")
    apertura_sesion_b = b["open"].groupby(dia).transform("first")

    ret_sesion_ndx = a["close"] / apertura_sesion_a - 1.0
    ret_sesion_sp500 = b["close"] / apertura_sesion_b - 1.0
    diff_relativo = ret_sesion_ndx - ret_sesion_sp500

    es_cierre_sesion = (idx.hour == hora_cierre).astype(float)
    es_apertura_sesion = (idx.hour == hora_apertura).astype(float)

    out = pd.DataFrame(index=idx)
    out["ret_sesion_ndx"] = ret_sesion_ndx
    out["ret_sesion_sp500"] = ret_sesion_sp500
    out["diff_relativo"] = diff_relativo
    out["es_cierre_sesion"] = pd.Series(es_cierre_sesion, index=idx)
    out["es_apertura_sesion"] = pd.Series(es_apertura_sesion, index=idx)
    return out


def generate_signals(df_a, df_b, dif_umbral, hora_cierre, hora_apertura, max_hold_bars):
    ind = indicators(df_a, df_b, dif_umbral, hora_cierre, hora_apertura, max_hold_bars)
    idx = ind.index
    n = len(idx)

    es_cierre = ind["es_cierre_sesion"].to_numpy(copy=True) > 0.5
    es_apertura = ind["es_apertura_sesion"].to_numpy(copy=True) > 0.5
    diff_relativo = ind["diff_relativo"].to_numpy(copy=True)

    condicion_barata = diff_relativo < (-dif_umbral)
    entrada_bruta = es_cierre & condicion_barata
    entrada_bruta = np.where(np.isnan(diff_relativo), False, entrada_bruta)

    entradas_largo = pd.Series(entrada_bruta, index=idx).fillna(False).astype(bool)

    # Barras transcurridas desde la última entrada (solo mirando hacia atrás)
    posiciones = np.arange(n, dtype=float)
    marca_entrada = np.where(entradas_largo.to_numpy(copy=True), posiciones, np.nan)
    ultima_entrada = pd.Series(marca_entrada, index=idx).ffill()
    hay_entrada_previa = ultima_entrada.notna().to_numpy(copy=True)

    barras_desde_entrada = posiciones - ultima_entrada.to_numpy(copy=True)

    salida_por_apertura = es_apertura & hay_entrada_previa
    salida_por_tiempo = hay_entrada_previa & (barras_desde_entrada >= float(max_hold_bars))

    salida_bruta = salida_por_apertura | salida_por_tiempo
    # nunca coincidir con la propia barra de entrada
    salida_bruta = salida_bruta & (~entradas_largo.to_numpy(copy=True))

    salidas_largo = pd.Series(salida_bruta, index=idx).fillna(False).astype(bool)

    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto