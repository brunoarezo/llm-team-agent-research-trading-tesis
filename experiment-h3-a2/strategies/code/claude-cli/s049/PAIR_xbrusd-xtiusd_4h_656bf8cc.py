import numpy as np
import pandas as pd


PARAM_SPACE = {
    "ventana": (10, 120, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "factor_asimetria": (1.2, 3.5, "float"),
    "extra_stop": (0.5, 3.0, "float"),
    "m_max_barras": (5, 40, "int"),
}


def _alinear(df_a, df_b):
    idx = df_a.index.intersection(df_b.index).sort_values()
    return df_a.loc[idx], df_b.loc[idx], idx


def _bars_since(flag):
    # Nº de barras desde la última vez que 'flag' fue True, usando solo
    # información pasada (ffill es causal: solo propaga hacia adelante
    # valores ya conocidos, nunca del futuro).
    posiciones = np.arange(len(flag), dtype=float)
    marca = np.where(flag.values, posiciones, np.nan)
    ultima = pd.Series(marca, index=flag.index).ffill()
    return pd.Series(posiciones, index=flag.index) - ultima


def indicators(df_a, df_b, ventana, umbral_z, factor_asimetria, extra_stop, m_max_barras):
    a, b, idx = _alinear(df_a, df_b)

    log_a = np.log(a["close"])
    log_b = np.log(b["close"])
    spread = log_a - log_b

    spread_media = spread.rolling(ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(ventana, min_periods=ventana).std()
    zscore = (spread - spread_media) / spread_std.replace(0.0, np.nan)

    ret_a = log_a.diff()
    ret_b = log_b.diff()
    eps = 1e-12
    abs_ret = pd.concat([ret_a.abs(), ret_b.abs()], axis=1)
    ret_max = abs_ret.max(axis=1)
    ret_min = abs_ret.min(axis=1)
    asimetria_ratio = ret_max / (ret_min + eps)

    z_stop = umbral_z + extra_stop

    out = pd.DataFrame(index=idx)
    out["log_xbrusd"] = log_a
    out["log_xtiusd"] = log_b
    out["spread"] = spread
    out["spread_media"] = spread_media
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["ret_xbrusd"] = ret_a
    out["ret_xtiusd"] = ret_b
    out["asimetria_ratio"] = asimetria_ratio
    out["z_stop"] = z_stop
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, factor_asimetria, extra_stop, m_max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_z, factor_asimetria, extra_stop, m_max_barras)
    z = ind["zscore"]
    asim = ind["asimetria_ratio"]
    z_stop = umbral_z + extra_stop

    filtro_shock = asim >= factor_asimetria

    # Entradas: spread barato -> largo spread; spread caro -> corto spread.
    # Mutuamente excluyentes por construcción (umbral_z > 0, no puede
    # cumplirse z < -umbral_z y z > umbral_z a la vez).
    entradas_largo = (z < -umbral_z) & filtro_shock
    entradas_corto = (z > umbral_z) & filtro_shock

    # Tiempo transcurrido desde la última entrada de cada tipo. En la propia
    # barra de entrada el contador vale 0, así que nunca coincide con el
    # umbral m_max_barras (mínimo 5) el mismo día que se abre la posición.
    bars_since_largo = _bars_since(entradas_largo)
    bars_since_corto = _bars_since(entradas_corto)
    salida_tiempo_largo = bars_since_largo >= m_max_barras
    salida_tiempo_corto = bars_since_corto >= m_max_barras

    # Convergencia: el z-score cruza cero.
    salida_cruce_largo = z >= 0
    salida_cruce_corto = z < 0

    # Stop estructural: el diferencial se ha desviado más allá de z_stop,
    # señal de cambio de logística/calidad en vez de dislocación temporal.
    # Se excluye explícitamente la propia barra de entrada (~entradas_*)
    # para que nunca coincida con la entrada correspondiente.
    salida_stop_largo = (z <= -z_stop) & (~entradas_largo)
    salida_stop_corto = (z >= z_stop) & (~entradas_corto)

    salidas_largo = salida_cruce_largo | salida_stop_largo | salida_tiempo_largo
    salidas_corto = salida_cruce_corto | salida_stop_corto | salida_tiempo_corto

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto