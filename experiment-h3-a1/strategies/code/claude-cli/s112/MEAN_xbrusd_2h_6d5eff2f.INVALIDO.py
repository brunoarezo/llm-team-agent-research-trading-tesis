import numpy as np
import pandas as pd

PARAM_SPACE = {
    "caida_n": (5, 30, "int"),     # ventana de la caida acumulada reciente
    "caida_k": (1.0, 4.0, "float"),# multiplicador de la desviacion tipica para calificar la caida de "extrema"
    "vol_n": (10, 60, "int"),      # ventana para la volatilidad de referencia y el rango base (proxy del spread Brent-WTI)
    "trend_n": (30, 120, "int"),   # ventana de la estructura previa a la caida (tendencia no rota)
    "hold_max": (5, 40, "int"),    # barras maximas en posicion
}


def indicators(df, caida_n, caida_k, vol_n, trend_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret = close.pct_change()

    # Retorno acumulado de las ultimas caida_n barras (solo datos pasados/actuales).
    cum_ret_n = close / close.shift(caida_n) - 1.0

    # Volatilidad de referencia de vol_n barras, escalada a horizonte caida_n
    # para comparar magnitudes homogeneas (retorno acumulado vs desviacion acumulada).
    vol_std = ret.rolling(vol_n).std()
    drop_threshold = -caida_k * vol_std * np.sqrt(float(caida_n))

    # Estructura previa a la caida: media de trend_n barras, tomada ANTES de que
    # empezara la ventana de caida (se desplaza caida_n barras hacia atras), para
    # que la propia caida no contamine el nivel de estructura contra el que se compara.
    trend_ma = close.rolling(trend_n).mean().shift(caida_n)

    # Proxy del diferencial Brent-WTI (estructura de plazos) usando solo la propia
    # serie: rango intrabarra relativo. Un ensanchamiento del rango reciente frente
    # a su base historica se interpreta como tension fisica creciente (equivalente
    # a una prima Brent-WTI en expansion), condicion bajo la cual una caida brusca
    # es mas probablemente una liquidacion financiera que revierte.
    range_pct = (high - low) / close
    recent_range = range_pct.rolling(caida_n).mean()
    baseline_range = range_pct.rolling(vol_n).mean()
    tension_ratio = recent_range / baseline_range

    # Nivel de referencia para la salida: media de caida_n barras previa a la
    # ventana de caida (el nivel "pre-crash" que hay que recuperar).
    pre_crash_mean = close.rolling(caida_n).mean().shift(caida_n)

    out = pd.DataFrame(index=df.index)
    out["cum_ret_n"] = cum_ret_n
    out["vol_std"] = vol_std
    out["drop_threshold"] = drop_threshold
    out["trend_ma"] = trend_ma
    out["tension_ratio"] = tension_ratio
    out["pre_crash_mean"] = pre_crash_mean
    return out


def generate_signals(df, caida_n, caida_k, vol_n, trend_n, hold_max):
    ind = indicators(df, caida_n, caida_k, vol_n, trend_n, hold_max)
    close = df["close"]

    # Caida extrema: retorno acumulado por debajo de -k desviaciones tipicas
    # escaladas al horizonte de la caida.
    drop_condition = ind["cum_ret_n"] < ind["drop_threshold"]

    # La estructura previa a la caida no esta rota: el precio sigue por encima
    # del nivel de tendencia calculado ANTES de que empezara la caida (evita la
    # contradiccion de comparar el precio contra una media ya arrastrada por la
    # propia caida, que era la causa de que la senal no disparara nunca).
    structure_intact = close > ind["trend_ma"]

    # Filtro de tension fisica: el rango reciente esta expandido respecto a su
    # base historica (proxy de un diferencial Brent-WTI ensanchado).
    tension_filter = ind["tension_ratio"] > 1.0

    entries = (drop_condition & structure_intact & tension_filter).fillna(False)
    entries = entries.astype(bool)

    # Salida por recuperacion: el precio vuelve a superar el nivel medio previo
    # a la caida.
    recovery_exit = (close >= ind["pre_crash_mean"]).fillna(False)

    # Salida por tiempo maximo en posicion: se cuentan las barras transcurridas
    # desde la ultima senal de entrada (solo con informacion pasada/actual).
    entry_num = entries.cumsum()
    bars_since_entry = df.groupby(entry_num).cumcount()
    hold_exit = (entry_num > 0) & (bars_since_entry >= hold_max)

    exits = (recovery_exit | hold_exit).fillna(False)
    exits = exits.astype(bool)

    return entries, exits