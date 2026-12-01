import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (10, 80, "int"),     # barras para el retorno logarítmico acumulado
    "vent_z": (100, 400, "int"),    # barras (cerradas) para media/desv. del diferencial
    "umbral_z": (1.0, 3.0, "float"),  # umbral de dislocación en desviaciones típicas
}

# Horas UTC fijas del contexto de la idea: cierre de sesión asiática y cierre americana.
# El grid de 2h más cercano a 07:00 UTC es la barra que abre a las 06:00 UTC.
_ASIAN_CLOSE_HOUR = 6
_AMERICAN_CLOSE_HOUR = 20


def _cum_log_return(close, ventana):
    log_close = np.log(close)
    return log_close - log_close.shift(ventana)


def indicators(df_a, df_b, ventana, vent_z, umbral_z):
    close_a = df_a["close"]
    close_b = df_b["close"]

    cum_ret_a = _cum_log_return(close_a, ventana)
    cum_ret_b = _cum_log_return(close_b, ventana)

    diff_ret = (cum_ret_a - cum_ret_b).reindex(df_a.index)

    # Media y desviación del diferencial calculadas SOLO con barras ya cerradas
    # (se excluye la barra actual desplazando una posición antes de la ventana móvil).
    mean_diff = diff_ret.shift(1).rolling(vent_z, min_periods=vent_z).mean()
    std_diff = diff_ret.shift(1).rolling(vent_z, min_periods=vent_z).std()

    zscore = (diff_ret - mean_diff) / std_diff
    zscore = zscore.replace([np.inf, -np.inf], np.nan)

    hour = pd.Series(df_a.index.hour, index=df_a.index)
    is_asian_close = hour == _ASIAN_CLOSE_HOUR
    is_american_close = hour == _AMERICAN_CLOSE_HOUR

    out = pd.DataFrame(index=df_a.index)
    out["cum_ret_a"] = cum_ret_a
    out["cum_ret_b"] = cum_ret_b
    out["diff_ret"] = diff_ret
    out["mean_diff"] = mean_diff
    out["std_diff"] = std_diff
    out["zscore"] = zscore
    out["is_asian_close"] = is_asian_close
    out["is_american_close"] = is_american_close
    return out


def generate_signals(df_a, df_b, ventana, vent_z, umbral_z):
    ind = indicators(df_a, df_b, ventana, vent_z, umbral_z)

    diff_ret = ind["diff_ret"]
    diff_prev = diff_ret.shift(1)
    zscore = ind["zscore"]
    is_asian_close = ind["is_asian_close"]
    is_american_close = ind["is_american_close"]

    valid = diff_ret.notna() & diff_prev.notna() & zscore.notna()

    # Cruce de cero del diferencial de retornos acumulados (sin usar datos futuros:
    # compara la barra actual con la anterior, ambas ya cerradas).
    cross_up = (diff_prev < 0) & (diff_ret >= 0)
    cross_down = (diff_prev > 0) & (diff_ret <= 0)

    # Disparo de entrada solo en la barra que cierra la sesión asiática, y solo si
    # la dislocación (z-score) supera el umbral en la dirección correspondiente.
    raw_entrada_largo = valid & is_asian_close & (zscore < -umbral_z)
    raw_entrada_corto = valid & is_asian_close & (zscore > umbral_z)

    raw_salida_largo = (cross_up | is_american_close) & diff_ret.notna()
    raw_salida_corto = (cross_down | is_american_close) & diff_ret.notna()

    raw_entrada_largo = raw_entrada_largo.fillna(False)
    raw_entrada_corto = raw_entrada_corto.fillna(False)
    raw_salida_largo = raw_salida_largo.fillna(False)
    raw_salida_corto = raw_salida_corto.fillna(False)

    # Se fuerza exclusión mutua estricta entre las cuatro series con una prioridad
    # fija: entrada largo > entrada corto > salida largo > salida corto.
    entradas_largo = raw_entrada_largo
    entradas_corto = raw_entrada_corto & ~entradas_largo
    salidas_largo = raw_salida_largo & ~entradas_largo & ~entradas_corto
    salidas_corto = raw_salida_corto & ~entradas_largo & ~entradas_corto & ~salidas_largo

    return (
        entradas_largo.astype(bool),
        salidas_largo.astype(bool),
        entradas_corto.astype(bool),
        salidas_corto.astype(bool),
    )