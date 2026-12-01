import numpy as np
import pandas as pd

PARAM_SPACE = {
    "atr_window": (5, 30, "int"),          # ventana del ATR usado para normalizar el rango de cada barra
    "ventana_media": (10, 100, "int"),     # ventana de la media móvil del log-ratio ndx/sp500
    "d_entrada": (0.2, 3.0, "float"),      # umbral de dislocación entre rangos normalizados para entrar
    "d_salida_frac": (0.1, 0.9, "float"),  # fracción de d_entrada que define el umbral de convergencia de salida
}


def _true_range(high, low, close):
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df_a, df_b, atr_window, ventana_media, d_entrada, d_salida_frac):
    high_a, low_a, close_a, open_a = df_a["high"], df_a["low"], df_a["close"], df_a["open"]
    high_b, low_b, close_b, open_b = df_b["high"], df_b["low"], df_b["close"], df_b["open"]

    # Rango verdadero de cada instrumento y su ATR (solo datos pasados y de la barra actual cerrada)
    tr_a = _true_range(high_a, low_a, close_a)
    tr_b = _true_range(high_b, low_b, close_b)

    atr_a = tr_a.rolling(atr_window).mean()
    atr_b = tr_b.rolling(atr_window).mean()

    # Rango normalizado por la propia volatilidad de cada instrumento
    rn_a = tr_a / atr_a
    rn_b = tr_b / atr_b
    diff_rn = rn_a - rn_b

    # Retorno propio de la barra del instrumento a (dirección de la expansión de rango)
    ret_bar_a = (close_a - open_a) / open_a

    # Log-ratio de precios y su media móvil (ancla de reversión del spread)
    log_ratio = np.log(close_a) - np.log(close_b)
    log_ratio_mean = log_ratio.rolling(ventana_media).mean()
    diff_series = log_ratio - log_ratio_mean

    d_salida_thr = d_entrada * d_salida_frac

    out = pd.DataFrame(index=df_a.index)
    out["tr_a"] = tr_a
    out["tr_b"] = tr_b
    out["atr_a"] = atr_a
    out["atr_b"] = atr_b
    out["rn_a"] = rn_a
    out["rn_b"] = rn_b
    out["diff_rn"] = diff_rn
    out["ret_bar_a"] = ret_bar_a
    out["log_ratio"] = log_ratio
    out["log_ratio_mean"] = log_ratio_mean
    out["diff_series"] = diff_series
    out["d_salida_thr"] = d_salida_thr
    return out


def generate_signals(df_a, df_b, atr_window, ventana_media, d_entrada, d_salida_frac):
    ind = indicators(df_a, df_b, atr_window, ventana_media, d_entrada, d_salida_frac)

    diff_rn = ind["diff_rn"]
    ret_bar_a = ind["ret_bar_a"]
    diff_series = ind["diff_series"]
    d_salida_thr = ind["d_salida_thr"]

    # --- Entradas: dislocación de rango a favor del ndx, dirección dada por el retorno de la barra ---
    cond_dislocacion = diff_rn > d_entrada
    raw_entry_long = cond_dislocacion & (ret_bar_a < 0)   # ndx se expandió a la baja -> spread barato -> largo
    raw_entry_short = cond_dislocacion & (ret_bar_a > 0)  # ndx se expandió al alza -> spread caro -> corto

    # --- Salidas: recuperación del log-ratio hacia su media (evento de cruce) ---
    diff_series_prev = diff_series.shift(1)
    cross_up = (diff_series_prev < 0) & (diff_series >= 0)
    cross_down = (diff_series_prev > 0) & (diff_series <= 0)

    # --- Salidas: convergencia de los rangos normalizados por debajo del umbral (evento de cruce) ---
    diff_rn_abs = diff_rn.abs()
    diff_rn_abs_prev = diff_rn_abs.shift(1)
    conv_cross = (diff_rn_abs_prev >= d_salida_thr) & (diff_rn_abs < d_salida_thr)

    raw_exit_long = cross_up | (conv_cross & (diff_series < 0))
    raw_exit_short = cross_down | (conv_cross & (diff_series > 0))

    raw_entry_long = raw_entry_long.fillna(False)
    raw_entry_short = raw_entry_short.fillna(False)
    raw_exit_long = raw_exit_long.fillna(False)
    raw_exit_short = raw_exit_short.fillna(False)

    # Exclusividad estricta entre las cuatro señales, por prioridad
    entry_long = raw_entry_long
    entry_short = raw_entry_short & ~entry_long
    exit_long = raw_exit_long & ~entry_long & ~entry_short
    exit_short = raw_exit_short & ~entry_long & ~entry_short & ~exit_long

    # Barras cerradas + desplazamiento de una barra antes de operar
    entry_long = entry_long.shift(1).fillna(False).astype(bool)
    exit_long = exit_long.shift(1).fillna(False).astype(bool)
    entry_short = entry_short.shift(1).fillna(False).astype(bool)
    exit_short = exit_short.shift(1).fillna(False).astype(bool)

    return entry_long, exit_long, entry_short, exit_short