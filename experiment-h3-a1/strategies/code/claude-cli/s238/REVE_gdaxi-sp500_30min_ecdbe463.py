import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Dislocación del componente europeo tras el cierre de contado
# Spread GDAXI - SP500, reversión de tramo corto normalizada por volatilidad.
#
# df_a = gdaxi (DAX), df_b = sp500 (S&P500)
#
# Ventana horaria fija (no es parámetro libre: es un hecho de calendario de
# mercado, no algo a optimizar): entre el cierre de contado de Fráncfort y
# el cierre de Nueva York, en referencia UTC aproximada:
#   - Cierre de contado DAX  ~ 15:30 UTC (17:30 CET/CEST)
#   - Cierre de Nueva York   ~ 20:00 UTC
# ---------------------------------------------------------------------------
_WINDOW_START_MIN = 15 * 60 + 30   # 15:30 -> minutos desde medianoche
_WINDOW_END_MIN = 20 * 60          # 20:00 -> minutos desde medianoche


PARAM_SPACE = {
    "n_tramo": (4, 16, "int"),      # barras de 30min del tramo intradía (~2h a ~8h)
    "atr_len": (20, 80, "int"),     # lookback del ATR relativo usado para normalizar
    "d_entry": (0.5, 3.0, "float"), # umbral de desacople normalizado para entrar
    "d_exit": (0.0, 1.5, "float"),  # umbral de desacople normalizado para salir (convergencia)
    "spx_max": (0.5, 3.0, "float"), # movimiento propio máximo permitido del S&P (rn_spx)
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    a = df["high"] - df["low"]
    b = (df["high"] - prev_close).abs()
    c = (df["low"] - prev_close).abs()
    return pd.concat([a, b, c], axis=1).max(axis=1)


def _minute_of_day(index):
    return index.hour * 60 + index.minute


def _segment_stats(df, n_tramo, atr_len):
    """Retorno log del tramo normalizado por el ATR relativo previo al tramo.
    Todo usa exclusivamente información hasta la barra actual (sin lookahead):
      - r usa close actual y close de n_tramo barras atrás.
      - atr usa una media móvil hacia atrás (sin center=True).
      - atr_prev es el ATR relativo tal cual estaba calculado n_tramo barras
        atrás (barra previa al inicio del tramo), desplazado con shift, no
        con ningún estadístico sobre la serie completa.
    """
    log_close = np.log(df["close"])
    r = log_close - log_close.shift(n_tramo)

    tr = _true_range(df)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    atr_rel = atr / df["close"]

    atr_prev = atr_rel.shift(n_tramo)
    atr_prev_safe = atr_prev.where(atr_prev > 0, np.nan)

    rn = r / atr_prev_safe
    return r, atr_rel, atr_prev, rn


def indicators(df_a, df_b, n_tramo, atr_len, d_entry, d_exit, spx_max):
    r_a, atr_rel_a, atr_prev_a, rn_a = _segment_stats(df_a, n_tramo, atr_len)
    r_b, atr_rel_b, atr_prev_b, rn_b = _segment_stats(df_b, n_tramo, atr_len)

    desacople = rn_a - rn_b

    minute_of_day = _minute_of_day(df_a.index)
    in_window = (minute_of_day >= _WINDOW_START_MIN) & (minute_of_day <= _WINDOW_END_MIN)
    # última barra de la ventana del día: umbral fijo de calendario, no un
    # estadístico calculado sobre la serie (no hay lookahead alguno aquí).
    forced_exit = in_window & (minute_of_day == _WINDOW_END_MIN)

    spx_ok = rn_b.abs() <= spx_max

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["atr_rel_a"] = atr_rel_a
    out["atr_rel_b"] = atr_rel_b
    out["atr_prev_a"] = atr_prev_a
    out["atr_prev_b"] = atr_prev_b
    out["rn_a"] = rn_a
    out["rn_b"] = rn_b
    out["desacople"] = desacople
    out["in_window"] = in_window
    out["forced_exit"] = forced_exit
    out["spx_ok"] = spx_ok
    return out


def generate_signals(df_a, df_b, n_tramo, atr_len, d_entry, d_exit, spx_max):
    ind = indicators(df_a, df_b, n_tramo, atr_len, d_entry, d_exit, spx_max)

    desacople = ind["desacople"]
    in_window = ind["in_window"].fillna(False)
    forced_exit = ind["forced_exit"].fillna(False)
    spx_ok = ind["spx_ok"].fillna(False)

    valido = desacople.notna()

    # Condiciones crudas de entrada: dax se ha movido en su tramo mucho más
    # (o mucho menos) que lo justificado por el sp500 normalizado, dentro de
    # la ventana horaria de contado cerrado en Fráncfort, y sin que el sp500
    # esté en un movimiento direccional fuerte propio.
    entry_long_raw = valido & in_window & spx_ok & (desacople <= -d_entry)
    entry_short_raw = valido & in_window & spx_ok & (desacople >= d_entry)

    # Condición genérica de salida: la brecha se ha cerrado, o toca la
    # última barra de la ventana horaria del día (no se mantiene el spread
    # de un día para otro).
    exit_generic = valido & ((desacople.abs() <= d_exit) | forced_exit)

    # Prioridad: si hay condición de salida, no se abre posición nueva en
    # esa misma barra -> entradas y salidas quedan disjuntas por construcción.
    entradas_largo = entry_long_raw & ~exit_generic
    entradas_corto = entry_short_raw & ~exit_generic

    # Partición del bloque de salida según el signo del desacople en ese
    # instante: converge desde zona negativa (posición larga) o desde zona
    # positiva/neutra (posición corta). La partición por signo garantiza que
    # salidas_largo y salidas_corto nunca coinciden en la misma barra.
    salidas_largo = exit_generic & (desacople <= 0)
    salidas_corto = exit_generic & (desacople > 0)

    entradas_largo = entradas_largo.fillna(False).astype(bool)
    salidas_largo = salidas_largo.fillna(False).astype(bool)
    entradas_corto = entradas_corto.fillna(False).astype(bool)
    salidas_corto = salidas_corto.fillna(False).astype(bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto