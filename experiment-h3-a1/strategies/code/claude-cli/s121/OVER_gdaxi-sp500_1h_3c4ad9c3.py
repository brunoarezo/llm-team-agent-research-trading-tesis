import pandas as pd
import numpy as np
import math

# Horas fijas de la sesión europea (no se optimizan: son la definición del
# fenómeno, no un parámetro a ajustar).
EU_CLOSE_HOUR = 16   # barra 16:00-17:00 CET -> última barra completa antes del cierre europeo (17:00)
EU_OPEN_HOUR = 8      # barra 08:00-09:00 CET -> primera barra tras la reapertura europea

PARAM_SPACE = {
    "up_thr": (0.2, 3.0, "float"),
    "vol_n": (10, 90, "int"),
    "trend_n": (5, 100, "int"),
    "hold_bars": (0, 5, "int"),
    "max_bars": (2, 30, "int"),
}


def _build_features(df_a, df_b, vol_n, trend_n):
    """
    df_a = gdaxi, df_b = sp500.

    Todo lo que sigue se calcula de forma causal:
      - transform("first") solo mira la primera barra del día (siempre
        anterior o igual a la barra actual dentro de ese mismo día).
      - el retorno de sesión del sp500 es un retorno "hasta ahora" (close de
        la propia barra frente a la apertura del día), nunca un cierre de
        sesión completo ni un agregado diario que incluya barras futuras.
      - la desviación típica histórica se construye solo con los valores de
        días ANTERIORES (shift(1) antes de la ventana móvil) y se propaga
        hacia adelante con ffill, que solo copia información ya conocida.
    """
    day_b = df_b.index.normalize()
    day_open_b = df_b.groupby(day_b)["open"].transform("first")
    sp500_running_ret = df_b["close"] / day_open_b - 1.0

    is_entry_hour_b = df_b.index.hour == EU_CLOSE_HOUR
    # Un único valor por día, tomado exactamente en la hora de referencia
    # (última barra completa antes del cierre europeo). No contiene ninguna
    # barra posterior del mismo día.
    entry_ret_sparse = sp500_running_ret.where(is_entry_hour_b).dropna()

    # Desviación típica de los retornos de sesión de los últimos vol_n días,
    # excluyendo explícitamente el valor del día en curso (shift(1) antes de
    # la ventana), para no mirar el propio resultado del día que se evalúa.
    entry_ret_std_sparse = entry_ret_sparse.shift(1).rolling(
        vol_n, min_periods=vol_n
    ).std()

    # Se propaga hacia adelante: en cualquier instante solo puede contener
    # información de días ya cerrados (ffill nunca mira al futuro).
    entry_ret_std_b = entry_ret_std_sparse.reindex(df_b.index).ffill()

    # Alineación con el índice de gdaxi. method="ffill" solo copia el último
    # valor ya conocido (igual o anterior en el tiempo), nunca uno futuro.
    sp500_running_ret_a = sp500_running_ret.reindex(df_a.index, method="ffill")
    sp500_entry_std_a = entry_ret_std_b.reindex(df_a.index, method="ffill")
    sp500_ret_over_std = sp500_running_ret_a / sp500_entry_std_a

    # Media móvil de tendencia del gdaxi: incluye la barra actual (ya
    # cerrada en el momento de la decisión), nunca barras futuras.
    gdaxi_ma_trend = df_a["close"].rolling(trend_n, min_periods=trend_n).mean()

    feats = pd.DataFrame(index=df_a.index)
    feats["sp500_session_ret_running"] = sp500_running_ret_a
    feats["sp500_session_ret_std"] = sp500_entry_std_a
    feats["sp500_session_ret_over_std"] = sp500_ret_over_std
    feats["gdaxi_close"] = df_a["close"]
    feats["gdaxi_ma_trend"] = gdaxi_ma_trend
    feats["is_eu_close_bar"] = (df_a.index.hour == EU_CLOSE_HOUR).astype(int)
    feats["is_eu_open_bar"] = (df_a.index.hour == EU_OPEN_HOUR).astype(int)
    return feats


def indicators(df_a, df_b, up_thr, vol_n, trend_n, hold_bars, max_bars):
    return _build_features(df_a, df_b, vol_n, trend_n)


def generate_signals(df_a, df_b, up_thr, vol_n, trend_n, hold_bars, max_bars):
    # Largo del spread = comprar gdaxi y vender sp500 (misma nocional en cada
    # pata): se cobra la prima overnight específica del DAX ya neutralizada
    # de la beta global de renta variable que aporta el sp500. La idea no
    # propone el lado contrario (no hay una prima "negativa" simétrica que
    # cobrar vendiendo el spread), así que las series de corto quedan vacías.
    feats = _build_features(df_a, df_b, vol_n, trend_n)
    n = len(df_a)

    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    hours = df_a.index.hour
    entry_hour_positions = np.flatnonzero(hours == EU_CLOSE_HOUR)
    open_hour_positions = np.flatnonzero(hours == EU_OPEN_HOUR)

    ret_arr = feats["sp500_session_ret_running"].to_numpy()
    std_arr = feats["sp500_session_ret_std"].to_numpy()
    close_arr = feats["gdaxi_close"].to_numpy()
    ma_arr = feats["gdaxi_ma_trend"].to_numpy()

    last_exit_pos = -1
    for i in entry_hour_positions:
        if i <= last_exit_pos:
            # todavía hay una posición abierta de una entrada anterior
            continue

        ret_i = ret_arr[i]
        std_i = std_arr[i]
        ma_i = ma_arr[i]
        close_i = close_arr[i]

        if not (np.isfinite(ret_i) and np.isfinite(std_i) and std_i > 0
                and np.isfinite(ma_i)):
            continue

        cond_sp500 = ret_i > up_thr * std_i
        cond_trend = close_i > ma_i
        if not (cond_sp500 and cond_trend):
            continue

        # primera barra de reapertura europea posterior a la entrada
        later_opens = open_hour_positions[open_hour_positions > i]
        if len(later_opens) > 0:
            reopen_pos = later_opens[0]
            scheduled_exit = reopen_pos + hold_bars
        else:
            scheduled_exit = i + max_bars

        exit_pos = min(scheduled_exit, i + max_bars, n - 1)
        if exit_pos <= i:
            exit_pos = min(i + 1, n - 1)
        if exit_pos <= i:
            continue

        entradas_largo.iloc[i] = True
        salidas_largo.iloc[exit_pos] = True
        last_exit_pos = exit_pos

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto