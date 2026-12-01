import pandas as pd
import numpy as np
import math

# Ventana asiática fija (en la zona horaria del índice de datos), sin ajuste
# fino de calendario: apertura de Tokio hasta el final de la mañana japonesa
# (fixing ~9:55 JST y ejecución matinal de exportadores).
ASIA_START_HOUR = 0   # hora de apertura de la ventana (inclusive)
ASIA_END_HOUR = 3     # hora en la que la ventana ya cerró (barra de entrada)
WINDOW_BARS = ASIA_END_HOUR - ASIA_START_HOUR

PARAM_SPACE = {
    "k": (0.3, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "trend_n": (10, 100, "int"),
    "hold_bars": (2, 20, "int"),
    "stop_k": (0.3, 3.0, "float"),
}


def _asian_window_features(df):
    """Para cada día de calendario, extrae del propio día (usando solo barras
    ya cerradas dentro o antes de la ventana asiática): el close previo a la
    ventana, el último close de la ventana, el mínimo de la ventana y su
    rango en escala logarítmica."""
    idx = df.index
    hour = idx.hour
    day = idx.normalize()

    in_window = (hour >= ASIA_START_HOUR) & (hour < ASIA_END_HOUR)
    prev_hour = (ASIA_START_HOUR - 1) % 24
    pre_window = hour == prev_hour

    win = df.loc[in_window]
    win_day = day[in_window]
    daily_high = win.groupby(win_day)["high"].max()
    daily_low = win.groupby(win_day)["low"].min()
    daily_close_last = win.groupby(win_day)["close"].last()

    pre = df.loc[pre_window]
    pre_day = day[pre_window]
    daily_close_prev = pre.groupby(pre_day)["close"].last()
    # La barra previa a la ventana (p.ej. hora 23) pertenece, en calendario,
    # al día anterior al inicio de la ventana; se alinea sumando 1 día para
    # poder cruzarla con el día de la ventana que abre a la hora 0.
    daily_close_prev.index = daily_close_prev.index + pd.Timedelta(days=1)

    range_log = np.log(daily_high) - np.log(daily_low)

    return daily_close_prev, daily_close_last, daily_low, range_log


def indicators(df, k, atr_n, trend_n, hold_bars, stop_k):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # ATR en unidades de log-retorno, causal (usa solo la barra actual ya
    # cerrada y el close previo).
    log_high = np.log(high)
    log_low = np.log(low)
    log_close = np.log(close)
    prev_log_close = log_close.shift(1)
    tr = pd.concat(
        [
            log_high - log_low,
            (log_high - prev_log_close).abs(),
            (log_low - prev_log_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    # Escala el ATR de 1 barra al horizonte de las WINDOW_BARS barras de la
    # ventana asiática (supuesto de paseo aleatorio), para poder compararlo
    # con un retorno acumulado de varias barras.
    atr_window = atr * math.sqrt(WINDOW_BARS)

    trend_ma = close.rolling(trend_n, min_periods=trend_n).mean()

    day = df.index.normalize()
    hour = df.index.hour
    entry_hour = hour == ASIA_END_HOUR

    close_prev_window_daily, close_last_window_daily, low_window_daily, range_log_daily = (
        _asian_window_features(df)
    )

    ret_asia_daily = np.log(close_last_window_daily) - np.log(close_prev_window_daily)
    # Ratio de eficiencia direccional del movimiento dentro de la ventana:
    # cercano a 1 => el precio caminó casi en línea recta en una dirección
    # (compatible con flujo administrativo insensible al precio); cercano a
    # 0 => movimiento errático con idas y vueltas (más compatible con
    # participación informada amplia). A diferencia del rango absoluto, esta
    # razón es independiente de la magnitud del movimiento, por lo que no
    # entra en conflicto con la condición de "choque" grande.
    eff_daily = ret_asia_daily.abs() / range_log_daily.replace(0.0, np.nan)
    eff_median60_daily = eff_daily.shift(1).rolling(60, min_periods=20).median()

    day_series = pd.Series(day, index=df.index)

    ret_asia = day_series.map(ret_asia_daily)
    eff_asia = day_series.map(eff_daily)
    eff_median60 = day_series.map(eff_median60_daily)
    close_prev_window = day_series.map(close_prev_window_daily)
    window_low = day_series.map(low_window_daily)

    # Estas cantidades solo están definidas en la barra de entrada (la
    # primera tras el cierre de la ventana asiática); en el resto de barras
    # se dejan como NaN.
    ret_asia = ret_asia.where(entry_hour)
    eff_asia = eff_asia.where(entry_hour)
    eff_median60 = eff_median60.where(entry_hour)
    close_prev_window = close_prev_window.where(entry_hour)
    window_low = window_low.where(entry_hour)

    stop_level = window_low - stop_k * atr

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_window": atr_window,
            "trend_ma": trend_ma,
            "ret_asia": ret_asia,
            "eff_asia": eff_asia,
            "eff_median60": eff_median60,
            "close_prev_window": close_prev_window,
            "window_low": window_low,
            "stop_level": stop_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k, atr_n, trend_n, hold_bars, stop_k):
    ind = indicators(df, k, atr_n, trend_n, hold_bars, stop_k)

    # Choque anómalo: la ventana asiática se movió muy por debajo de lo que
    # explicaría su volatilidad típica.
    cond_shock = ind["ret_asia"] < -k * ind["atr_window"]
    # Confirmación de baja liquidez / flujo administrativo: el movimiento fue
    # más "monótono" (eficiente) de lo habitual para esa serie.
    cond_low_liquidity = ind["eff_asia"] > ind["eff_median60"]
    # Filtro de régimen: no comprar caídas dentro de una tendencia bajista
    # estructural del cruce.
    cond_regime = df["close"] > ind["trend_ma"]

    entry_candidate = (cond_shock & cond_low_liquidity & cond_regime).fillna(False).to_numpy()

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    target = ind["close_prev_window"].to_numpy()
    stop = ind["stop_level"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    i = 0
    in_position = False
    while i < n:
        if not in_position and entry_candidate[i]:
            entries[i] = True
            in_position = True
            trade_target = target[i]
            trade_stop = stop[i]
            max_j = min(i + hold_bars, n - 1)
            j = i + 1
            exit_i = max_j  # salida por horizonte si no ocurre nada antes
            while j <= max_j:
                if not np.isnan(trade_target) and close[j] >= trade_target:
                    exit_i = j  # reversión completa alcanzada
                    break
                if not np.isnan(trade_stop) and low[j] < trade_stop:
                    exit_i = j  # el movimiento sí era informativo
                    break
                j += 1
            exits[exit_i] = True
            in_position = False
            i = exit_i + 1
        else:
            i += 1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits