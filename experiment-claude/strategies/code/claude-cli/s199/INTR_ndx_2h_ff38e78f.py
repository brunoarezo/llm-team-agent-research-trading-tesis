import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_ret": (0.2, 2.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (1, 6, "int"),
    "tp_atr": (0.5, 4.0, "float"),
}


def _daily_atr_on_intraday(df, atr_n):
    """Calcula el ATR diario (Wilder simplificado con media móvil) usando el
    OHLC diario reconstruido a partir de las barras intradía, y lo propaga
    hacia adelante a cada barra 2h del día siguiente (sin usar el día en curso)."""
    day = df.index.normalize()
    daily_high = df["high"].groupby(day).max()
    daily_low = df["low"].groupby(day).min()
    daily_close = df["close"].groupby(day).last()

    prev_close = daily_close.shift(1)
    tr = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - prev_close).abs(),
            (daily_low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_daily = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    daily_ret = daily_close.pct_change()

    # Los valores diarios de "hoy" solo pueden usarse a partir de "mañana":
    # se desplazan un día y se propagan (ffill) hacia las barras intradía
    # del día siguiente, evitando cualquier fuga de información intradía.
    atr_prev_day = atr_daily.shift(1)
    ret_prev_day = daily_ret.shift(1)

    atr_by_day = atr_prev_day.reindex(day).to_numpy()
    ret_by_day = ret_prev_day.reindex(day).to_numpy()

    atr_series = pd.Series(atr_by_day, index=df.index)
    ret_series = pd.Series(ret_by_day, index=df.index)

    return atr_series, ret_series


def indicators(df, umbral_ret, atr_n, hold_bars, tp_atr):
    atr_n = int(round(atr_n))
    hold_bars = int(round(hold_bars))

    atr_daily_prevday, ret_prevday = _daily_atr_on_intraday(df, atr_n)

    # Retorno de la sesión previa normalizado por el ATR diario (ambos ya
    # materializados y desplazados al día siguiente, sin fuga de futuro).
    ret_norm_atr = ret_prevday * df["close"].shift(1) / atr_daily_prevday.replace(0, np.nan)

    # ATR de la propia barra 2h (para la salida por take profit), calculado
    # con datos hasta la barra actual inclusive (uso legítimo, no futuro).
    prev_close_intraday = df["close"].shift(1)
    tr_intraday = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close_intraday).abs(),
            (df["low"] - prev_close_intraday).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_bar = tr_intraday.rolling(window=atr_n, min_periods=atr_n).mean()

    # Hora de inicio de cada barra: se usa para identificar el primer tramo
    # de la sesión americana (apertura US en NDX ~13:30 UTC / 09:30 ET).
    bar_hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["atr_daily_prevday"] = atr_daily_prevday
    out["ret_prevday"] = ret_prevday
    out["ret_norm_atr"] = ret_norm_atr
    out["atr_bar"] = atr_bar
    out["bar_hour"] = bar_hour
    return out


def generate_signals(df, umbral_ret, atr_n, hold_bars, tp_atr):
    atr_n = int(round(atr_n))
    hold_bars = int(round(hold_bars))

    ind = indicators(df, umbral_ret, atr_n, hold_bars, tp_atr)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Barras candidatas a apertura americana: el primer tramo horario de cada
    # día de negociación dentro de las horas de mercado americano en barras
    # de 2h (aprox. 13:00-15:00 UTC, cubre el rango típico de apertura NYSE
    # sin fijar el minuto exacto, tal y como pide la tesis).
    is_us_open_bar = ind["bar_hour"].between(13, 15)

    caida_fuerte = ind["ret_norm_atr"] < -umbral_ret
    valid_data = ind["ret_norm_atr"].notna()

    entry_mask = is_us_open_bar & caida_fuerte & valid_data
    entries[entry_mask] = True

    close = df["close"].to_numpy()
    atr_bar = ind["atr_bar"].to_numpy()
    entry_idx_list = np.where(entry_mask.to_numpy())[0]

    exit_arr = np.zeros(n, dtype=bool)

    for i in entry_idx_list:
        entry_price = close[i]
        atr_i = atr_bar[i]
        exit_by_time = min(i + hold_bars, n - 1)

        exit_pos = exit_by_time
        if not np.isnan(atr_i) and atr_i > 0:
            tp_level = entry_price + tp_atr * atr_i
            for j in range(i + 1, exit_by_time + 1):
                if close[j] >= tp_level:
                    exit_pos = j
                    break

        exit_arr[exit_pos] = True

    exits[:] = exit_arr

    return entries, exits