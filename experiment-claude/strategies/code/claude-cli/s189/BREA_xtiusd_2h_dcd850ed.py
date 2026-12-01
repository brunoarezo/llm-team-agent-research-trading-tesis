import pandas as pd
import numpy as np

# Techo temporal fijo de la operación (barras), no es un parámetro libre:
# solo actúa como red de seguridad muy holgada, no calibra tamaño ni forma
# la señal de forma sensible (queda muy por debajo del reves natural del
# trailing en la inmensa mayoria de los casos).
_HOLD_MAX_BARS = 90

PARAM_SPACE = {
    "n_canal": (10, 60, "int"),
    "n_conf": (2, 8, "int"),
    "n_atr": (5, 30, "int"),
    "atr_mult": (0.5, 2.0, "float"),
}


def indicators(df, n_canal, n_conf, n_atr, atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # Rango verdadero (true range) barra a barra, sin usar información futura.
    true_range = np.maximum(
        high - low,
        np.maximum((high - prev_close).abs(), (low - prev_close).abs()),
    )

    # Techo del canal: máximo de las últimas n_canal barras EXCLUYENDO la actual.
    channel_max = high.rolling(window=n_canal, min_periods=n_canal).max().shift(1)

    # Ruptura: cierre por encima del techo del canal vigente en esa barra.
    breakout_flag = (close > channel_max).fillna(False)

    # ATR de n_atr barras, calculado con datos previos a la barra actual
    # (así, en la barra de ruptura t0, refleja el ATR "previo a la ruptura").
    atr_series = true_range.rolling(window=n_atr, min_periods=n_atr).mean().shift(1)

    window_persist = n_conf + 2

    # Nivel y ATR vigentes de la ruptura más reciente, propagados hacia
    # adelante únicamente mientras esa ruptura siga "activa"
    # (dentro de las últimas window_persist barras). ffill solo usa pasado.
    breakout_level_raw = channel_max.where(breakout_flag)
    breakout_atr_raw = atr_series.where(breakout_flag)
    recent_breakout_level = breakout_level_raw.ffill(limit=window_persist)
    recent_breakout_atr = breakout_atr_raw.ffill(limit=window_persist)

    # Condición (a): hubo una ruptura en alguna de las últimas window_persist barras.
    breakout_active = (
        breakout_flag.rolling(window=window_persist, min_periods=1).max().fillna(0.0)
    )

    # Condición (b): conteo de cierres consecutivos por encima del nivel de ruptura.
    above_level = (close > recent_breakout_level).fillna(False)
    persist_count = above_level.rolling(window=n_conf, min_periods=n_conf).sum()

    # Condición (c): expansión sostenida, rango verdadero medio reciente vs ATR previo.
    avg_true_range_conf = true_range.rolling(window=n_conf, min_periods=n_conf).mean()
    expansion_ratio = avg_true_range_conf / (atr_mult * recent_breakout_atr)

    # Trailing de salida: mínimo de las últimas n_conf barras PREVIAS (excluye la actual).
    trailing_stop = low.rolling(window=n_conf, min_periods=n_conf).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["channel_max"] = channel_max
    out["breakout_flag"] = breakout_flag.astype(float)
    out["breakout_active"] = breakout_active
    out["recent_breakout_level"] = recent_breakout_level
    out["recent_breakout_atr"] = recent_breakout_atr
    out["atr_series"] = atr_series
    out["avg_true_range_conf"] = avg_true_range_conf
    out["persist_count"] = persist_count
    out["expansion_ratio"] = expansion_ratio
    out["trailing_stop"] = trailing_stop
    return out


def generate_signals(df, n_canal, n_conf, n_atr, atr_mult):
    ind = indicators(df, n_canal, n_conf, n_atr, atr_mult)
    close = df["close"]

    breakout_active = ind["breakout_active"] > 0
    persistent = ind["persist_count"] >= n_conf
    expansion_ok = ind["expansion_ratio"] >= 1.0

    entry_condition = (breakout_active & persistent & expansion_ok).fillna(False)

    # Se dispara solo al entrar en la condición (evita reabrir señal cada
    # barra mientras se mantiene el mismo régimen de ruptura confirmada).
    entries = entry_condition & (~entry_condition.shift(1).fillna(False))
    entries = entries.fillna(False)

    # Salida por trailing: cierre por debajo del mínimo de canal corto.
    exit_trail = (close < ind["trailing_stop"]).fillna(False)

    # Salida forzada por tiempo máximo en la posición (red de seguridad amplia,
    # constante fija, no calibra el tamaño ni es un parámetro libre).
    entry_num = entries.cumsum()
    bars_since_entry = entry_num.groupby(entry_num).cumcount()
    exit_hold = (entry_num > 0) & (bars_since_entry >= _HOLD_MAX_BARS)

    exits = (exit_trail | exit_hold).fillna(False)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits