import pandas as pd
import numpy as np

# Constante interna (no es parámetro libre: fija la ventana del ATR usado
# tanto para el filtro de salida por stop como para el indicador expuesto).
ATR_N = 14

PARAM_SPACE = {
    "entry_dow": (0, 4, "int"),      # 0=lunes ... 4=viernes
    "tick_q": (0.3, 1.2, "float"),   # multiplicador de la mediana de volumen de tics
    "last_n": (4, 20, "int"),        # nº de semanas previas para la mediana de referencia
    "hold_bars": (2, 12, "int"),     # barras de 4h hasta la salida por horizonte
    "stop_k": (1.0, 4.0, "float"),   # múltiplo de ATR para el stop anticipado
}


def _volume_median_ref(df, last_n):
    """
    Mediana causal del volumen de tics para "la misma barra de la semana"
    (mismo día de la semana + misma hora del día), usando únicamente
    observaciones de semanas ANTERIORES a la barra actual.
    """
    idx = df.index
    key = idx.dayofweek.astype(np.int64) * 100 + idx.hour.astype(np.int64)
    vol = df["volume"].astype(float)

    grp = pd.DataFrame({"vol": vol, "key": key}, index=df.index)
    med = grp.groupby("key")["vol"].transform(
        lambda s: s.shift(1).rolling(window=last_n, min_periods=3).median()
    )
    return med


def _atr(df, n):
    close_prev = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - close_prev).abs(),
            (df["low"] - close_prev).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=n, min_periods=n).mean()


def indicators(df, entry_dow, tick_q, last_n, hold_bars, stop_k):
    out = pd.DataFrame(index=df.index)

    out["dow"] = df.index.dayofweek.astype(float)
    out["volume_median_ref"] = _volume_median_ref(df, last_n)
    out["volume_ratio"] = df["volume"].astype(float) / out["volume_median_ref"]
    out["atr"] = _atr(df, ATR_N)

    # Señal cruda de entrada (día de la semana + contracción de tics),
    # ya causal, expuesta como continua (0/1) para poder auditarla.
    dow_match = (out["dow"] == float(entry_dow)).astype(float)
    vol_contraction = (out["volume_ratio"] < tick_q).astype(float)
    out["entry_raw"] = dow_match * vol_contraction

    entry_signal = out["entry_raw"] > 0.5
    entry_bar_num = pd.Series(
        np.where(entry_signal.values, np.arange(len(df)), np.nan), index=df.index
    ).ffill()
    out["bars_since_entry"] = np.arange(len(df)) - entry_bar_num

    out["entry_price_ref"] = df["close"].where(entry_signal).ffill()

    return out


def generate_signals(df, entry_dow, tick_q, last_n, hold_bars, stop_k):
    ind = indicators(df, entry_dow, tick_q, last_n, hold_bars, stop_k)

    dow_match = ind["dow"] == float(entry_dow)
    vol_contraction = ind["volume_ratio"] < tick_q
    entries = (dow_match & vol_contraction).fillna(False)

    # Salida por horizonte fijo: hold_bars barras después de cada entrada.
    # shift(+hold_bars) es estrictamente causal (usa solo el pasado).
    horizon_exit = entries.shift(hold_bars).fillna(False).astype(bool)

    # Ventana de posición abierta desde la última entrada conocida.
    in_position = (ind["bars_since_entry"] >= 0) & (ind["bars_since_entry"] <= hold_bars)

    # Salida anticipada por stop de ATR respecto al precio de entrada de referencia.
    stop_exit = (
        in_position
        & ind["entry_price_ref"].notna()
        & ind["atr"].notna()
        & (df["close"] <= (ind["entry_price_ref"] - stop_k * ind["atr"]))
    )

    exits = (horizon_exit | stop_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits