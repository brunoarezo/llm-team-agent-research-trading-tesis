import pandas as pd
import numpy as np

PARAM_SPACE = {
    "h_ventana": (11.0, 15.5, "float"),
    "caida_atr": (0.5, 3.0, "float"),
    "n_atr": (5, 30, "int"),
    "n_slow": (20, 300, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _session_day(df):
    # Metadata de calendario (fecha del timestamp), no es información de mercado futura.
    return pd.Series(df.index.date, index=df.index)


def _atr(df, n_atr):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = np.maximum(np.maximum(tr1, tr2), tr3)
    return tr.rolling(window=n_atr, min_periods=n_atr).mean()


def _prev_session_close(df, day):
    # Cierre de la sesion previa completa, causal: para cada dia D usamos el
    # ultimo cierre observado el dia D-1, que ya es 100% conocido en toda
    # barra del dia D (incluida la primera).
    daily_close = df["close"].groupby(day).last()
    prev_daily_close = daily_close.shift(1)
    return day.map(prev_daily_close)


def indicators(df, h_ventana, caida_atr, n_atr, n_slow, stop_atr):
    day = _session_day(df)

    atr = _atr(df, n_atr)
    prev_session_close = _prev_session_close(df, day)
    sma_slow = df["close"].rolling(window=n_slow, min_periods=n_slow).mean()
    hour_of_day = pd.Series(
        df.index.hour + df.index.minute / 60.0, index=df.index
    )

    drawdown_atr = (prev_session_close - df["close"]) / atr
    close_minus_sma_slow = df["close"] - sma_slow

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["prev_session_close"] = prev_session_close
    out["sma_slow"] = sma_slow
    out["hour_of_day"] = hour_of_day
    out["drawdown_atr"] = drawdown_atr
    out["close_minus_sma_slow"] = close_minus_sma_slow
    return out


def generate_signals(df, h_ventana, caida_atr, n_atr, n_slow, stop_atr):
    ind = indicators(df, h_ventana, caida_atr, n_atr, n_slow, stop_atr)
    day = _session_day(df)

    condicion_hora = ind["hour_of_day"] >= h_ventana
    condicion_caida = ind["drawdown_atr"] > caida_atr
    condicion_regimen = ind["close_minus_sma_slow"] > 0.0
    condicion_valida = (
        ind["atr"].notna()
        & ind["sma_slow"].notna()
        & ind["prev_session_close"].notna()
    )

    candidato = condicion_hora & condicion_caida & condicion_regimen & condicion_valida

    # Maximo un disparo por sesion: solo la primera barra candidata del dia.
    orden_candidatos_dia = candidato.groupby(day).cumsum()
    entries = (candidato & (orden_candidatos_dia == 1)).fillna(False).astype(bool)

    # Referencias fijadas en la barra de entrada, propagadas de forma causal
    # (solo hacia adelante dentro del mismo dia) hasta el resto de la sesion.
    entry_price = df["close"].where(entries).groupby(day).ffill()
    entry_atr = ind["atr"].where(entries).groupby(day).ffill()
    stop_level = entry_price - stop_atr * entry_atr

    en_posicion_dia = entries.groupby(day).cumsum() > 0

    # Ultima barra de la sesion de cada dia (frontera de calendario conocida,
    # no depende de precios futuros).
    timestamps = pd.Series(df.index, index=df.index)
    ultimo_timestamp_dia = timestamps.groupby(day).transform("last")
    es_ultima_barra = df.index == ultimo_timestamp_dia

    stop_tocado = en_posicion_dia & entry_price.notna() & (df["close"] < stop_level)

    exits = ((es_ultima_barra | stop_tocado) & en_posicion_dia).fillna(False).astype(bool)

    return entries, exits