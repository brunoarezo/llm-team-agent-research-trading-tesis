import pandas as pd
import numpy as np

PARAM_SPACE = {
    "night_bars": (10, 40, "int"),
    "k_break": (0.1, 2.0, "float"),
    "pct_range": (0.2, 0.8, "float"),
    "stop_k": (0.2, 3.0, "float"),
    "hold_max": (4, 40, "int"),
}

_ATR_N = 14
_PCT_LOOKBACK = 200


def _atr(df, n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=n, min_periods=n).mean()


def _session_context(df, night_bars):
    idx = df.index
    day = pd.Series(idx.normalize(), index=idx)
    is_first_bar = day.ne(day.shift(1))

    high = df["high"]
    low = df["low"]

    # Rango nocturno = extremos de las night_bars barras que terminan DOS
    # posiciones antes de la barra actual. Se deja fuera la ultima barra
    # nocturna (t-1) precisamente para que su cierre pueda "romper" ese
    # rango sin caer en la contradiccion de comparar una barra contra un
    # rango que ya la incluye.
    night_high = high.shift(2).rolling(window=night_bars, min_periods=night_bars).max()
    night_low = low.shift(2).rolling(window=night_bars, min_periods=night_bars).min()

    return is_first_bar, night_high, night_low


def indicators(df, night_bars, k_break, pct_range, stop_k, hold_max):
    close = df["close"]

    is_first_bar, night_high, night_low = _session_context(df, night_bars)
    night_range = night_high - night_low

    atr = _atr(df, _ATR_N)
    atr_prev = atr.shift(1)

    prev_close = close.shift(1)

    # Umbral de amplitud: percentil pct_range de la distribucion de rangos
    # nocturnos de las ultimas _PCT_LOOKBACK sesiones PASADAS (shift(1) antes
    # del rolling excluye la sesion actual -> causal).
    night_range_session = night_range.where(is_first_bar)
    session_values = night_range_session.dropna()
    range_threshold_session = (
        session_values.shift(1)
        .rolling(window=_PCT_LOOKBACK, min_periods=20)
        .quantile(pct_range)
    )
    range_threshold = range_threshold_session.reindex(df.index)

    breakout_level = night_high + k_break * atr_prev
    stop_level_raw = night_high - stop_k * atr_prev

    # Nivel de stop y rango nocturno "congelados" en la barra de apertura de
    # cada sesion y arrastrados (ffill, solo hacia adelante) mientras dura la
    # sesion, para que el stop no se mueva con el rolling intradia.
    stop_level_session = stop_level_raw.where(is_first_bar).ffill()
    night_high_session = night_high.where(is_first_bar).ffill()

    out = pd.DataFrame(index=df.index)
    out["night_high"] = night_high
    out["night_low"] = night_low
    out["night_range"] = night_range
    out["range_threshold"] = range_threshold
    out["atr"] = atr
    out["prev_close"] = prev_close
    out["breakout_level"] = breakout_level
    out["stop_level"] = stop_level_session
    out["night_high_session"] = night_high_session
    return out


def generate_signals(df, night_bars, k_break, pct_range, stop_k, hold_max):
    close = df["close"]
    ind = indicators(df, night_bars, k_break, pct_range, stop_k, hold_max)

    is_first_bar, _night_high, _night_low = _session_context(df, night_bars)

    breakout_up = ind["prev_close"] > ind["breakout_level"]
    range_ok = ind["night_range"] <= ind["range_threshold"]

    entries = (is_first_bar & breakout_up & range_ok).fillna(False)

    # Salida por stop: el cierre cae por debajo del nivel (max. rango
    # nocturno - stop_k*ATR) fijado al abrir la sesion en la que se entro.
    stop_exit = (close < ind["stop_level"]).fillna(False)

    # Salida por tiempo maximo en la posicion (aproxima el cierre de la
    # sesion europea sin usar informacion futura).
    pos = np.arange(len(df))
    entry_pos = pd.Series(
        np.where(entries.values, pos, np.nan), index=df.index
    ).ffill()
    bars_since_entry = pos - entry_pos.values
    hold_exit = pd.Series(bars_since_entry >= hold_max, index=df.index).fillna(False)

    exits = (stop_exit | hold_exit).fillna(False)

    return entries.astype(bool), exits.astype(bool)