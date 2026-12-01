import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_window": (2, 8, "int"),      # nº de primeras barras de la sesión cash habilitadas para entrar
    "atr_period": (10, 30, "int"),      # periodo del ATR (en barras de 30min) usado para filtro y stop
    "stop_atr": (0.5, 4.0, "float"),    # múltiplo de ATR bajo low_on para invalidar el barrido
    "sweep_frac_atr": (0.0, 0.5, "float"),  # profundidad mínima del barrido bajo low_on, en fracción de ATR
}

# Horario de sesión cash aproximado en minutos desde medianoche UTC (13:30 - 20:00 UTC)
_CASH_START_MIN = 13 * 60 + 30
_CASH_END_MIN = 20 * 60
_LAST_CASH_BAR_MIN = _CASH_END_MIN - 30  # 19:30, última barra de 30min de la sesión cash


def _session_maps(df, atr_period):
    """
    Construye, de forma estrictamente causal, las series de nivel de referencia
    (low_on, high_on, prev_cash_close) y el ATR.

    Regla clave para evitar look-ahead: el rango nocturno y el cierre cash previo
    de la sesión D se calculan sobre el bloque temporal ANTERIOR (sesión D-1 +
    la ventana nocturna que la sigue), y ese agregado se desplaza un bloque
    completo antes de mapearlo sobre las barras de la sesión D. Ninguna fila
    recibe jamás un valor calculado con barras de igual o posterior timestamp.
    """
    idx = df.index
    minutes_of_day = idx.hour * 60 + idx.minute

    is_cash = pd.Series(
        (minutes_of_day >= _CASH_START_MIN) & (minutes_of_day < _CASH_END_MIN),
        index=idx,
    )
    is_session_close = is_cash & pd.Series(minutes_of_day == _LAST_CASH_BAR_MIN, index=idx)

    # Arranque de sesión cash: primera barra cash tras una barra no-cash (o la primera fila)
    prev_is_cash = is_cash.shift(1).fillna(False).astype(bool)
    session_open = is_cash & (~prev_is_cash)

    # session_id agrupa: [barras cash del día D] + [barras nocturnas que le siguen],
    # hasta el próximo arranque de sesión (que incrementa el id).
    session_id = session_open.cumsum().astype(int)

    # Posición de la barra dentro de su propia sesión cash (0-indexado), solo válido donde is_cash
    cash_counter = is_cash.astype(int).groupby(session_id).cumsum()
    bars_since_open = (cash_counter - 1).where(is_cash)

    grp = pd.DataFrame(
        {
            "session_id": session_id.values,
            "is_cash": is_cash.values,
            "low": df["low"].values,
            "high": df["high"].values,
            "close": df["close"].values,
        },
        index=idx,
    )

    overnight_low_by_block = grp.loc[~grp["is_cash"]].groupby("session_id")["low"].min()
    overnight_high_by_block = grp.loc[~grp["is_cash"]].groupby("session_id")["high"].max()
    cash_close_by_block = grp.loc[grp["is_cash"]].groupby("session_id")["close"].last()

    if len(session_id) > 0:
        full_range = pd.RangeIndex(0, int(session_id.max()) + 1)
    else:
        full_range = pd.RangeIndex(0, 1)

    # Desplazamiento de UN bloque completo: el bloque B recibe el agregado del bloque B-1.
    low_on_by_block = overnight_low_by_block.reindex(full_range).shift(1)
    high_on_by_block = overnight_high_by_block.reindex(full_range).shift(1)
    prev_close_by_block = cash_close_by_block.reindex(full_range).shift(1)

    sid_values = session_id.values
    low_on = pd.Series(low_on_by_block.reindex(sid_values).values, index=idx)
    high_on = pd.Series(high_on_by_block.reindex(sid_values).values, index=idx)
    prev_cash_close = pd.Series(prev_close_by_block.reindex(sid_values).values, index=idx)

    # ATR causal estándar (usa solo el cierre de la barra previa y ventana hacia atrás)
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    return {
        "is_cash": is_cash,
        "is_session_close": is_session_close,
        "session_id": session_id,
        "bars_since_open": bars_since_open,
        "low_on": low_on,
        "high_on": high_on,
        "prev_cash_close": prev_cash_close,
        "atr": atr,
    }


def indicators(df, entry_window, atr_period, stop_atr, sweep_frac_atr):
    m = _session_maps(df, atr_period)

    sweep_depth = m["low_on"] - df["low"]  # positivo cuando hay barrido bajo low_on
    stop_level = m["low_on"] - stop_atr * m["atr"]
    dist_to_target = m["high_on"] - df["close"]

    out = pd.DataFrame(index=df.index)
    out["is_cash"] = m["is_cash"].astype(float)
    out["bars_since_open"] = m["bars_since_open"]
    out["low_on"] = m["low_on"]
    out["high_on"] = m["high_on"]
    out["prev_cash_close"] = m["prev_cash_close"]
    out["atr"] = m["atr"]
    out["sweep_depth"] = sweep_depth
    out["stop_level"] = stop_level
    out["dist_to_target"] = dist_to_target
    out["entry_window_flag"] = (
        m["is_cash"] & (m["bars_since_open"] < entry_window)
    ).astype(float)
    return out


def generate_signals(df, entry_window, atr_period, stop_atr, sweep_frac_atr):
    m = _session_maps(df, atr_period)
    is_cash = m["is_cash"]
    session_id = m["session_id"]
    bars_since_open = m["bars_since_open"]
    low_on = m["low_on"]
    high_on = m["high_on"]
    prev_cash_close = m["prev_cash_close"]
    atr = m["atr"]

    in_window = is_cash & (bars_since_open < entry_window)
    swept = df["low"] < (low_on - sweep_frac_atr * atr)
    recovered = df["close"] > low_on

    sweep_signal = (in_window & swept & recovered).fillna(False)

    # Una sola entrada por sesión: se conserva solo la primera señal True del bloque
    first_hit = sweep_signal.groupby(session_id).cumsum() == 1
    entry_raw = sweep_signal & first_hit

    # Se entra a la apertura de la barra SIGUIENTE a la que confirmó el barrido
    entries = entry_raw.shift(1, fill_value=False)
    entries = (entries & is_cash).fillna(False)

    target_hit = (df["high"] >= high_on) | (df["close"] > prev_cash_close)
    stop_hit = df["close"] < (low_on - stop_atr * atr)
    session_close_hit = m["is_session_close"]

    exits = (is_cash & (target_hit | stop_hit | session_close_hit)).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits