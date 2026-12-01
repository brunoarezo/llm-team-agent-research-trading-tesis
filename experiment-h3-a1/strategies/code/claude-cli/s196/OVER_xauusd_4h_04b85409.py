import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_debilidad": (0.001, 0.03, "float"),
    "frac_recuperacion": (0.1, 0.9, "float"),
    "hold_bars": (1, 12, "int"),
    "tp_atr": (0.5, 4.0, "float"),
    "atr_period": (5, 30, "int"),
}


def indicators(df, umbral_debilidad, frac_recuperacion, hold_bars, tp_atr, atr_period):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    # --- ATR(atr_period), causal ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    # --- Detección causal del cierre semanal del viernes ---
    # Una barra de 4h es "la última del viernes" si, al sumarle su propia
    # duración (4h), el cierre de esa barra cae ya en sábado. Esto es una
    # propiedad de la MARCA TEMPORAL de la propia barra (conocida en el
    # instante de su cierre), no de ninguna barra futura: no se consulta
    # el valor de ninguna fila posterior.
    friday_mask = df.index.weekday == 4
    bar_end_weekday = (df.index + pd.Timedelta(hours=4)).weekday
    is_last_friday_bar = pd.Series(friday_mask & (bar_end_weekday != 4), index=df.index)

    # --- Retorno acumulado de la sesión del viernes hasta la barra actual ---
    # open de la primera barra del viernes: el "first" de cada grupo-día es,
    # para cualquier fila de ese mismo día, una barra ya ocurrida (anterior
    # o igual a la actual), por lo que no introduce información futura.
    day_key = pd.Series(df.index.date, index=df.index)
    friday_open_masked = open_.where(pd.Series(friday_mask, index=df.index))
    friday_session_open = friday_open_masked.groupby(day_key).transform("first")
    session_return = close / friday_session_open - 1.0

    # --- Recuperación dentro de la propia barra (absorción vs caída libre) ---
    bar_range = (high - low).replace(0.0, np.nan)
    recovery_frac = (close - low) / bar_range

    # --- Señal de entrada (solo materializada en la última barra del viernes) ---
    entry_signal = (
        is_last_friday_bar
        & (session_return < -umbral_debilidad)
        & (recovery_frac > frac_recuperacion)
    ).fillna(False)

    # --- Referencia de entrada: primera barra ya cerrada tras la señal ---
    # (la primera barra disponible después del viernes es, por el hueco de
    # fin de semana, la apertura del lunes). shift(1) mira hacia atrás, no
    # hacia adelante: en la barra t solo sabemos si en t-1 hubo señal.
    monday_bar_flag = entry_signal.shift(1).fillna(False).astype(bool)

    entry_price_ref = open_.where(monday_bar_flag).ffill()
    entry_atr_ref = atr.where(monday_bar_flag).ffill()

    pos = pd.Series(np.arange(len(df)), index=df.index, dtype="float64")
    entry_signal_pos = pos.where(entry_signal).ffill()
    monday_open_pos = entry_signal_pos + 1.0
    bars_since_monday_open = pos - monday_open_pos

    ret_since_entry = close / entry_price_ref - 1.0
    tp_level = tp_atr * (entry_atr_ref / entry_price_ref)

    out = pd.DataFrame(
        {
            "atr": atr,
            "friday_session_open": friday_session_open,
            "session_return": session_return,
            "recovery_frac": recovery_frac,
            "is_last_friday_bar": is_last_friday_bar.astype(int),
            "entry_signal": entry_signal.astype(int),
            "monday_bar_flag": monday_bar_flag.astype(int),
            "entry_price_ref": entry_price_ref,
            "bars_since_monday_open": bars_since_monday_open,
            "ret_since_entry": ret_since_entry,
            "tp_level": tp_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, umbral_debilidad, frac_recuperacion, hold_bars, tp_atr, atr_period):
    ind = indicators(
        df,
        umbral_debilidad=umbral_debilidad,
        frac_recuperacion=frac_recuperacion,
        hold_bars=hold_bars,
        tp_atr=tp_atr,
        atr_period=atr_period,
    )

    entries = ind["entry_signal"].astype(bool)

    bars_since_monday_open = ind["bars_since_monday_open"]
    ret_since_entry = ind["ret_since_entry"]
    tp_level = ind["tp_level"]

    exit_hold = bars_since_monday_open >= hold_bars
    exit_tp = ret_since_entry >= tp_level

    exits = (exit_hold | exit_tp).fillna(False).astype(bool)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits