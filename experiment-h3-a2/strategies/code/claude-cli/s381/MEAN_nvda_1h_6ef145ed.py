import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),
    "k_drop": (0.5, 3.0, "float"),
    "close_pos_thresh": (0.3, 0.7, "float"),
    "hold_max": (1, 6, "int"),
}


def _session_features(df, atr_period):
    # True range y ATR causales (solo datos pasados y la barra actual)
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

    session_date = pd.Series(df.index.date, index=df.index)

    # El open de la sesión es el open de la PRIMERA barra del día: ese valor
    # ya ocurrió (es pasado) para cualquier barra posterior del mismo día,
    # así que propagarlo con transform('first') no usa información futura.
    session_open = df.groupby(session_date)["open"].transform("first")

    # Posición de la barra dentro de la sesión usando solo barras ya vistas
    # (cumcount es estrictamente causal: cuenta cuántas barras anteriores
    # hubo en el mismo día, sin mirar cuántas vendrán).
    bar_in_session = df.groupby(session_date).cumcount()

    # Primera y última barra se identifican por el reloj de la propia barra
    # (hora:minuto de la vela ya cerrada), nunca por el tamaño total de la
    # sesión (eso exigiría conocer el futuro del día).
    hour = df.index.hour
    minute = df.index.minute
    is_first_bar = (bar_in_session == 0)
    is_last_bar = (hour == 15) & (minute == 30)

    rng = (df["high"] - df["low"]).replace(0, np.nan)
    close_pos = (df["close"] - df["low"]) / rng
    close_pos = close_pos.fillna(0.5)

    drop_z = (df["close"] - session_open) / atr.replace(0, np.nan)

    return pd.DataFrame(
        {
            "atr": atr,
            "session_open": session_open,
            "bar_in_session": bar_in_session,
            "is_first_bar": is_first_bar.astype(float),
            "is_last_bar": is_last_bar.astype(float),
            "close_pos": close_pos,
            "drop_z": drop_z,
        },
        index=df.index,
    )


def indicators(df, atr_period, k_drop, close_pos_thresh, hold_max):
    feats = _session_features(df, atr_period)
    return feats


def generate_signals(df, atr_period, k_drop, close_pos_thresh, hold_max):
    feats = _session_features(df, atr_period)

    is_first_bar = feats["is_first_bar"] > 0.5
    is_last_bar = feats["is_last_bar"] > 0.5
    drop_z = feats["drop_z"]
    close_pos = feats["close_pos"]
    session_open = feats["session_open"]
    close = df["close"]

    entry_cond = (
        (~is_first_bar)
        & (~is_last_bar)
        & (drop_z < -k_drop)
        & (close_pos > close_pos_thresh)
        & drop_z.notna()
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entry_vals = entry_cond.values
    last_bar_vals = is_last_bar.values
    close_vals = close.values
    open_vals = session_open.values
    n = len(df)

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries.iat[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            exit_now = (
                last_bar_vals[i]
                or (close_vals[i] > open_vals[i])
                or (bars_held >= hold_max)
            )
            if exit_now:
                exits.iat[i] = True
                in_position = False
                bars_held = 0

    return entries, exits