import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_cierre": (0.05, 0.5, "float"),
    "hold_barras": (1, 10, "int"),
    "objetivo_bps": (10.0, 300.0, "float"),
}


def _session_date_key(df):
    # Clave de día calendario para cada barra. Solo usa el propio timestamp
    # de la barra (información ya disponible en el momento de la barra).
    idx = df.index
    try:
        return pd.Series(idx.date, index=idx)
    except AttributeError:
        return pd.Series(pd.to_datetime(idx).date, index=idx)


def indicators(df, umbral_cierre, hold_barras, objetivo_bps):
    date_key = _session_date_key(df)

    # Agregados por sesión calendario (una fila por día), calculados
    # únicamente con barras de ese día.
    g_open = df["open"].groupby(date_key).first()
    g_high = df["high"].groupby(date_key).max()
    g_low = df["low"].groupby(date_key).min()
    g_close = df["close"].groupby(date_key).last()

    day_range = (g_high - g_low).replace(0.0, np.nan)
    day_pos = (g_close - g_low) / day_range
    day_ret = g_close / g_open.replace(0.0, np.nan) - 1.0

    # Se desplaza UNA sesión completa hacia adelante: el valor que queda
    # disponible al abrir el día X es el de la sesión X-1, ya cerrada.
    # shift(1) sobre el índice diario mira hacia atrás en el calendario,
    # nunca hacia una sesión que todavía no terminó.
    prev_pos = day_pos.shift(1)
    prev_ret = day_ret.shift(1)
    prev_close = g_close.shift(1)

    # Se proyecta el valor de la sesión previa (ya cerrada) a cada barra
    # del día siguiente. El mismo valor constante durante todo el día,
    # porque ya es conocido desde la primera barra del día.
    pos_in_range = date_key.map(prev_pos)
    session_ret = date_key.map(prev_ret)
    prev_session_close = date_key.map(prev_close)

    # Primera barra de la sesión: el día cambia respecto de la barra
    # anterior. shift(1) mira hacia atrás (barra pasada), no hacia adelante.
    is_first_bar_of_day = (date_key != date_key.shift(1)).astype(float)

    out = pd.DataFrame(
        {
            "pos_in_range": pos_in_range.values,
            "session_ret": session_ret.values,
            "prev_session_close": prev_session_close.values,
            "is_first_bar_of_day": is_first_bar_of_day.values,
        },
        index=df.index,
    )
    return out


def generate_signals(df, umbral_cierre, hold_barras, objetivo_bps):
    ind = indicators(df, umbral_cierre, hold_barras, objetivo_bps)

    pos_in_range = ind["pos_in_range"]
    session_ret = ind["session_ret"]
    prev_session_close = ind["prev_session_close"]
    is_first_bar_of_day = ind["is_first_bar_of_day"] > 0.5

    entry_signal = (
        is_first_bar_of_day
        & pos_in_range.notna()
        & (pos_in_range <= umbral_cierre)
        & (session_ret < 0)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    date_key = _session_date_key(df)
    dates = date_key.values
    closes = df["close"].values
    entry_sig_vals = entry_signal.values
    target_ref_vals = prev_session_close.values

    in_position = False
    bars_held = 0
    entry_date = None
    target_price = np.nan

    for i in range(n):
        today = dates[i]

        if in_position:
            bars_held += 1
            new_day = today != entry_date
            target_hit = (not np.isnan(target_price)) and (closes[i] >= target_price)
            hold_done = bars_held >= hold_barras

            # Salida forzosa: nunca se mantiene la posición más allá de la
            # sesión en la que se abrió (se detecta al llegar la primera
            # barra de la sesión siguiente, usando solo el día de la barra
            # actual y el día de entrada, ambos ya conocidos).
            if new_day or target_hit or hold_done:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                entry_date = None
                target_price = np.nan

        if (not in_position) and entry_sig_vals[i]:
            ref_close = target_ref_vals[i]
            if not np.isnan(ref_close):
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
                entry_date = today
                target_price = ref_close * (1.0 + objetivo_bps / 10000.0)

    return entries, exits