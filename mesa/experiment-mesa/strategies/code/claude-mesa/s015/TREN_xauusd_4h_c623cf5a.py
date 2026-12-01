import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_sess": (2, 15, "int"),
    "m_trail": (2, 12, "int"),
    "hold_mult": (1, 6, "int"),
}


def _broker_hour(df):
    return pd.Series(df.index.hour, index=df.index)


def indicators(df, n_sess, m_trail, hold_mult):
    hour = _broker_hour(df)
    is_h20 = hour == 20

    # Cierre de la barra de hora 20 (NaN en las demás barras)
    close_h20 = df["close"].where(is_h20)
    close_h20_ffill = close_h20.ffill()

    # Referencia: maximo de cierres de hora 20 de las n_sess jornadas previas
    # (excluye la barra actual, solo usa valores ya confirmados)
    prev_h20 = close_h20_ffill.shift(1)
    rolling_max_prev_h20 = prev_h20.rolling(window=n_sess, min_periods=n_sess).max()

    # Trailing stop: minimo de los low de las ultimas m_trail barras (incluye barra actual)
    trail_low = df["low"].rolling(window=m_trail, min_periods=m_trail).min()

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["is_h20"] = is_h20
    out["close_h20"] = close_h20
    out["rolling_max_prev_h20"] = rolling_max_prev_h20
    out["trail_low"] = trail_low
    out["hold_limit"] = float(hold_mult * m_trail)
    return out


def generate_signals(df, n_sess, m_trail, hold_mult):
    n = len(df)
    hour = _broker_hour(df)
    is_h20 = (hour == 20).to_numpy()
    is_h00 = (hour == 0).to_numpy()

    close = df["close"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)

    close_h20 = df["close"].where(hour == 20)
    close_h20_ffill = close_h20.ffill()
    prev_h20 = close_h20_ffill.shift(1)
    rolling_max_prev_h20 = prev_h20.rolling(window=n_sess, min_periods=n_sess).max().to_numpy()

    trail_low = df["low"].rolling(window=m_trail, min_periods=m_trail).min().to_numpy()

    hold_limit = hold_mult * m_trail

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0
    pending_exit = False  # salida pospuesta porque la barra de senal era 00:00

    for i in range(n):
        if in_position:
            bars_since_entry += 1

        if pending_exit:
            # ejecutar la salida en esta barra (ya no es 00:00, o si lo es,
            # se vuelve a posponer)
            if is_h00[i]:
                pass  # sigue siendo no operable, se mantiene pendiente
            else:
                exits[i] = True
                in_position = False
                pending_exit = False
                bars_since_entry = 0
            continue

        if in_position:
            trail_cond = (not np.isnan(trail_low[i])) and (close[i] < trail_low[i])
            time_cond = bars_since_entry >= hold_limit
            if trail_cond or time_cond:
                if is_h00[i]:
                    pending_exit = True
                else:
                    exits[i] = True
                    in_position = False
                    bars_since_entry = 0
            continue

        # No hay posicion abierta: evaluar entrada
        if is_h20[i] and not is_h00[i]:
            ref = rolling_max_prev_h20[i]
            if not np.isnan(ref) and close[i] > ref:
                entries[i] = True
                in_position = True
                bars_since_entry = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s