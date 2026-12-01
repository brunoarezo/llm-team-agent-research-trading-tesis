import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (10, 15, "int"),
    "hora_inicio_sesion": (0, 5, "int"),
    "umbral_ret": (0.3, 2.5, "float"),
    "n_atr": (5, 30, "int"),
    "hold_bars": (3, 12, "int"),
}


def _atr(df, n_atr):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n_atr, min_periods=n_atr).mean()


def indicators(df, hora_entrada, hora_inicio_sesion, umbral_ret, n_atr, hold_bars):
    hour = df.index.hour

    atr = _atr(df, n_atr)

    # Marca el inicio de cada sesion asiatica (primera barra de la hora de inicio)
    is_session_start = (hour == hora_inicio_sesion) & (hour != pd.Series(hour, index=df.index).shift(1).fillna(-1))

    # id de sesion: cuenta cuantas veces se ha iniciado una sesion hasta la barra actual
    session_id = is_session_start.astype(int).cumsum()

    # precio de referencia = close de la barra de inicio de sesion, propagado hacia adelante
    session_open_close = df["close"].where(is_session_start)
    session_open_close = session_open_close.groupby(session_id).transform(
        lambda s: s.ffill()
    )

    ret_sesion = (df["close"] - session_open_close) / session_open_close

    ret_atr = ret_sesion / atr.replace(0, np.nan) * df["close"]

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["session_id"] = session_id
    out["session_open_close"] = session_open_close
    out["ret_sesion"] = ret_sesion
    out["ret_atr"] = ret_atr
    out["hour"] = hour
    return out


def generate_signals(df, hora_entrada, hora_inicio_sesion, umbral_ret, n_atr, hold_bars):
    ind = indicators(df, hora_entrada, hora_inicio_sesion, umbral_ret, n_atr, hold_bars)

    hour = ind["hour"]
    ret_atr = ind["ret_atr"]

    valid = ret_atr.notna()

    entries = (hour == hora_entrada) & (ret_atr < -umbral_ret) & valid
    entries = entries.fillna(False)

    entry_idx = np.flatnonzero(entries.to_numpy())
    exits = pd.Series(False, index=df.index)
    n = len(df)
    exit_positions = entry_idx + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    exits.iloc[exit_positions] = True

    return entries, exits