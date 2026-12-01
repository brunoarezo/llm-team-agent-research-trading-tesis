import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (10, 40, "int"),
    "g_lo": (0.15, 0.9, "float"),
    "g_hi": (0.6, 2.0, "float"),
    "h": (1, 3, "int"),
}


def _session_building_blocks(df, n_atr):
    """Construye, sin usar informacion futura, los bloques necesarios:
    - session_date: fecha calendario de cada barra (atributo propio de la barra).
    - hour: hora de cada barra (atributo propio de la barra, no depende de otras filas).
    - is_first_of_session: True si la barra es la primera de su sesion, determinado
      contando cuantas barras de esa misma fecha aparecieron ANTES (cumcount),
      por lo que solo usa filas pasadas/presentes, nunca futuras.
    - atr_d: ATR diario calculado con sesiones diarias COMPLETAS y desplazado un
      dia, de modo que el ATR usado en la barra de entrada de la sesion d jamas
      incorpora el high/low/close de la propia sesion d (evita fuga de datos).
    - prev_close: cierre de la barra inmediatamente anterior (si la barra actual
      es la primera de la sesion, eso es exactamente el cierre de la ultima
      barra de la sesion anterior).
    """
    session_date = pd.Series(df.index.date, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    daily_high = df["high"].groupby(session_date).max()
    daily_low = df["low"].groupby(session_date).min()
    daily_close = df["close"].groupby(session_date).last()
    prev_daily_close = daily_close.shift(1)

    tr = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - prev_daily_close).abs(),
            (daily_low - prev_daily_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_daily = tr.rolling(int(n_atr), min_periods=int(n_atr)).mean()
    # Se desplaza un dia completo: el ATR usado para la sesion d solo puede
    # construirse con sesiones d-1, d-2, ... completamente cerradas.
    atr_for_entry = atr_daily.shift(1)

    atr_d = session_date.map(atr_for_entry)
    atr_d.index = df.index

    # Posicion dentro de la sesion contando solo filas ya vistas (pasado/presente).
    is_first_of_session = session_date.groupby(session_date).cumcount().eq(0)
    is_first_of_session.index = df.index

    prev_close = df["close"].shift(1)

    return session_date, hour, is_first_of_session, atr_d, prev_close


def indicators(df, n_atr, g_lo, g_hi, h):
    session_date, hour, is_first_of_session, atr_d, prev_close = _session_building_blocks(
        df, n_atr
    )

    gap = (df["open"] - prev_close) / atr_d
    gap = gap.where(is_first_of_session)

    out = pd.DataFrame(index=df.index)
    out["gap"] = gap
    out["atr_d"] = atr_d
    out["prev_close"] = prev_close
    out["is_first_of_session"] = is_first_of_session.astype(float)
    out["hour"] = hour.astype(float)
    return out


def generate_signals(df, n_atr, g_lo, g_hi, h):
    session_date, hour, is_first_of_session, atr_d, prev_close = _session_building_blocks(
        df, n_atr
    )

    gap = (df["open"] - prev_close) / atr_d
    close = df["close"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_first_arr = is_first_of_session.to_numpy()
    gap_arr = gap.to_numpy()
    hour_arr = hour.to_numpy()
    close_arr = close.to_numpy()

    in_position = False
    entry_recover_level = None
    bars_held = 0
    last_valid_hour = 22  # ultima hora de la rejilla fija (14,16,18,20,22) de aapl 2h,
    # es un atributo de calendario propio de la barra, no informacion de otras filas.

    for i in range(n):
        if in_position:
            bars_held += 1
            cond_recover = close_arr[i] >= entry_recover_level
            cond_time = bars_held >= int(h)
            cond_hardstop = hour_arr[i] == last_valid_hour
            if cond_recover or cond_time or cond_hardstop:
                exits.iloc[i] = True
                in_position = False
                entry_recover_level = None
                bars_held = 0

        if (not in_position) and is_first_arr[i]:
            g = gap_arr[i]
            if not np.isnan(g) and (-g_hi <= g <= -g_lo):
                entries.iloc[i] = True
                in_position = True
                entry_recover_level = prev_close.iloc[i]
                bars_held = 0

    return entries, exits