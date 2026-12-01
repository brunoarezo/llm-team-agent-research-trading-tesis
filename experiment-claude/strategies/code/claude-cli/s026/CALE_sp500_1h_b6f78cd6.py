import pandas as pd
import numpy as np

# Horas fijas del ciclo horario (no son parámetros libres: definen la
# geometría del bloque de calendario, no se optimizan).
ASIAN_START_HOUR = 22    # hora aprox. del cierre de EE. UU. -> inicio ventana asiática
EUROPEAN_OPEN_HOUR = 7   # hora aprox. de apertura europea -> barra de entrada

PARAM_SPACE = {
    "min_move": (0.2, 3.0, "float"),
    "atr_len": (5, 40, "int"),
    "hold_bars": (2, 12, "int"),
    "target_atr": (0.3, 3.0, "float"),
}


def _asian_session_stats(df, atr_len):
    idx = df.index
    hour = idx.hour
    date = idx.normalize()

    evening_mask = hour >= ASIAN_START_HOUR
    morning_mask = hour < EUROPEAN_OPEN_HOUR
    entry_hour_mask = pd.Series(hour == EUROPEAN_OPEN_HOUR, index=idx)

    # Etiqueta cada barra de la ventana asiática con la fecha del día
    # europeo (de apertura) al que pertenece esa ventana.
    session_date = pd.Series(pd.NaT, index=idx, dtype="datetime64[ns]")
    session_date.loc[evening_mask] = date[evening_mask] + pd.Timedelta(days=1)
    session_date.loc[morning_mask] = date[morning_mask]
    in_window = session_date.notna()

    price_diff = df["close"].diff()
    windowed_diff = price_diff.where(in_window)
    # Suma acumulada causal dentro de cada ventana (solo usa barras pasadas
    # de esa misma ventana).
    cum_move = windowed_diff.groupby(session_date).cumsum()

    windowed_high = df["high"].where(in_window)
    windowed_low = df["low"].where(in_window)

    # Un valor por día: el total del movimiento asiático y el rango
    # asiático, agregados una vez que la ventana de ese día ya cerró.
    daily_total_move = cum_move.groupby(session_date).last()
    daily_high = windowed_high.groupby(session_date).max()
    daily_low = windowed_low.groupby(session_date).min()
    daily_range = (daily_high - daily_low)

    # ATR del tramo asiático: media móvil del rango sobre los últimos
    # atr_len días, desplazada un día para no incluir la sesión actual.
    daily_atr = daily_range.rolling(atr_len, min_periods=atr_len).mean().shift(1)

    entry_date_series = pd.Series(date, index=idx)
    asian_return = entry_date_series.map(daily_total_move)
    asian_atr = entry_date_series.map(daily_atr)

    # Solo se exponen (y se usan) en la barra de apertura europea: en
    # cualquier barra anterior de la propia ventana el total todavía no
    # estaría cerrado y mostrarlo sería mirar al futuro.
    asian_return = asian_return.where(entry_hour_mask)
    asian_atr = asian_atr.where(entry_hour_mask)

    return asian_return, asian_atr, entry_hour_mask


def indicators(df, min_move, atr_len, hold_bars, target_atr):
    asian_return, asian_atr, entry_hour_mask = _asian_session_stats(df, atr_len)

    out = pd.DataFrame(index=df.index)
    out["asian_return"] = asian_return
    out["asian_atr"] = asian_atr
    out["threshold"] = min_move * asian_atr
    out["is_open_hour"] = entry_hour_mask.astype(float)
    return out


def generate_signals(df, min_move, atr_len, hold_bars, target_atr):
    ind = indicators(df, min_move, atr_len, hold_bars, target_atr)
    asian_return = ind["asian_return"]
    asian_atr = ind["asian_atr"]
    is_open_hour = ind["is_open_hour"] > 0.5

    raw_entry = (
        is_open_hour
        & asian_return.notna()
        & asian_atr.notna()
        & (asian_return < 0)
        & (asian_return.abs() > (min_move * asian_atr))
    )
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    raw_entry_arr = raw_entry.to_numpy()
    atr_arr = asian_atr.to_numpy()

    in_position = False
    entry_i = -1
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_i
            price_recovered = (close[i] - entry_price) >= (target_atr * entry_atr)
            time_expired = bars_held >= hold_bars
            if price_recovered or time_expired:
                exits.iloc[i] = True
                in_position = False
        elif raw_entry_arr[i]:
            entries.iloc[i] = True
            in_position = True
            entry_i = i
            entry_price = close[i]
            entry_atr = atr_arr[i]

    return entries, exits