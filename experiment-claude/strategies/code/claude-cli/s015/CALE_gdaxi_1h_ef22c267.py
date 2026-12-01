import pandas as pd
import numpy as np

PARAM_SPACE = {
    "q": (0.3, 3.0, "float"),          # umbral: caida del viernes vs ATR de sesiones
    "atr_period": (10, 30, "int"),     # ventana del ATR diario (sesiones)
    "h": (2, 8, "int"),                # barras de 1h tras la entrada para salida por tiempo
    "r": (0.5, 3.0, "float"),          # stop de retroceso en multiplos de ATR
}


def _session_features(df, atr_period):
    """Construye, a nivel de sesion (dia), el movimiento intradia y el ATR
    calculados exclusivamente con sesiones ya cerradas, y los referencia al
    dia calendario de cada barra."""
    date_key = pd.Series(df.index.date, index=df.index)

    grp = df.groupby(date_key)
    daily_open = grp["open"].first()
    daily_high = grp["high"].max()
    daily_low = grp["low"].min()
    daily_close = grp["close"].last()

    weekday = pd.Series(
        [pd.Timestamp(d).weekday() for d in daily_open.index],
        index=daily_open.index,
    )

    prev_close = daily_close.shift(1)
    tr = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - prev_close).abs(),
            (daily_low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    daily_move = daily_close - daily_open

    # Estado de la sesion PREVIA (shift(1) a nivel de sesion == la sesion
    # inmediatamente anterior en el calendario de cotizacion, es decir el
    # viernes cuando la fila actual es un lunes que sigue a ese viernes).
    prev_weekday = weekday.shift(1)
    prev_move = daily_move.shift(1)
    prev_atr = atr.shift(1)

    is_monday = weekday == 0
    prev_is_friday = prev_weekday == 4

    monday_qualifies = (
        is_monday
        & prev_is_friday
        & (prev_move < 0)
        & (prev_move.abs() > 0)  # placeholder, el umbral real se aplica fuera
    )

    daily = pd.DataFrame(
        {
            "weekday": weekday,
            "is_monday": is_monday,
            "prev_is_friday": prev_is_friday,
            "prev_move": prev_move,
            "prev_atr": prev_atr,
        }
    )
    return daily, date_key


def indicators(df, q, atr_period, h, r):
    daily, date_key = _session_features(df, atr_period)

    prev_move_bar = date_key.map(daily["prev_move"])
    prev_atr_bar = date_key.map(daily["prev_atr"])
    is_monday_bar = date_key.map(daily["is_monday"]).fillna(False)
    prev_is_friday_bar = date_key.map(daily["prev_is_friday"]).fillna(False)

    threshold = q * prev_atr_bar
    friday_drop_ok = (prev_move_bar < 0) & (prev_move_bar.abs() > threshold)

    monday_qualifies = (is_monday_bar & prev_is_friday_bar & friday_drop_ok).astype(float)

    bar_pos_in_day = date_key.groupby(date_key).cumcount()
    bar_pos_in_day = pd.Series(bar_pos_in_day.values, index=df.index)

    stop_distance = r * prev_atr_bar

    out = pd.DataFrame(
        {
            "friday_move": prev_move_bar,
            "friday_atr": prev_atr_bar,
            "friday_threshold": threshold,
            "monday_qualifies": monday_qualifies,
            "bar_pos_in_day": bar_pos_in_day.astype(float),
            "stop_distance": stop_distance,
            "hold_bars": float(h),
        },
        index=df.index,
    )
    return out


def generate_signals(df, q, atr_period, h, r):
    ind = indicators(df, q, atr_period, h, r)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    monday_ok = ind["monday_qualifies"] > 0.5
    is_second_bar = ind["bar_pos_in_day"] == 1

    entry_mask = (monday_ok & is_second_bar).fillna(False)
    entries[entry_mask.values] = True

    stop_distance = ind["stop_distance"]
    open_ = df["open"].values
    low_ = df["low"].values

    entry_positions = np.where(entries.values)[0]

    for pos in entry_positions:
        entry_price = open_[pos]
        sd = stop_distance.iloc[pos]
        if pd.isna(sd):
            sd = 0.0
        stop_price = entry_price - sd

        target_pos = min(pos + h, n - 1)
        exit_pos = target_pos
        for j in range(pos + 1, target_pos + 1):
            if low_[j] <= stop_price:
                exit_pos = j
                break

        exits.iloc[exit_pos] = True

    return entries, exits