import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (8, 32, "int"),       # ATR(20) diario, centrado en 20
    "k_entry": (0.15, 0.85, "float"),   # umbral de caída del viernes vs ATR, centrado en 0.5
    "k_stop": (0.3, 1.7, "float"),      # distancia del stop vs ATR, centrado en 1.0
}


def _daily_atr_causal(df, atr_period):
    """ATR(atr_period) diario, disponible recién al inicio del día siguiente
    (shift(1) sobre el ATR diario), para no usar el high/low del propio día
    que todavía no ha cerrado. Se reexpande a la frecuencia de df (4h)
    mediante forward-fill por fecha calendario."""
    daily = df.resample("1D").agg({"high": "max", "low": "min", "close": "last"}).dropna()
    prev_close = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_daily = tr.rolling(atr_period, min_periods=atr_period).mean()
    atr_daily_avail = atr_daily.shift(1)  # solo ATR de días ya cerrados

    day_key = pd.Series(df.index.normalize(), index=df.index)
    atr_4h = day_key.map(atr_daily_avail)
    return atr_4h


def indicators(df, atr_period, k_entry, k_stop):
    atr_4h = _daily_atr_causal(df, atr_period)

    # retorno del viernes: cierre de la barra actual vs cierre de 24h antes
    # (6 barras de 4h atrás, jueves misma hora -> viernes misma hora)
    ret_fri = df["close"] / df["close"].shift(6) - 1.0

    # ATR expresado como retorno, para comparar en la misma escala que ret_fri
    ref_price = df["close"].shift(6)
    atr_as_return = atr_4h / ref_price
    threshold = k_entry * atr_as_return

    stop_distance = k_stop * atr_4h

    is_friday_close = (df.index.dayofweek == 4) & (df.index.hour == 20)
    is_monday_noon_or_later = (df.index.dayofweek == 0) & (df.index.hour >= 12)

    out = pd.DataFrame(
        {
            "atr_daily_price": atr_4h,
            "ret_friday": ret_fri,
            "entry_threshold_return": threshold,
            "stop_distance_price": stop_distance,
            "is_friday_close": is_friday_close.astype(float),
            "is_monday_exit_window": is_monday_noon_or_later.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_period, k_entry, k_stop):
    ind = indicators(df, atr_period, k_entry, k_stop)

    ret_fri = ind["ret_friday"]
    threshold = ind["entry_threshold_return"]
    atr_4h = ind["atr_daily_price"]

    is_friday_close = (df.index.dayofweek == 4) & (df.index.hour == 20)

    # condición de debilidad: retorno negativo del viernes cuya magnitud
    # supera el umbral (ambas condiciones deben cumplirse simultáneamente,
    # sin contradicción: una caída negativa cuyo valor absoluto es grande)
    entry_condition = (
        is_friday_close
        & (ret_fri < 0)
        & (ret_fri.abs() > threshold)
        & threshold.notna()
        & ret_fri.notna()
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    dow = df.index.dayofweek.to_numpy()
    hour = df.index.hour.to_numpy()
    atr_vals = atr_4h.to_numpy()
    entry_flags = entry_condition.to_numpy()

    in_position = False
    stop_level = None
    n = len(df)

    for i in range(n):
        if not in_position:
            if entry_flags[i] and not np.isnan(atr_vals[i]):
                entries.iat[i] = True
                in_position = True
                stop_level = close[i] - k_stop * atr_vals[i]
        else:
            hit_stop = low[i] <= stop_level
            scheduled_exit = (dow[i] == 0) and (hour[i] >= 12)
            if hit_stop or scheduled_exit:
                exits.iat[i] = True
                in_position = False
                stop_level = None

    return entries, exits