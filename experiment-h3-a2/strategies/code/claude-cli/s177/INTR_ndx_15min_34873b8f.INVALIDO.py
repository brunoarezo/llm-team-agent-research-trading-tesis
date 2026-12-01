import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_minutes": (5, 45, "int"),     # minutos antes del cierre de contado en los que arranca la barra de entrada
    "ret_thr": (0.5, 3.0, "float"),      # umbral de caida intradia, en desviaciones tipicas del retorno diario
    "hold_bars": (1, 12, "int"),         # barras de 15min que se mantiene la posicion tras la entrada
    "tp_atr": (0.5, 4.0, "float"),       # objetivo de salida anticipada, en multiplos de ATR(20) desde la entrada
    "vol_lookback": (10, 40, "int"),     # numero de sesiones usadas para estimar la volatilidad diaria de referencia
}

_CASH_CLOSE_MIN = 16 * 60  # 16:00, cierre de contado en hora local del indice (America/New_York)
_ATR_WINDOW = 20


def _daily_prior_vol(df, vol_lookback):
    """Volatilidad (std) del retorno diario completo (open->close), conocida
    al INICIO de cada sesion, es decir calculada solo con sesiones ANTERIORES
    ya cerradas (shift(1) a nivel diario, sin usar el propio dia en curso)."""
    date_key = pd.Series(df.index.normalize(), index=df.index)
    daily = df.groupby(date_key).agg(day_open=("open", "first"), day_close=("close", "last"))
    daily_ret = (daily["day_close"] - daily["day_open"]) / daily["day_open"]
    daily_vol = daily_ret.rolling(vol_lookback, min_periods=vol_lookback).std()
    daily_vol_prior = daily_vol.shift(1)
    return date_key.map(daily_vol_prior)


def indicators(df, entry_minutes, ret_thr, hold_bars, tp_atr, vol_lookback):
    date_key = pd.Series(df.index.normalize(), index=df.index)

    # retorno acumulado de la sesion en curso, ya materializado hasta la barra actual
    session_open = df.groupby(date_key)["open"].transform("first")
    cum_return = (df["close"] - session_open) / session_open

    # volatilidad diaria de referencia, conocida antes de que empiece la sesion actual
    vol_prior = _daily_prior_vol(df, vol_lookback)

    # minutos que faltan para el cierre de contado, segun la hora de inicio de la barra
    minute_of_day = df.index.hour * 60 + df.index.minute
    minutes_to_close = pd.Series(_CASH_CLOSE_MIN - minute_of_day, index=df.index).astype(float)

    # ATR(20) causal, con el cierre previo
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(_ATR_WINDOW, min_periods=_ATR_WINDOW).mean()

    # distancia (en unidades de retorno) entre la caida acumulada y el umbral requerido:
    # valores negativos indican que la condicion de entrada por precio se cumple
    threshold_gap = cum_return - (-ret_thr * vol_prior)

    out = pd.DataFrame({
        "cum_return": cum_return,
        "vol_prior": vol_prior,
        "minutes_to_close": minutes_to_close,
        "atr": atr,
        "threshold_gap": threshold_gap,
    }, index=df.index)
    return out


def generate_signals(df, entry_minutes, ret_thr, hold_bars, tp_atr, vol_lookback):
    ind = indicators(df, entry_minutes, ret_thr, hold_bars, tp_atr, vol_lookback)

    # la barra de entrada es la mas cercana al instante "entry_minutes antes del cierre"
    is_entry_time = (ind["minutes_to_close"] - entry_minutes).abs() <= 7.5

    is_bearish_enough = (
        ind["vol_prior"].notna()
        & (ind["vol_prior"] > 0)
        & (ind["cum_return"] < (-ret_thr * ind["vol_prior"]))
    )

    entries = (is_entry_time & is_bearish_enough).fillna(False)

    n = len(df)
    close_arr = df["close"].to_numpy()
    high_arr = df["high"].to_numpy()
    atr_arr = ind["atr"].to_numpy()

    exits_arr = np.zeros(n, dtype=bool)
    entry_idxs = np.flatnonzero(entries.to_numpy())

    for i in entry_idxs:
        entry_price = close_arr[i]
        atr_i = atr_arr[i]
        target = entry_price + tp_atr * atr_i if not np.isnan(atr_i) else np.inf

        max_exit = min(i + hold_bars, n - 1)
        exit_i = max_exit
        for j in range(i + 1, max_exit + 1):
            if high_arr[j] >= target:
                exit_i = j
                break
        exits_arr[exit_i] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries.astype(bool), exits.astype(bool)