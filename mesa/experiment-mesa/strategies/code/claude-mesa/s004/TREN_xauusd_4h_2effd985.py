import numpy as np
import pandas as pd

PARAM_SPACE = {
    "trend_win": (50, 300, "int"),
    "quiet_mult": (0.2, 1.2, "float"),
    "exp_mult": (1.0, 4.0, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, trend_win, quiet_mult, exp_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Tendencia: media movil de cierres, calculada solo con datos hasta la barra actual.
    sma_trend = close.rolling(trend_win, min_periods=trend_win).mean()

    # Rango verdadero y ATR20, usando solo la informacion disponible hasta la barra anterior.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(20, min_periods=20).mean()
    atr20_prev = atr20.shift(1)  # "ATR20 hasta t-1"

    bar_range = high - low

    # Mediana de volumen de tics de las 20 barras ANTERIORES (excluye la barra actual).
    vol_med20_prev = volume.shift(1).rolling(20, min_periods=20).median()

    # Umbral de contraccion (eje de quietud), expuesto como continuo.
    quiet_threshold = quiet_mult * atr20_prev

    hour = pd.Series(df.index.hour, index=df.index)

    # exp_mult y hold_max no alteran el calculo de indicadores base (dependen de la
    # barra de entrada, que es path-dependent), pero se exponen como columnas
    # constantes para que quede explicito que son parte del contrato.
    exp_mult_col = pd.Series(exp_mult, index=df.index)
    hold_max_col = pd.Series(hold_max, index=df.index)

    out = pd.DataFrame(
        {
            "sma_trend": sma_trend,
            "atr20_prev": atr20_prev,
            "bar_range": bar_range,
            "vol_med20_prev": vol_med20_prev,
            "quiet_threshold": quiet_threshold,
            "hour": hour,
            "exp_mult": exp_mult_col,
            "hold_max": hold_max_col,
        },
        index=df.index,
    )
    return out


def generate_signals(df, trend_win, quiet_mult, exp_mult, hold_max):
    ind = indicators(df, trend_win, quiet_mult, exp_mult, hold_max)

    close = df["close"].values
    open_ = df["open"].values
    high = df["high"].values
    low = df["low"].values
    volume = df["volume"].values

    sma_trend = ind["sma_trend"].values
    atr20_prev = ind["atr20_prev"].values
    bar_range = ind["bar_range"].values
    vol_med20_prev = ind["vol_med20_prev"].values
    hour = ind["hour"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    pending_exit = False
    last_exit_i = -10**9
    entry_i = -1
    E = R = Lo = 0.0

    for i in range(n):
        if in_position:
            if pending_exit:
                # Barra de 00:00 impidio el cierre previo: se ejecuta ahora,
                # sin reevaluar condiciones.
                exits[i] = True
                in_position = False
                pending_exit = False
                last_exit_i = i
                continue

            hold_count = i - entry_i

            liquidity_event = (
                bar_range[i] >= exp_mult * R
                and close[i] > open_[i]
                and close[i] > E
            )
            invalidation = close[i] <= (Lo - 1.5 * R)
            time_cap = hold_count >= hold_max

            if liquidity_event or invalidation or time_cap:
                if hour[i] == 0:
                    pending_exit = True
                else:
                    exits[i] = True
                    in_position = False
                    last_exit_i = i
        else:
            if (
                np.isnan(sma_trend[i])
                or np.isnan(atr20_prev[i])
                or np.isnan(vol_med20_prev[i])
            ):
                continue

            trend_ok = close[i] > sma_trend[i]
            quiet_ok = bar_range[i] <= quiet_mult * atr20_prev[i]
            vol_ok = volume[i] < vol_med20_prev[i]
            hour_ok = hour[i] != 0
            gap_ok = (i - last_exit_i) >= 5

            if trend_ok and quiet_ok and vol_ok and hour_ok and gap_ok:
                entries[i] = True
                in_position = True
                entry_i = i
                E = close[i]
                R = bar_range[i]
                Lo = low[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits