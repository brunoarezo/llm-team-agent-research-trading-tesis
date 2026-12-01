import pandas as pd
import numpy as np

ACT_LOOKBACK = 20  # número de ocurrencias previas de la misma hora del día usadas para el perfil de actividad (constante interna, no libre)

PARAM_SPACE = {
    "ventana_inicio": (15, 23, "int"),
    "act_umbral": (0.3, 1.0, "float"),
    "desp_umbral": (0.0005, 0.004, "float"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, ventana_inicio, act_umbral, desp_umbral, hold_bars):
    close = df["close"]
    volume = df["volume"]
    hour = pd.Series(df.index.hour, index=df.index)

    # Volumen medio histórico para la MISMA hora del día (solo datos pasados,
    # agrupando por hora y usando rolling + shift(1) para excluir la barra actual).
    same_hour_vol_mean = (
        volume.groupby(hour)
        .transform(lambda s: s.rolling(ACT_LOOKBACK, min_periods=max(3, ACT_LOOKBACK // 4)).mean().shift(1))
    )
    tics_ratio = volume / same_hour_vol_mean

    # Retorno acumulado de las últimas 2 barras cerradas (sin usar futuro).
    cum_return_2 = close.pct_change(2)

    # Media de cierres de las últimas act_lookback barras (solo pasado/actual, sin desplazamiento futuro).
    price_mean = close.rolling(ACT_LOOKBACK, min_periods=max(3, ACT_LOOKBACK // 4)).mean()

    # Distancia (en horas, 0-23) desde ventana_inicio, para ubicar la ventana horaria con wraparound.
    window_offset = (hour - ventana_inicio) % 24

    out = pd.DataFrame(
        {
            "tics_ratio": tics_ratio,
            "cum_return_2": cum_return_2,
            "price_mean": price_mean,
            "window_offset": window_offset.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, ventana_inicio, act_umbral, desp_umbral, hold_bars):
    ind = indicators(df, ventana_inicio, act_umbral, desp_umbral, hold_bars)
    close = df["close"]

    in_window = ind["window_offset"] < 6
    low_activity = ind["tics_ratio"] < act_umbral
    adverse_move = ind["cum_return_2"] < -desp_umbral

    raw_signal = (in_window & low_activity & adverse_move).fillna(False)

    valid = ind["tics_ratio"].notna() & ind["cum_return_2"].notna() & ind["price_mean"].notna()
    raw_signal = raw_signal & valid

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_i = -1
    n = len(df)
    price_mean_vals = ind["price_mean"].values
    close_vals = close.values
    raw_vals = raw_signal.values

    for i in range(n):
        if not in_position:
            if raw_vals[i]:
                entries.iat[i] = True
                in_position = True
                entry_i = i
        else:
            bars_held = i - entry_i
            pm = price_mean_vals[i]
            recovered = (not np.isnan(pm)) and (close_vals[i] >= pm)
            if bars_held >= hold_bars or recovered:
                exits.iat[i] = True
                in_position = False

    return entries, exits