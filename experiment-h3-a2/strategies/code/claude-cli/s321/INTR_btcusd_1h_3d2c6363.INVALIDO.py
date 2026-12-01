import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dias_ref": (10, 60, "int"),
    "factor_actividad": (0.3, 1.2, "float"),
    "k_atr": (0.5, 3.0, "float"),
    "hora_ini": (0, 20, "int"),
    "hold_max": (3, 24, "int"),
}

_ATR_N = 14  # periodo fijo de ATR (no es parametro libre)


def indicators(df, dias_ref, factor_actividad, k_atr, hora_ini, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    hour = df.index.hour

    # ATR causal (usa solo barras hasta la actual, ya cerrada)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(_ATR_N, min_periods=_ATR_N).mean()

    # Mediana de volumen de esa misma hora del dia, sobre apariciones PASADAS
    # (shift(1) excluye la barra actual, rolling toma solo historia previa)
    min_p = max(5, dias_ref // 3)
    vol_median = volume.groupby(hour).transform(
        lambda s: s.shift(1).rolling(dias_ref, min_periods=min_p).median()
    )

    # Desplazamiento de la barra cerrada (en unidades de precio)
    disp = close - open_

    # Ventana horaria de baja actividad estructural: [hora_ini, hora_ini+3]
    hora_fin = hora_ini + 3
    in_window = pd.Series((hour >= hora_ini) & (hour <= hora_fin), index=df.index)

    low_activity = volume < (factor_actividad * vol_median)
    displaced = (disp < 0) & (disp.abs() > (k_atr * atr))

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["vol_median"] = vol_median
    out["disp"] = disp
    out["in_window"] = in_window.astype(float)
    out["low_activity"] = low_activity.astype(float)
    out["displaced"] = displaced.astype(float)
    return out


def generate_signals(df, dias_ref, factor_actividad, k_atr, hora_ini, hold_max):
    ind = indicators(df, dias_ref, factor_actividad, k_atr, hora_ini, hold_max)
    atr = ind["atr"]

    signal_bar = (
        ind["low_activity"].astype(bool)
        & ind["displaced"].astype(bool)
        & ind["in_window"].astype(bool)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    open_v = df["open"].values
    close_v = df["close"].values
    atr_v = atr.values
    sig = signal_bar.values

    in_position = False
    ref_open = np.nan     # apertura de la barra que genero el desplazamiento
    stop_level = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            reverted = close_v[i] >= ref_open
            timed_out = bars_held >= hold_max
            stopped = close_v[i] <= stop_level
            if reverted or timed_out or stopped:
                exits.iloc[i] = True
                in_position = False
                ref_open = np.nan
                stop_level = np.nan
                bars_held = 0
            continue

        # Barra i-1 genero la senal (baja actividad + desplazamiento + ventana
        # horaria) -> entrada larga en la apertura de la barra siguiente (i)
        if i > 0 and sig[i - 1] and not np.isnan(atr_v[i - 1]):
            entries.iloc[i] = True
            in_position = True
            ref_open = open_v[i - 1]
            entry_price = open_v[i]
            stop_level = entry_price - k_atr * atr_v[i - 1]
            bars_held = 0

    return entries, exits