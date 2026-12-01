import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fix_hour": (13, 17, "int"),     # hora UTC de inicio de la barra de 30min que cubre el fix (minuto :30)
    "atr_n": (5, 30, "int"),         # periodo del ATR usado para normalizar el desplazamiento
    "k": (0.3, 3.0, "float"),        # umbral de desplazamiento normalizado (negativo) para disparar la entrada
    "vol_mult": (1.0, 3.0, "float"), # múltiplo de la mediana de volumen de tics para confirmar flujo de fix
    "hold_bars": (2, 10, "int"),     # nº de barras de 30min tras la entrada antes de salir por tiempo
}


def indicators(df, fix_hour, atr_n, k, vol_mult, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    # ATR causal (solo usa datos hasta la barra actual, ya cerrada)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Desplazamiento de la barra ya cerrada, normalizado por ATR
    displacement = (close - open_) / atr.replace(0, np.nan)

    # Barra de fijación: la de 30min que empieza a las fix_hour:30 UTC
    is_fix_bar = (df.index.hour == fix_hour) & (df.index.minute == 30)

    # Mediana de volumen de tics a la misma hora del día, sobre las últimas 20 sesiones
    # anteriores (shift(1) evita incluir la barra actual, sin mirar al futuro)
    time_key = df.index.hour * 60 + df.index.minute
    vol_median_20 = volume.groupby(time_key).transform(
        lambda s: s.shift(1).rolling(20, min_periods=5).median()
    )
    vol_ratio = volume / vol_median_20.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "atr": atr,
            "displacement": displacement,
            "is_fix_bar": is_fix_bar,
            "vol_ratio": vol_ratio,
            "fix_low": low.where(is_fix_bar),
        },
        index=df.index,
    )
    return out


def generate_signals(df, fix_hour, atr_n, k, vol_mult, hold_bars):
    ind = indicators(df, fix_hour, atr_n, k, vol_mult, hold_bars)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    low = df["low"].values
    is_fix_bar = ind["is_fix_bar"].values
    displacement = ind["displacement"].values
    vol_ratio = ind["vol_ratio"].values
    fix_low_arr = ind["fix_low"].values

    in_position = False
    bars_since_entry = 0
    stop_level = np.nan

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            # Salida por tiempo (reversión rápida del fix) o por ruptura del mínimo
            # de la barra de fijación que originó la entrada
            if low[i] < stop_level or bars_since_entry >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                bars_since_entry = 0
                stop_level = np.nan
            continue

        if is_fix_bar[i] and not np.isnan(displacement[i]) and not np.isnan(vol_ratio[i]):
            if displacement[i] < -k and vol_ratio[i] > vol_mult:
                entries.iloc[i] = True
                in_position = True
                bars_since_entry = 0
                stop_level = fix_low_arr[i]

    return entries, exits