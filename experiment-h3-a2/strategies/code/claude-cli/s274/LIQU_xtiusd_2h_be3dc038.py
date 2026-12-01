import pandas as pd
import numpy as np

PARAM_SPACE = {
    "down_n": (2, 6, "int"),
    "vol_k": (1.0, 3.0, "float"),
    "vol_n": (10, 50, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, down_n, vol_k, vol_n, hold_max):
    """
    Valores continuos intermedios usados por la estrategia.
    Todo se calcula con información estrictamente anterior a la barra
    actual (shift(1) antes de cualquier rolling), salvo el propio
    OHLC de la barra en curso, que sí puede usarse porque se opera
    en su cierre.
    """
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Bandera de barra bajista (información propia de cada barra, no futura)
    bearish = (close < open_).astype(float)

    # Nº de barras bajistas entre las down_n anteriores a la barra actual
    seq_bearish_count = bearish.shift(1).rolling(down_n).sum()

    # Volumen acumulado de esas down_n barras previas
    seq_vol_sum = volume.shift(1).rolling(down_n).sum()

    # Volumen medio de referencia (vol_n barras previas a la secuencia)
    vol_baseline = volume.shift(1).rolling(vol_n).mean()

    # Ratio de actividad de la secuencia bajista frente al promedio
    vol_ratio = seq_vol_sum / vol_baseline

    # High de la barra inmediatamente anterior (última de la secuencia bajista)
    reentry_ref_high = high.shift(1)

    # High de la primera barra de la secuencia bajista (objetivo de recuperación)
    seq_first_high = high.shift(down_n)

    # Mínimo de la secuencia bajista (nivel de invalidación)
    seq_min_low = low.shift(1).rolling(down_n).min()

    out = pd.DataFrame(
        {
            "bearish": bearish,
            "seq_bearish_count": seq_bearish_count,
            "seq_vol_sum": seq_vol_sum,
            "vol_baseline": vol_baseline,
            "vol_ratio": vol_ratio,
            "reentry_ref_high": reentry_ref_high,
            "seq_first_high": seq_first_high,
            "seq_min_low": seq_min_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, down_n, vol_k, vol_n, hold_max):
    ind = indicators(df, down_n, vol_k, vol_n, hold_max)

    n = len(df)
    # Copias explícitas y escribibles: nunca se opera sobre vistas de df
    close = np.array(df["close"].to_numpy(), dtype=float, copy=True)
    seq_bearish_count = np.array(ind["seq_bearish_count"].to_numpy(), dtype=float, copy=True)
    seq_vol_sum = np.array(ind["seq_vol_sum"].to_numpy(), dtype=float, copy=True)
    vol_baseline = np.array(ind["vol_baseline"].to_numpy(), dtype=float, copy=True)
    reentry_ref_high = np.array(ind["reentry_ref_high"].to_numpy(), dtype=float, copy=True)
    seq_first_high = np.array(ind["seq_first_high"].to_numpy(), dtype=float, copy=True)
    seq_min_low = np.array(ind["seq_min_low"].to_numpy(), dtype=float, copy=True)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    target_high = np.nan
    stop_low = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_now = False

            if not np.isnan(target_high) and close[i] >= target_high:
                exit_now = True
            elif not np.isnan(stop_low) and close[i] < stop_low:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True

            if exit_now:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                target_high = np.nan
                stop_low = np.nan
        else:
            cond = (
                not np.isnan(seq_bearish_count[i])
                and seq_bearish_count[i] == down_n
                and not np.isnan(seq_vol_sum[i])
                and not np.isnan(vol_baseline[i])
                and vol_baseline[i] > 0
                and seq_vol_sum[i] > vol_k * vol_baseline[i]
                and not np.isnan(reentry_ref_high[i])
                and close[i] > reentry_ref_high[i]
                and not np.isnan(seq_first_high[i])
                and not np.isnan(seq_min_low[i])
            )

            if cond:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
                target_high = seq_first_high[i]
                stop_low = seq_min_low[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits