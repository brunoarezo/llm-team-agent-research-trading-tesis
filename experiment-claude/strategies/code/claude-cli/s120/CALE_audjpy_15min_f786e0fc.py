import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fix_offset_min": (30, 90, "int"),   # minuto del día (UTC) que marca la ventana de fixing de Tokio (~55 = 00:55 UTC = 09:55 JST)
    "n_atr": (10, 40, "int"),            # barras previas a la ventana usadas para el ATR de referencia
    "umbral_z": (0.5, 3.0, "float"),     # umbral de retorno normalizado de la barra de fixing
    "hold_bars": (4, 12, "int"),         # barras de 15min máximas en la posición (salida por tiempo)
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    a = df["high"] - df["low"]
    b = (df["high"] - prev_close).abs()
    c = (df["low"] - prev_close).abs()
    return pd.concat([a, b, c], axis=1).max(axis=1)


def indicators(df, fix_offset_min, n_atr, umbral_z, hold_bars):
    tr = _true_range(df)
    # ATR calculado solo con barras estrictamente anteriores a la barra actual
    # (shift(1) evita usar el rango de la propia barra de fixing).
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean().shift(1)

    minute_of_day = df.index.hour * 60 + df.index.minute
    minute_of_day = pd.Series(minute_of_day, index=df.index)

    # Barra de 15min cuyo intervalo [inicio, inicio+15) contiene fix_offset_min.
    is_fix_bar = (minute_of_day <= fix_offset_min) & ((minute_of_day + 15) > fix_offset_min)
    is_fix_bar = is_fix_bar.astype(int)

    bar_return = df["close"] - df["open"]
    ret_z = bar_return / atr.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "atr": atr,
            "minute_of_day": minute_of_day.astype(float),
            "is_fix_bar": is_fix_bar,
            "bar_return": bar_return,
            "ret_z": ret_z,
        },
        index=df.index,
    )
    return out


def generate_signals(df, fix_offset_min, n_atr, umbral_z, hold_bars):
    ind = indicators(df, fix_offset_min, n_atr, umbral_z, hold_bars)
    ret_z = ind["ret_z"]
    is_fix_bar = ind["is_fix_bar"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    open_arr = df["open"].to_numpy()
    close_arr = df["close"].to_numpy()
    ret_z_arr = ret_z.to_numpy()
    is_fix_arr = is_fix_bar.to_numpy()

    in_position = False
    target_level = np.nan
    hold_count = 0

    for i in range(n):
        if in_position:
            hold_count += 1
            recovered = close_arr[i] >= target_level
            if recovered or hold_count >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                target_level = np.nan
                hold_count = 0
            continue

        if i == 0:
            continue

        prev_is_fix = is_fix_arr[i - 1] == 1
        prev_z = ret_z_arr[i - 1]
        if prev_is_fix and not np.isnan(prev_z) and prev_z < -umbral_z:
            entries.iloc[i] = True
            in_position = True
            target_level = open_arr[i - 1]  # apertura de la barra de fixing (i-1)
            hold_count = 0

    return entries, exits