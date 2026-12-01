import pandas as pd
import numpy as np


PARAM_SPACE = {
    "fix_hour": (13, 17, "int"),   # hora (en la zona horaria del índice) en la que CIERRA la barra de 30min que coincide con la fijación vespertina de Londres
    "ret_k": (0.5, 3.0, "float"),  # múltiplos de la desv. típica de retornos de 30min que debe superar el retorno de la barra del fixing
    "vol_n": (10, 60, "int"),      # nº de barras usadas para la volatilidad de referencia y nº de días usados para la mediana de volumen por franja horaria
    "vol_mult": (0.8, 2.0, "float"),  # múltiplo sobre la mediana de volumen de la misma franja horaria que debe superar la barra del fixing
    "hold_bars": (1, 6, "int"),    # nº de barras de 30min que se mantiene la posición tras la entrada
}


def indicators(df, fix_hour, ret_k, vol_n, vol_mult, hold_bars):
    close = df["close"]
    volume = df["volume"]

    # Retorno de cada barra ya cerrada (no usa nada posterior a su propio cierre)
    bar_return = close.pct_change()

    # Volatilidad de referencia: desv. típica de los retornos de 30min de las
    # últimas vol_n barras (incluye la barra actual, todas ya cerradas)
    roll_std = bar_return.rolling(vol_n, min_periods=max(5, vol_n // 3)).std()

    # Barra cuyo CIERRE coincide con la ventana de fijación: se asume que el
    # índice marca la apertura de la barra de 30min, así que su cierre es
    # index + 30min.
    close_time = df.index + pd.Timedelta(minutes=30)
    is_fix_bar = pd.Series(
        (close_time.hour == fix_hour) & (close_time.minute == 0), index=df.index
    )

    # Mediana de volumen de la misma franja horaria (mismo hour:minute de
    # apertura) en las últimas vol_n ocurrencias de esa franja -> solo usa
    # historia pasada de esa misma franja, causal.
    slot = df.index.hour * 100 + df.index.minute
    vol_median_slot = volume.groupby(slot, group_keys=False).transform(
        lambda s: s.rolling(vol_n, min_periods=max(5, vol_n // 5)).median()
    )

    denom_std = roll_std.replace(0, np.nan)
    denom_vol = (vol_median_slot * vol_mult).replace(0, np.nan)

    ratio_ret = bar_return / denom_std
    ratio_vol = volume / denom_vol

    out = pd.DataFrame(
        {
            "bar_return": bar_return,
            "roll_std": roll_std,
            "is_fix_bar": is_fix_bar.astype(int),
            "volume": volume,
            "vol_median_slot": vol_median_slot,
            "ratio_ret": ratio_ret,
            "ratio_vol": ratio_vol,
        },
        index=df.index,
    )
    return out


def generate_signals(df, fix_hour, ret_k, vol_n, vol_mult, hold_bars):
    ind = indicators(df, fix_hour, ret_k, vol_n, vol_mult, hold_bars)

    is_fix_bar = ind["is_fix_bar"] == 1

    # (a) retorno de la barra del fixing positivo y superior a ret_k * std
    cond_a = (ind["bar_return"] > 0) & (
        ind["bar_return"] > ret_k * ind["roll_std"]
    ) & ind["roll_std"].notna()

    # (b) volumen de la barra del fixing por encima de vol_mult * mediana
    #     de volumen de la misma franja horaria
    cond_b = (ind["volume"] > vol_mult * ind["vol_median_slot"]) & ind[
        "vol_median_slot"
    ].notna()

    fix_signal = is_fix_bar & cond_a & cond_b

    # La señal se evalúa con la barra del fixing ya CERRADA; se opera en la
    # apertura de la barra siguiente -> desplazamiento hacia adelante (no
    # usa información futura, solo "recuerda" el valor de la barra anterior).
    entries = fix_signal.shift(1).fillna(False).astype(bool)

    n = len(df)
    close_arr = df["close"].to_numpy()
    open_arr = df["open"].to_numpy()
    entries_arr = entries.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    entry_positions = np.where(entries_arr)[0]
    for pos in entry_positions:
        fix_pos = pos - 1
        if fix_pos < 0:
            continue
        fix_open = open_arr[fix_pos]

        max_pos = min(pos + hold_bars, n - 1)
        exit_pos = max_pos
        for j in range(pos, max_pos + 1):
            if close_arr[j] < fix_open:
                exit_pos = j
                break
        exits_arr[exit_pos] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits