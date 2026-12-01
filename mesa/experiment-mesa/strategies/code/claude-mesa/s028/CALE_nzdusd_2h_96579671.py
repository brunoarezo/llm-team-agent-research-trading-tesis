import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "sobretiro_min": (0.3, 1.2, "float"),
    "cierre_min": (0.2, 0.65, "float"),
    "tenencia": (1, 6, "int"),
}


def _hour_of(index):
    return index.hour


def indicators(df, sobretiro_min, cierre_min, tenencia):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(window=20, min_periods=20).mean()

    close_lag3 = close.shift(3)
    overshoot = close - close_lag3
    overshoot_atr = overshoot / atr20

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    hour = pd.Series(_hour_of(df.index), index=df.index)
    is_decision_bar = (hour == 8)

    out = pd.DataFrame(
        {
            "atr20": atr20,
            "close_lag3": close_lag3,
            "overshoot_atr": overshoot_atr,
            "close_pos": close_pos,
            "is_decision_bar": is_decision_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, sobretiro_min, cierre_min, tenencia):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, sobretiro_min, cierre_min, tenencia)
    overshoot_atr = ind["overshoot_atr"]
    close_pos = ind["close_pos"]
    is_decision_bar = ind["is_decision_bar"]

    hour = pd.Series(_hour_of(df.index), index=df.index)
    is_liquidation_bar = (hour == 0)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    low_vals = low.values
    overshoot_vals = overshoot_atr.values
    close_pos_vals = close_pos.values
    decision_vals = is_decision_bar.values
    liq_vals = is_liquidation_bar.values

    in_position = False
    bars_in_pos = 0
    entry_low = np.nan
    block_start_close = np.nan

    for i in range(n):
        if not in_position:
            if (
                decision_vals[i]
                and not math.isnan(overshoot_vals[i])
                and not math.isnan(close_pos_vals[i])
                and overshoot_vals[i] <= -sobretiro_min
                and close_pos_vals[i] >= cierre_min
            ):
                # Entrada al cierre de esta barra.
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
                entry_low = low_vals[i]
                # close_lag3 de esta barra = close[i-3], nivel de partida del bloque.
                if i >= 3:
                    block_start_close = close_vals[i - 3]
                else:
                    block_start_close = np.nan
        else:
            bars_in_pos += 1
            do_exit = False

            # Salida (b): stop estructural bajo el suelo de la barra de entrada.
            if close_vals[i] < entry_low:
                do_exit = True
            # Salida (a): recuperacion del nivel de partida del bloque.
            elif not math.isnan(block_start_close) and close_vals[i] > block_start_close:
                do_exit = True
            # Salida por tenencia maxima.
            elif bars_in_pos >= tenencia:
                do_exit = True

            if do_exit:
                if liq_vals[i]:
                    # No se liquida en barra de 00:00; se difiere a la siguiente (02:00).
                    pass
                else:
                    exits.iloc[i] = True
                    in_position = False
                    bars_in_pos = 0
                    entry_low = np.nan
                    block_start_close = np.nan
            elif liq_vals[i]:
                # Marcada para forzar cierre en cuanto se habilite salida real,
                # pero si no se cumplio condicion de salida, se mantiene posicion.
                pass

    return entries, exits