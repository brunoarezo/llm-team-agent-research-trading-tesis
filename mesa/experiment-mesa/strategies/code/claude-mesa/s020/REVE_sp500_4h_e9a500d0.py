import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_pct": (0.10, 1.50, "float"),
    "hold_bars": (2, 24, "int"),
    "recover_frac": (0.30, 2.50, "float"),
}


def indicators(df, drop_pct, hold_bars, recover_frac):
    close = df["close"]
    open_ = df["open"]

    broker_hour = pd.Series(df.index.hour, index=df.index)

    # Retorno acumulado de las dos ultimas barras cerradas (incluida la actual)
    ret2 = close / close.shift(2) - 1.0

    # Barra actual y barra previa cerradas por debajo de su apertura
    bar_down = (close < open_).astype(int)
    prev_bar_down = bar_down.shift(1)

    # Filtro de regimen: SMA de 200 barras escrita como CONSTANTE
    sma200 = close.rolling(window=200, min_periods=200).mean()

    # Objetivo de recuperacion relativo al propio drop_pct (solo informativo,
    # el precio de entrada real se fija en generate_signals de forma secuencial)
    recover_target_mult = 1.0 + recover_frac * drop_pct / 100.0

    out = pd.DataFrame(
        {
            "broker_hour": broker_hour,
            "ret2": ret2,
            "bar_down": bar_down,
            "prev_bar_down": prev_bar_down,
            "sma200": sma200,
            "recover_target_mult": pd.Series(recover_target_mult, index=df.index),
            "hold_bars_param": pd.Series(float(hold_bars), index=df.index),
        },
        index=df.index,
    )
    return out


def generate_signals(df, drop_pct, hold_bars, recover_frac):
    close = df["close"]
    open_ = df["open"]

    broker_hour = df.index.hour
    ret2 = close / close.shift(2) - 1.0
    bar_down = close < open_
    prev_bar_down = bar_down.shift(1)
    sma200 = close.rolling(window=200, min_periods=200).mean()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    ret2_vals = ret2.to_numpy()
    bar_down_vals = bar_down.to_numpy()
    prev_bar_down_vals = prev_bar_down.to_numpy()
    close_vals = close.to_numpy()
    sma200_vals = sma200.to_numpy()
    hour_vals = broker_hour

    position_open = False
    entry_price = None
    bars_since_entry = 0

    drop_thr = -drop_pct / 100.0

    for i in range(n):
        hour_i = hour_vals[i]

        if position_open:
            bars_since_entry += 1
            if hour_i != 0:
                target_price = entry_price * (1.0 + recover_frac * drop_pct / 100.0)
                cond_a = close_vals[i] >= target_price
                cond_b = bars_since_entry >= hold_bars
                if cond_a or cond_b:
                    exits.iloc[i] = True
                    position_open = False
                    entry_price = None
                    bars_since_entry = 0
        else:
            if hour_i == 12:
                r2 = ret2_vals[i]
                sma_v = sma200_vals[i]
                bd = bar_down_vals[i]
                pbd = prev_bar_down_vals[i]
                if (
                    not np.isnan(r2)
                    and not np.isnan(sma_v)
                    and bool(bd)
                    and bool(pbd)
                    and r2 <= drop_thr
                    and close_vals[i] > sma_v
                ):
                    entries.iloc[i] = True
                    position_open = True
                    entry_price = close_vals[i]
                    bars_since_entry = 0

    return entries, exits