import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_hi": (10, 90, "int"),
    "n_vol": (4, 40, "int"),
    "inval": (0.4, 3.0, "float"),
    "rr": (1.0, 5.0, "float"),
}

_ATR_PERIOD = 20   # constante de diseño
_MAX_HOLD = 18     # constante de diseño


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _same_hour_volume_record(volume, hour, n_vol):
    """Para cada barra, maximo del volumen de las n_vol barras anteriores
    que comparten la misma hora del broker. Estrictamente causal."""
    tmp = pd.DataFrame({"volume": volume, "hour": hour})
    result = pd.Series(np.nan, index=volume.index, dtype=float)
    for _, grp in tmp.groupby("hour"):
        shifted = grp["volume"].shift(1)
        roll_max = shifted.rolling(window=n_vol, min_periods=n_vol).max()
        result.loc[grp.index] = roll_max.values
    return result


def indicators(df, n_hi, n_vol, inval, rr):
    high = df["high"]
    close = df["close"]
    volume = df["volume"]
    hour = df.index.hour

    # Techo verdadero del canal: maximo de los n_hi highs ANTERIORES a t.
    level = high.shift(1).rolling(window=n_hi, min_periods=n_hi).max()

    # ATR(20) congelable, causal (usa close[t-1] y high/low[t]).
    tr = _true_range(df)
    atr20 = tr.rolling(window=_ATR_PERIOD, min_periods=_ATR_PERIOD).mean()

    # Record de actividad contra la misma franja horaria.
    vol_record_level = _same_hour_volume_record(volume, hour, n_vol)
    vol_ratio = volume / vol_record_level

    out = pd.DataFrame(
        {
            "level": level,
            "atr20": atr20,
            "vol_record_level": vol_record_level,
            "vol_ratio": vol_ratio,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_hi, n_vol, inval, rr):
    ind = indicators(df, n_hi, n_vol, inval, rr)
    close = df["close"].to_numpy()
    volume = df["volume"].to_numpy()
    level = ind["level"].to_numpy()
    atr20 = ind["atr20"].to_numpy()
    vol_record_level = ind["vol_record_level"].to_numpy()
    hour = ind["hour"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_prev = np.concatenate(([np.nan], close[:-1]))

    raw_signal = (
        (close > level)
        & (close_prev <= level)
        & (volume > vol_record_level)
        & ~np.isnan(level)
        & ~np.isnan(vol_record_level)
        & ~np.isnan(atr20)
    )

    position_open = False
    E = A = np.nan
    bars_held = 0
    pending_exit = False
    pending_entry = None  # dict con E_c, A_c

    for t in range(n):
        h = hour[t]

        # 1) ejecucion de salida diferida desde la barra de 00:00 anterior
        if pending_exit:
            exits[t] = True
            position_open = False
            pending_exit = False

        # 2) evaluacion normal de salida si hay posicion abierta
        elif position_open:
            bars_held += 1
            inval_hit = close[t] <= E - inval * A
            obj_hit = close[t] >= E + rr * A
            time_hit = bars_held >= _MAX_HOLD
            triggered = inval_hit or obj_hit or time_hit
            if triggered:
                if h == 0:
                    pending_exit = True
                else:
                    exits[t] = True
                    position_open = False

        # 3) resolucion de entrada diferida desde la barra de 00:00 anterior
        if (not position_open) and (pending_entry is not None):
            E_c = pending_entry["E"]
            A_c = pending_entry["A"]
            cancel = (close[t] >= E_c + rr * A_c) or (close[t] <= E_c - inval * A_c)
            pending_entry = None
            if not cancel:
                entries[t] = True
                position_open = True
                E = E_c
                A = A_c
                bars_held = 0

        # 4) entrada de primera vez en esta barra
        if (not position_open) and (pending_entry is None) and raw_signal[t]:
            if h == 0:
                pending_entry = {"E": close[t], "A": atr20[t]}
            else:
                entries[t] = True
                position_open = True
                E = close[t]
                A = atr20[t]
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits