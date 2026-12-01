import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (8, 50, "int"),
    "dmin": (0.05, 1.2, "float"),
    "inval": (0.5, 3.0, "float"),
    "rr": (0.5, 4.0, "float"),
}


def indicators(df, n_vol, dmin, inval, rr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    # ATR(20) clasico (ventana fija, constante de diseno, no es un parametro libre)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(20).mean()

    # Hora del broker de cada barra
    hour = pd.Series(df.index.hour, index=df.index)

    # Record de volumen CONTRA LA MISMA FRANJA HORARIA: maximo de las n_vol
    # observaciones anteriores de la misma hora (sin la barra actual, sin
    # mirar hacia adelante). groupby conserva el orden temporal dentro de
    # cada franja, por lo que shift(1)+rolling solo usa historia pasada.
    vol_max_same_hour = volume.groupby(hour).transform(
        lambda s: s.shift(1).rolling(n_vol).max()
    )
    is_record = volume > vol_max_same_hour

    # Barra vendedora con cuerpo minimo relativo a ATR(20)
    bearish_size = open_ - close
    is_bearish = (close < open_) & (bearish_size >= dmin * atr20)

    out = pd.DataFrame(
        {
            "atr20": atr20,
            "hour": hour,
            "volume": volume,
            "vol_max_same_hour": vol_max_same_hour,
            "is_record": is_record.astype(float),
            "bearish_size": bearish_size,
            "is_bearish": is_bearish.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_vol, dmin, inval, rr):
    ind = indicators(df, n_vol, dmin, inval, rr)
    is_record = ind["is_record"].astype(bool)
    is_bearish = ind["is_bearish"].astype(bool)
    atr20 = ind["atr20"]
    hour = ind["hour"]
    close = df["close"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    pending_exit = False  # salida decidida en una barra de 00:00, ejecuta en la de 04:00
    E = None
    A = None
    bars_held = 0

    close_vals = close.to_numpy()
    hour_vals = hour.to_numpy()
    atr_vals = atr20.to_numpy()
    rec_vals = is_record.to_numpy()
    bear_vals = is_bearish.to_numpy()

    for i in range(n):
        if pending_exit:
            exits.iloc[i] = True
            in_position = False
            pending_exit = False
            E = None
            A = None
            bars_held = 0
            continue

        if in_position:
            bars_held += 1
            c = close_vals[i]
            invalidation = c <= (E - inval * A)
            objetivo = c >= (E + rr * A)
            time_exit = bars_held >= 10
            triggered = invalidation or objetivo or time_exit
            if triggered:
                if hour_vals[i] == 0:
                    # la decision nace en la barra de medianoche pero se
                    # ejecuta al cierre de la siguiente (04:00)
                    pending_exit = True
                else:
                    exits.iloc[i] = True
                    in_position = False
                    E = None
                    A = None
                    bars_held = 0
        else:
            a = atr_vals[i]
            if (
                hour_vals[i] != 0
                and rec_vals[i]
                and bear_vals[i]
                and not np.isnan(a)
            ):
                entries.iloc[i] = True
                in_position = True
                E = close_vals[i]
                A = a
                bars_held = 0

    return entries, exits