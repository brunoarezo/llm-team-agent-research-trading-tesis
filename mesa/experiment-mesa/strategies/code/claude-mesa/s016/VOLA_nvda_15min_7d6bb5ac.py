import numpy as np
import pandas as pd

PARAM_SPACE = {
    "kmax": (1.2, 3.0, "float"),
    "qclose": (0.15, 0.55, "float"),
    "hold": (6, 24, "int"),
}


def indicators(df, kmax, qclose, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)

    # True range (causal: usa solo el close de la barra ANTERIOR)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    # ATR de 48 barras ANTERIORES, sin incluir la barra en curso.
    # rolling(48).mean() en la barra i resume [i-47, i]; shift(1) la vuelve
    # [i-48, i-1], es decir las 48 barras previas a i.
    atr = tr.rolling(window=48, min_periods=48).mean().shift(1)

    rng = high - low
    pos = pd.Series(
        np.where(rng.to_numpy() > 0, (close - low) / rng, np.nan),
        index=df.index,
    )

    idx = df.index
    day = pd.Series(idx.date, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr": atr,
            "pos": pos,
            "day_code": day.astype("category").cat.codes.astype(np.int64),
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, kmax, qclose, hold):
    ind = indicators(df, kmax, qclose, hold)

    n = len(df)
    tr = ind["tr"].to_numpy()
    atr = ind["atr"].to_numpy()
    pos = ind["pos"].to_numpy()
    day = ind["day_code"].to_numpy()
    hour = ind["hour"].to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    i = 0

    while i < n:
        if not in_position:
            valid = (not np.isnan(atr[i])) and atr[i] > 0 and (not np.isnan(pos[i]))
            triggered = valid and (tr[i] >= kmax * atr[i]) and (pos[i] <= qclose)

            if triggered:
                j = i + 1
                # la entrada debe caer en la MISMA jornada de broker que la
                # barra de senal b, y nunca en la barra de las 00:00.
                if j < n and day[j] == day[i] and hour[j] != 0:
                    entries[j] = True
                    in_position = True
                    entry_idx = j
                    i = j
                    continue
                # b era la ultima barra del dia (o la entrada cae a
                # medianoche): la senal se descarta, no se desplaza.
            i += 1
        else:
            # ultima barra de la jornada de la barra de entrada
            k = entry_idx
            while k + 1 < n and day[k + 1] == day[entry_idx]:
                k += 1
            last_day_idx = k

            target_idx = entry_idx + hold
            exit_idx = min(target_idx, last_day_idx)
            if exit_idx < entry_idx:
                exit_idx = entry_idx

            # no se opera la barra de las 00:00 ni de salida
            if hour[exit_idx] == 0 and exit_idx > entry_idx:
                exit_idx -= 1

            exits[exit_idx] = True
            in_position = False
            i = exit_idx + 1

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s