import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_act": (10, 60, "int"),
    "act_umbral": (1.3, 3.0, "float"),
    "rng_pct": (0.60, 0.95, "float"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, n_act, act_umbral, rng_pct, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    vol_media = volume.rolling(n_act, min_periods=n_act).mean()
    act = volume / vol_media

    rng = (high - low) / close

    rng_rank = rng.rolling(n_act, min_periods=n_act).apply(
        lambda x: (x < x[-1]).sum() / len(x), raw=True
    )

    pico_actividad = (act >= act_umbral) & (rng_rank >= rng_pct)

    out = pd.DataFrame(index=df.index)
    out["act"] = act
    out["rng"] = rng
    out["rng_rank"] = rng_rank
    out["pico_actividad"] = pico_actividad.astype(float)

    return out


def generate_signals(df, n_act, act_umbral, rng_pct, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ind = indicators(df, n_act, act_umbral, rng_pct, hold_bars)
    act = ind["act"]
    rng = ind["rng"]
    pico_actividad = ind["pico_actividad"] > 0.5

    pico_prev = pico_actividad.shift(1).fillna(False)
    rng_prev = rng.shift(1)
    low_prev = low.shift(1)

    condicion_a = pico_prev
    condicion_b = rng < rng_prev
    condicion_c = close > low_prev

    entries = (condicion_a & condicion_b & condicion_c).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    act_np = act.to_numpy()
    close_np = close.to_numpy()
    low_np = low.to_numpy()
    act_umbral_val = act_umbral

    for i in entry_idx:
        entry_low = low_np[i]
        salida_tiempo = i + hold_bars
        salida_idx = None

        limite = min(salida_tiempo, n - 1)
        for j in range(i + 1, limite + 1):
            reversion_fallida = (act_np[j] >= act_umbral_val) and (close_np[j] < entry_low)
            if reversion_fallida:
                salida_idx = j
                break
            if j == salida_tiempo:
                salida_idx = j
                break

        if salida_idx is None:
            salida_idx = limite

        exits.iloc[salida_idx] = True

    return entries, exits