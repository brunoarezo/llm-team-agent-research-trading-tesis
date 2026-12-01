import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_level": (3, 15, "int"),
    "depth_r": (0.05, 0.4, "float"),
    "target_r": (0.3, 1.8, "float"),
    "hold_max": (3, 16, "int"),
}


def indicators(df, w_level, depth_r, target_r, hold_max):
    low = df["low"]
    high = df["high"]

    # floor y u se calculan sobre las w_level barras ANTERIORES a la actual
    # (shift(1) excluye la barra presente de la ventana).
    floor_level = low.rolling(window=w_level, min_periods=w_level).min().shift(1)
    u = (high - low).rolling(window=w_level, min_periods=w_level).mean().shift(1)
    threshold = floor_level - depth_r * u

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "floor_level": floor_level,
            "u": u,
            "threshold": threshold,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, w_level, depth_r, target_r, hold_max):
    ind = indicators(df, w_level, depth_r, target_r, hold_max)

    close = df["close"].to_numpy()
    threshold = ind["threshold"].to_numpy()
    u_arr = ind["u"].to_numpy()
    hour = ind["hour"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_hours = (12, 16, 20)

    in_position = False
    entry_price = 0.0
    entry_u = 0.0
    bars_held = 0

    for i in range(n):
        h = hour[i]
        c = close[i]
        acted_exit = False

        # Las salidas solo se evalúan en barras "operables" (hora != 00:00).
        # Si la condición cayera justo en la barra de 00:00, simplemente no
        # se evalúa ese bar y queda pendiente para la siguiente barra
        # operable (04:00), que es exactamente lo pedido.
        if in_position and h != 0:
            bars_held += 1
            target_hit = c >= entry_price + target_r * entry_u
            stop_hit = c <= entry_price - 1.0 * entry_u
            time_hit = bars_held >= hold_max

            if target_hit or stop_hit or time_hit:
                exits[i] = True
                in_position = False
                acted_exit = True

        # La barra de 00:00 nunca se opera en entrada; sus datos solo
        # alimentan floor/u a través del rolling ya calculado.
        if (not in_position) and (not acted_exit) and (h in entry_hours):
            u_val = u_arr[i]
            th = threshold[i]
            if not np.isnan(u_val) and u_val > 0.0 and not np.isnan(th):
                if c <= th:
                    entries[i] = True
                    in_position = True
                    entry_price = c
                    entry_u = u_val
                    bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s