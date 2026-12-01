import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_regimen": (20, 300, "int"),
    "hold_bars": (1, 5, "int"),
}


def indicators(df, ma_regimen, hold_bars):
    sma = df["close"].rolling(window=ma_regimen, min_periods=ma_regimen).mean()
    close_minus_sma = df["close"] - sma
    out = pd.DataFrame(
        {
            "sma": sma,
            "close_minus_sma": close_minus_sma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_regimen, hold_bars):
    n = len(df)

    sma = df["close"].rolling(window=ma_regimen, min_periods=ma_regimen).mean()
    sma_vals = sma.to_numpy()
    close_vals = df["close"].to_numpy()

    # Agrupamos posiciones de barra por dia calendario (solo usa timestamps,
    # no precios futuros) para localizar la ultima barra de cada dia y la
    # primera barra del dia siguiente.
    days = pd.Series(df.index.date, index=df.index)
    pos = np.arange(n)
    day_df = pd.DataFrame({"day": days.to_numpy(), "pos": pos})
    grouped = day_df.groupby("day")["pos"].agg(["min", "max"]).sort_index()

    day_mins = grouped["min"].to_numpy()
    day_maxs = grouped["max"].to_numpy()
    n_days = len(grouped)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for j in range(n_days - 1):
        last_pos = int(day_maxs[j])
        next_first = int(day_mins[j + 1])
        next_last = int(day_maxs[j + 1])

        sma_at_last = sma_vals[last_pos]
        if np.isnan(sma_at_last):
            continue

        if close_vals[last_pos] > sma_at_last:
            entries_arr[last_pos] = True

            exit_pos = next_first + (hold_bars - 1)
            if exit_pos > next_last:
                exit_pos = next_last
            exits_arr[exit_pos] = True

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits