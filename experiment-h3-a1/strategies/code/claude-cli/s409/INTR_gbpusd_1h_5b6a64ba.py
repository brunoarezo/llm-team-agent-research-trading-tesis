import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_solape": (11, 17, "int"),
    "franja_n": (2, 8, "int"),
    "umbral_debilidad": (0.1, 1.5, "float"),
    "expansion_max": (1.0, 4.0, "float"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, hora_solape, franja_n, umbral_debilidad, expansion_max, hold_bars):
    hora_solape = int(round(hora_solape))
    franja_n = int(round(franja_n))
    hold_bars = int(round(hold_bars))

    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Retorno intrabarra de cada barra (close vs open de esa misma barra, ya cerrada).
    bar_ret = (close - open_) / open_

    # Suma de los retornos de las ultimas `franja_n` barras, todas cerradas antes
    # de la barra actual (shift(1) asegura que la barra actual queda excluida).
    sum_ret = bar_ret.rolling(franja_n).sum().shift(1)

    high_roll = high.rolling(franja_n).max().shift(1)
    low_roll = low.rolling(franja_n).min().shift(1)
    range_franja = high_roll - low_roll

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(20).mean().shift(1)

    hour = pd.Series(df.index.hour, index=df.index)
    mask_hour = hour == hora_solape

    # Desviacion tipica de `sum_ret` calculada solo sobre observaciones pasadas
    # en la misma franja horaria (una por dia), excluyendo siempre la actual.
    sum_ret_hour = sum_ret.where(mask_hour).dropna()
    std_hour = sum_ret_hour.shift(1).rolling(60, min_periods=20).std()
    std_sum_ret = std_hour.reindex(df.index).ffill()

    # Maximo de la franja de Londres medida, propagado hacia adelante hasta la
    # siguiente observacion de la franja de solape (valor ya conocido, sin fuga).
    franja_high = high_roll.where(mask_hour).reindex(df.index).ffill()

    out = pd.DataFrame(
        {
            "sum_ret": sum_ret,
            "std_sum_ret": std_sum_ret,
            "range_franja": range_franja,
            "atr20": atr20,
            "franja_high": franja_high,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_solape, franja_n, umbral_debilidad, expansion_max, hold_bars):
    hora_solape = int(round(hora_solape))
    franja_n = int(round(franja_n))
    hold_bars = int(round(hold_bars))

    ind = indicators(df, hora_solape, franja_n, umbral_debilidad, expansion_max, hold_bars)

    hour = pd.Series(df.index.hour, index=df.index)
    mask_hour = hour == hora_solape

    valid = (
        ind["std_sum_ret"].notna()
        & ind["atr20"].notna()
        & ind["range_franja"].notna()
        & ind["sum_ret"].notna()
        & (ind["std_sum_ret"] > 0)
    )

    cond_weak = ind["sum_ret"] < 0
    cond_threshold = ind["sum_ret"] < (-umbral_debilidad * ind["std_sum_ret"])
    cond_no_panico = ind["range_franja"] <= (expansion_max * ind["atr20"])

    entry_signal = mask_hour & valid & cond_weak & cond_threshold & cond_no_panico

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    high_vals = df["high"].values
    franja_high_vals = ind["franja_high"].values
    entry_idx_list = np.where(entry_signal.values)[0]

    in_position_until = -1
    for idx in entry_idx_list:
        if idx <= in_position_until:
            continue  # no se pira sobre una posicion ya abierta

        entries.iloc[idx] = True

        target = franja_high_vals[idx]
        last_possible = min(idx + hold_bars, n - 1)
        exit_idx = last_possible

        for j in range(idx + 1, last_possible + 1):
            if not np.isnan(target) and high_vals[j] >= target:
                exit_idx = j
                break

        exits.iloc[exit_idx] = True
        in_position_until = exit_idx

    return entries, exits