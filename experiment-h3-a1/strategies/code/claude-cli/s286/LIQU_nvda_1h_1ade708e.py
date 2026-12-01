import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),          # dias para el ATR diario (sobre dias ya cerrados)
    "k_gap": (0.2, 2.0, "float"),     # multiplicador de ATR relativo para el umbral del hueco
    "hold_bars": (1, 6, "int"),       # barras horarias de permanencia maxima tras la entrada
    "absorcion_min": (0.3, 0.7, "float"),  # posicion minima del cierre dentro del rango de la 1a barra
}


def _daily_context(df):
    """Agrega barras horarias a nivel diario (open/high/low/close por dia)."""
    daily = df.resample("D").agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
    )
    daily = daily.dropna(subset=["open", "high", "low", "close"])
    return daily


def _daily_signals(df, n_atr):
    daily = _daily_context(df)
    prev_close = daily["close"].shift(1)  # cierre del dia habil previo, ya conocido

    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(n_atr, min_periods=n_atr).mean()
    # ATR calculado con dias hasta t-1 (excluye el rango del dia t, que aun no cerro)
    atr_lagged = atr.shift(1)

    gap = daily["open"] / prev_close - 1
    atr_relativo = atr_lagged / prev_close

    out = pd.DataFrame(
        {
            "gap": gap,
            "atr_relativo": atr_relativo,
            "prev_close": prev_close,
        },
        index=daily.index,
    )
    return out


def indicators(df, n_atr, k_gap, hold_bars, absorcion_min):
    day_key = pd.Series(df.index.normalize(), index=df.index)
    daily_sig = _daily_signals(df, n_atr)

    gap_mapped = day_key.map(daily_sig["gap"])
    atr_rel_mapped = day_key.map(daily_sig["atr_relativo"])
    prev_close_mapped = day_key.map(daily_sig["prev_close"])

    bar_num = df.groupby(day_key).cumcount()
    is_first_bar = bar_num == 0

    rng = df["high"] - df["low"]
    range_pos = (df["close"] - df["low"]) / rng.replace(0.0, np.nan)
    range_pos = range_pos.fillna(0.5)

    gap_threshold = -k_gap * atr_rel_mapped

    out = pd.DataFrame(
        {
            "gap": gap_mapped,
            "atr_relativo": atr_rel_mapped,
            "gap_threshold": gap_threshold,
            "range_pos": range_pos,
            "prev_close": prev_close_mapped,
            "bar_num": bar_num.astype(float),
            "is_first_bar": is_first_bar.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_atr, k_gap, hold_bars, absorcion_min):
    ind = indicators(df, n_atr, k_gap, hold_bars, absorcion_min)

    day_key = pd.Series(df.index.normalize(), index=df.index)
    day_key_arr = day_key.values

    entries = (
        (ind["bar_num"] == 0)
        & ind["gap"].notna()
        & ind["atr_relativo"].notna()
        & (ind["gap"] < ind["gap_threshold"])
        & (ind["range_pos"] > absorcion_min)
    )
    entries = entries.fillna(False)

    exits = pd.Series(False, index=df.index)
    close_vals = df["close"].to_numpy()
    prev_close_vals = ind["prev_close"].to_numpy()

    n = len(df)
    entry_positions = np.flatnonzero(entries.to_numpy())

    for i in entry_positions:
        d = day_key_arr[i]
        k = i + 1
        count = 0
        exit_j = None
        last_j_same_day = i
        # recorre las barras siguientes del mismo dia
        while k < n and day_key_arr[k] == d:
            last_j_same_day = k
            count += 1
            if close_vals[k] >= prev_close_vals[k]:
                exit_j = k
                break
            if count >= hold_bars:
                exit_j = k
                break
            k += 1

        if exit_j is None:
            # no se cumplio ninguna condicion antes: forzar salida en la ultima barra de la sesion
            exit_j = last_j_same_day if last_j_same_day > i else i

        exits.iat[exit_j] = True

    return entries, exits