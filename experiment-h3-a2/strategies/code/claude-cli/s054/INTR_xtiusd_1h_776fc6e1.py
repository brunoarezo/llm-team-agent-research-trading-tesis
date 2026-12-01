import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (8, 40, "int"),
    "k": (0.2, 2.0, "float"),
    "hold_bars": (2, 12, "int"),
    "ny_close_hour": (17, 22, "int"),
    "eu_open_hour": (2, 8, "int"),
}


def _session_returns(df, ny_close_hour, eu_open_hour):
    """Retorno acumulado del bloque asiático: desde el close de la barra de
    cierre de Nueva York (hora ny_close_hour) hasta el close de la barra
    anterior a la apertura europea (hora eu_open_hour), usando solo barras
    ya cerradas. Se asigna el valor a la barra de apertura europea."""
    hours = df.index.hour
    close = df["close"]

    ny_close_price = pd.Series(np.where(hours == ny_close_hour, close.values, np.nan), index=df.index)
    ny_close_price = ny_close_price.ffill()
    # valor de referencia disponible SOLO tras cerrar esa barra: se desplaza
    # una posición para que en la propia barra de cierre NY aún no se use
    ny_close_price_ready = ny_close_price.shift(1)
    ny_close_price_ready = pd.Series(
        np.where(hours == ny_close_hour, close.shift(1).values, ny_close_price_ready.values),
        index=df.index,
    )
    ny_close_price_ready = ny_close_price_ready.ffill()

    asian_ret = close.shift(1) / ny_close_price_ready - 1.0

    is_eu_open = pd.Series(hours == eu_open_hour, index=df.index)

    return asian_ret, ny_close_price_ready, is_eu_open


def indicators(df, atr_n, k, hold_bars, ny_close_hour, eu_open_hour):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_ready = atr.shift(1)

    asian_ret, ny_close_price_ready, is_eu_open = _session_returns(
        df, ny_close_hour, eu_open_hour
    )

    threshold = k * atr_ready
    asian_move_abs = (asian_ret.abs() * close.shift(1))

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_ready"] = atr_ready
    out["ny_close_price_ready"] = ny_close_price_ready
    out["asian_ret"] = asian_ret
    out["asian_move_abs"] = asian_move_abs
    out["threshold"] = threshold
    out["is_eu_open"] = is_eu_open.astype(float)
    return out


def generate_signals(df, atr_n, k, hold_bars, ny_close_hour, eu_open_hour):
    ind = indicators(df, atr_n, k, hold_bars, ny_close_hour, eu_open_hour)
    close = df["close"]

    valid = ind["atr_ready"].notna() & ind["ny_close_price_ready"].notna()

    entry_condition = (
        (ind["is_eu_open"] > 0.5)
        & (ind["asian_ret"] < 0)
        & (ind["asian_move_abs"] > ind["threshold"])
        & valid
    )

    entries = entry_condition.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    ny_close_ref = ind["ny_close_price_ready"]

    entry_idx = np.flatnonzero(entries.values)
    for i in entry_idx:
        ref_price = ny_close_ref.iloc[i]
        limit = min(i + hold_bars, n - 1)
        exit_pos = limit
        for j in range(i + 1, limit + 1):
            if pd.notna(ref_price) and close.iloc[j] >= ref_price:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits