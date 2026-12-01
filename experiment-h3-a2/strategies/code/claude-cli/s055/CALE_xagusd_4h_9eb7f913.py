import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pct_rango_bajo": (0.05, 0.55, "float"),
    "ret_umbral": (0.0, 0.04, "float"),
    "hold_bars": (4, 24, "int"),
}


def _prev_week_stats(df):
    """
    Calcula, para cada barra, los estadisticos de la semana de trading
    ANTERIOR ya cerrada (open/high/low/close/retorno/posicion del cierre
    en el rango). Nunca usa datos de la semana en curso.

    Semana de trading = periodo 'W-FRI' (sabado a viernes), de forma que
    la barra de reapertura del domingo por la noche cae dentro de la
    semana que termina el viernes siguiente (la semana "en curso").
    """
    idx = df.index
    week_id = idx.to_period("W-FRI")

    tmp = pd.DataFrame(
        {
            "week_id": week_id,
            "open": df["open"].to_numpy(),
            "high": df["high"].to_numpy(),
            "low": df["low"].to_numpy(),
            "close": df["close"].to_numpy(),
        },
        index=idx,
    )

    grouped = tmp.groupby("week_id", sort=True)
    week_stats = pd.DataFrame(
        {
            "open": grouped["open"].first(),
            "high": grouped["high"].max(),
            "low": grouped["low"].min(),
            "close": grouped["close"].last(),
        }
    )

    rng = (week_stats["high"] - week_stats["low"]).replace(0.0, np.nan)
    week_stats["ret"] = week_stats["close"] / week_stats["open"] - 1.0
    week_stats["close_pos"] = (week_stats["close"] - week_stats["low"]) / rng

    # Desplaza una semana completa: cada week_id queda mapeado a los
    # estadisticos de la semana INMEDIATAMENTE ANTERIOR, ya cerrada.
    prev_stats = week_stats.shift(1)

    mapped = prev_stats.reindex(tmp["week_id"].to_numpy())
    mapped.index = idx

    out = pd.DataFrame(index=idx)
    out["prev_week_open"] = mapped["open"]
    out["prev_week_high"] = mapped["high"]
    out["prev_week_low"] = mapped["low"]
    out["prev_week_close"] = mapped["close"]
    out["prev_week_ret"] = mapped["ret"]
    out["prev_week_close_pos"] = mapped["close_pos"]

    # Primera barra de cada semana de trading (candidata a entrada).
    out["is_week_start"] = tmp["week_id"].ne(tmp["week_id"].shift(1)).astype(int)

    return out


def indicators(df, pct_rango_bajo, ret_umbral, hold_bars):
    ind = _prev_week_stats(df)
    # pct_rango_bajo y ret_umbral no cambian los indicadores continuos en si
    # (son umbrales aplicados despues), pero se mantienen como argumentos
    # explicitos del contrato. hold_bars tampoco altera estos indicadores
    # continuos: solo afecta la logica temporal de salida en generate_signals.
    return ind


def generate_signals(df, pct_rango_bajo, ret_umbral, hold_bars):
    ind = indicators(df, pct_rango_bajo, ret_umbral, hold_bars)

    is_week_start = ind["is_week_start"] == 1
    close_pos = ind["prev_week_close_pos"]
    prev_ret = ind["prev_week_ret"]
    prev_low = ind["prev_week_low"]

    valid = close_pos.notna() & prev_ret.notna() & prev_low.notna()

    long_condition = (
        is_week_start
        & valid
        & (close_pos <= pct_rango_bajo)
        & (prev_ret <= -ret_umbral)
    )

    entries = long_condition.fillna(False)

    n = len(df)
    close = df["close"].to_numpy()
    prev_low_arr = prev_low.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    entry_positions = np.flatnonzero(entries.to_numpy())

    for pos in entry_positions:
        stop_level = prev_low_arr[pos]
        target = pos + int(hold_bars)
        end = min(target, n - 1)

        exit_pos = end  # salida por tiempo si no se invalida antes
        # busca invalidacion (cierre por debajo del minimo de la semana
        # anterior) en las barras posteriores a la entrada, sin mirar
        # mas alla del horizonte de salida por tiempo
        for j in range(pos + 1, end + 1):
            if not np.isnan(stop_level) and close[j] < stop_level:
                exit_pos = j
                break

        exits_arr[exit_pos] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits