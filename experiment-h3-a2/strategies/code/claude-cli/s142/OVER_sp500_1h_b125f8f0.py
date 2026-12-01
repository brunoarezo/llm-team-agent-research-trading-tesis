import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_trend": (10, 100, "int"),
    "ret_min": (0.005, 0.05, "float"),
    "hold_bars": (1, 15, "int"),
    "stop_pct": (0.01, 0.06, "float"),
}

# Hora fija (NO optimizada) de la última barra horaria completa de la sesión
# de contado. Es un dato de calendario de mercado (constante conocida de
# antemano), no un estadístico calculado sobre precios futuros.
_CLOSING_HOUR = 15


def indicators(df, n_trend, ret_min, hold_bars, stop_pct):
    day = df.index.normalize()

    # --- Cierre diario reconstruido a partir de las barras horarias ---
    # 'last' agrega, para cada día, todas sus barras (incluidas las de ese
    # mismo día); por eso este valor NUNCA se usa directamente sobre las
    # barras intradía de ese mismo día: primero se calcula la SMA sobre la
    # serie diaria y luego se desplaza un día hacia ATRÁS en el tiempo
    # (shift(1), no shift(-1)) antes de reindexar a la escala horaria.
    daily_close = df.groupby(day)["close"].last()
    daily_sma = daily_close.rolling(n_trend, min_periods=n_trend).mean()

    # daily_sma_causal en la fecha D contiene la SMA calculada con cierres
    # diarios HASTA D-1 inclusive: ninguna barra horaria del día D puede ver
    # el cierre (todavía no ocurrido en su totalidad) de su propio día D.
    daily_sma_causal = daily_sma.shift(1)

    # Reindexado exacto por calendario (día a día), sin ffill/bfill: cada
    # barra horaria del día D recibe el valor calculado únicamente con
    # información hasta D-1.
    sma_trend = pd.Series(
        day.map(daily_sma_causal), index=df.index, name="sma_trend"
    )

    # --- Retorno de la sesión en curso (desde la apertura del propio día) ---
    # transform("first") toma solo la primera barra del día, que en el
    # tiempo siempre ocurre antes (o coincide con) la barra actual: no hay
    # información futura involucrada.
    day_open = df.groupby(day)["open"].transform("first")
    session_ret = (df["close"] / day_open - 1.0).rename("session_ret")

    is_close_bar = pd.Series(
        (df.index.hour == _CLOSING_HOUR).astype(int),
        index=df.index,
        name="is_close_bar",
    )

    trend_ok = (df["close"] > sma_trend).astype(int).rename("trend_ok")
    ret_ok = (session_ret >= -ret_min).astype(int).rename("ret_ok")

    out = pd.concat(
        [sma_trend, session_ret, is_close_bar, trend_ok, ret_ok], axis=1
    )
    return out


def generate_signals(df, n_trend, ret_min, hold_bars, stop_pct):
    ind = indicators(df, n_trend, ret_min, hold_bars, stop_pct)

    entries = (
        (ind["is_close_bar"] == 1)
        & (ind["trend_ok"] == 1)
        & (ind["ret_ok"] == 1)
        & ind["sma_trend"].notna()
    )
    entries = entries.rename("entries")

    n = len(df)
    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    entries_arr = entries.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    entry_positions = np.flatnonzero(entries_arr)
    for i in entry_positions:
        if i >= n - 1:
            # No quedan barras futuras dentro del DataFrame para cerrar
            # la posición; se deja fuera (no se puede evaluar salida).
            continue

        entry_price = close[i]
        stop_price = entry_price * (1.0 - stop_pct)
        last_possible = min(i + hold_bars, n - 1)

        exit_i = last_possible
        for j in range(i + 1, last_possible + 1):
            # Cada iteración solo usa el precio de la propia barra j (ya
            # cerrada en el momento en que se evalúa esa barra), nunca
            # datos posteriores a j.
            if low[j] <= stop_price:
                exit_i = j
                break
        exits_arr[exit_i] = True

    exits = pd.Series(exits_arr, index=df.index, name="exits")
    return entries, exits