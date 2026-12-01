import numpy as np
import pandas as pd

PARAM_SPACE = {
    "q": (2, 10, "int"),
    "m": (0.5, 4.0, "float"),
    "v_lo": (0.5, 3.5, "float"),
}


def indicators(df, q, m, v_lo):
    close = df["close"]
    volume = df["volume"]
    hour = df.index.hour

    # Retorno log de una barra: |log(close[t]/close[t-1])|
    log_ret1_abs = np.log(close / close.shift(1)).abs()
    # A[t]: media de los 60 retornos absolutos ANTERIORES a t (bars t-60..t-1)
    A = log_ret1_abs.shift(1).rolling(60, min_periods=60).mean()

    # Caida de q barras medida en la barra t (usa el cierre actual, decision al cierre de t)
    ret_q = np.log(close / close.shift(q))

    # Mediana de volumen de las 30 barras previas que comparten el mismo bloque horario que t
    vol_med = volume.groupby(hour).transform(
        lambda s: s.shift(1).rolling(30, min_periods=30).median()
    )
    vol_ratio = volume / vol_med

    # Techo: maximo de los cierres de las q barras inmediatamente anteriores a t
    ceiling = close.shift(1).rolling(q, min_periods=q).max()

    out = pd.DataFrame(
        {
            "ret_q": ret_q,
            "A": A,
            "vol_ratio": vol_ratio,
            "vol_med": vol_med,
            "ceiling": ceiling,
        },
        index=df.index,
    )
    return out


def generate_signals(df, q, m, v_lo):
    ind = indicators(df, q, m, v_lo)
    hour = df.index.hour.to_numpy()
    close = df["close"].to_numpy()

    ret_q = ind["ret_q"].to_numpy()
    A = ind["A"].to_numpy()
    vol_ratio = ind["vol_ratio"].to_numpy()
    ceiling = ind["ceiling"].to_numpy()

    n = len(df)

    raw_entry = (
        (hour != 0)
        & (~np.isnan(ret_q))
        & (~np.isnan(A))
        & (~np.isnan(vol_ratio))
        & (~np.isnan(ceiling))
        & (ret_q <= -m * A)
        & (vol_ratio >= v_lo)
    )

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    i = 0
    while i < n:
        if raw_entry[i]:
            entries[i] = True
            entry_ceiling = ceiling[i]
            deadline = min(i + 3 * q, n - 1)

            exit_i = None
            j = i + 1
            while j <= deadline:
                if close[j] > entry_ceiling:
                    exit_i = j
                    break
                j += 1

            if exit_i is None:
                exit_i = deadline

            # No salir en la barra de las 00:00: se difiere al cierre de la siguiente
            if hour[exit_i] == 0 and exit_i < n - 1:
                exit_i += 1

            exits[exit_i] = True
            i = exit_i + 1  # una sola posicion a la vez: no se evalua nueva entrada hasta cerrar
        else:
            i += 1

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s