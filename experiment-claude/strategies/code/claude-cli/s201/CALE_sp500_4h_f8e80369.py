import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_thr": (0.005, 0.04, "float"),
    "hold_bars": (5, 40, "int"),
    "bars_per_week": (25, 35, "int"),
}


def _week_id(df, bars_per_week):
    # Índice de semana de negociación aproximado por conteo de barras.
    n = len(df)
    return pd.Series(np.arange(n) // bars_per_week, index=df.index)


def indicators(df, ret_thr, hold_bars, bars_per_week):
    close = df["close"]
    week_id = _week_id(df, bars_per_week)

    # Cierre de la última barra de cada semana (conocido solo al cerrar esa barra).
    last_close_of_week = close.groupby(week_id).transform("last")

    # Marca de la primera barra de cada semana.
    is_first_bar_of_week = week_id.ne(week_id.shift(1)).fillna(True)

    # Mapeamos, para cada semana, el cierre final de la semana anterior y de dos semanas atrás.
    # Construimos una tabla semana -> cierre_final, usando solo semanas completas (shift(1) evita
    # usar el cierre final de la semana en curso, que no está cerrado aún).
    week_last_close = last_close_of_week.groupby(week_id).last()
    prev_week_close = week_last_close.shift(1)   # cierre final semana previa
    prev2_week_close = week_last_close.shift(2)   # cierre final dos semanas atrás

    ret_prev_week = (prev_week_close - prev2_week_close) / prev2_week_close

    # Llevamos estos valores por semana a nivel de barra.
    ret_prev_week_bar = week_id.map(ret_prev_week)
    prev_week_close_bar = week_id.map(prev_week_close)

    out = pd.DataFrame(index=df.index)
    out["week_id"] = week_id
    out["is_first_bar_of_week"] = is_first_bar_of_week
    out["ret_prev_week"] = ret_prev_week_bar
    out["prev_week_close"] = prev_week_close_bar
    out["close"] = close
    return out


def generate_signals(df, ret_thr, hold_bars, bars_per_week):
    ind = indicators(df, ret_thr, hold_bars, bars_per_week)
    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    cond_entry = (
        ind["is_first_bar_of_week"]
        & (ind["ret_prev_week"] < -ret_thr)
        & ind["ret_prev_week"].notna()
    )

    entry_positions = np.where(cond_entry.values)[0]

    close_vals = close.values
    prev_week_close_vals = ind["prev_week_close"].values

    for pos in entry_positions:
        entries.iloc[pos] = True

        recovery_level = prev_week_close_vals[pos]
        exit_pos = min(pos + hold_bars, n - 1)

        if not np.isnan(recovery_level):
            search_end = min(pos + hold_bars, n - 1)
            found = False
            for j in range(pos + 1, search_end + 1):
                if close_vals[j] > recovery_level:
                    exit_pos = j
                    found = True
                    break
            if not found:
                exit_pos = search_end
        exits.iloc[exit_pos] = True

    return entries, exits