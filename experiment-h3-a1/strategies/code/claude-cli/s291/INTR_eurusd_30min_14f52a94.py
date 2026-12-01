import pandas as pd
import numpy as np

PARAM_SPACE = {
    "corte_hora": (12, 20, "int"),
    "max_barras_salida": (2, 20, "int"),
    "min_retorno_neg": (0.0, 0.5, "float"),
    "dow_viernes": (3, 5, "int"),
    "lookback_ret": (2, 20, "int"),
}


def _prep(df, corte_hora, dow_viernes, lookback_ret):
    idx = df.index
    dow = idx.dayofweek  # lunes=0 ... domingo=6
    hour = idx.hour

    is_friday = pd.Series(dow == dow_viernes, index=idx)

    # marca de la barra de corte del viernes (última barra con hora <= corte_hora)
    is_cutoff_hour = pd.Series((hour == corte_hora) & (idx.minute == 0), index=idx)
    is_cutoff_bar = is_friday & is_cutoff_hour

    # retorno acumulado intradía del viernes hasta la barra actual (cerrada),
    # calculado solo con información pasada de la propia sesión del viernes
    day_key = idx.normalize()
    close = df["close"]
    day_open = close.groupby(day_key).transform("first")
    intraday_ret = (close / day_open) - 1.0

    # retorno reciente de las últimas `lookback_ret` barras (momentum corto, causal)
    recent_ret = close.pct_change(lookback_ret)

    return is_friday, is_cutoff_bar, intraday_ret, recent_ret


def indicators(df, corte_hora, max_barras_salida, min_retorno_neg, dow_viernes, lookback_ret):
    is_friday, is_cutoff_bar, intraday_ret, recent_ret = _prep(
        df, corte_hora, dow_viernes, lookback_ret
    )

    out = pd.DataFrame(index=df.index)
    out["is_friday"] = is_friday.astype(int)
    out["is_cutoff_bar"] = is_cutoff_bar.astype(int)
    out["intraday_ret_to_bar"] = intraday_ret
    out["recent_ret"] = recent_ret

    # marca de fin de semana: última barra observada de cada día del viernes,
    # calculada de forma causal (no mira hacia adelante): se actualiza barra a
    # barra y solo queda "confirmada" al procesar la siguiente barra fuera del día.
    day_key = df.index.normalize()
    bar_count_in_day = is_friday.groupby(day_key).cumsum()
    out["friday_bar_seq"] = bar_count_in_day.where(is_friday, 0)

    return out


def generate_signals(df, corte_hora, max_barras_salida, min_retorno_neg, dow_viernes, lookback_ret):
    is_friday, is_cutoff_bar, intraday_ret, recent_ret = _prep(
        df, corte_hora, dow_viernes, lookback_ret
    )

    entries = is_cutoff_bar & (intraday_ret < -min_retorno_neg / 100.0) & (recent_ret < 0)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    day_key = df.index.normalize().to_numpy()

    for pos in entry_positions:
        entry_day = day_key[pos]
        # salida por tiempo: h barras después de la entrada
        time_exit_pos = pos + max_barras_salida
        # salida por fin de la sesión del viernes: última barra cuyo día
        # (normalizado) sigue siendo el mismo día del viernes de entrada.
        # Se determina causalmente barra a barra: cuando el día cambia,
        # la barra anterior fue el cierre de la sesión.
        end_of_day_pos = pos
        j = pos
        while j + 1 < n and day_key[j + 1] == entry_day:
            j += 1
        end_of_day_pos = j

        exit_pos = min(time_exit_pos, end_of_day_pos)
        exit_pos = min(exit_pos, n - 1)
        exits.iloc[exit_pos] = True

    return entries, exits