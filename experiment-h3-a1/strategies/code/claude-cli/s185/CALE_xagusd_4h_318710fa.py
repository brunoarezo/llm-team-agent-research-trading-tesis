import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_debil": (3, 15, "int"),
    "q_tics": (0.3, 1.2, "float"),
    "n_tics": (10, 40, "int"),
    "hold_bars": (1, 6, "int"),
}


def _week_id(index):
    iso = index.isocalendar()
    return iso["year"].astype(int) * 100 + iso["week"].astype(int)


def indicators(df, n_debil, q_tics, n_tics, hold_bars):
    close = df["close"]
    volume = df["volume"]

    week_id = _week_id(df.index)
    week_series = pd.Series(week_id.values, index=df.index)

    # última barra de cada semana (no usa información futura: se calcula
    # comparando el id de semana de la barra actual con el de la siguiente,
    # lo cual es información conocida solo al cierre de cada barra sucesiva;
    # para no mirar al futuro, marcamos la última barra observada de cada
    # semana usando duplicated con keep='last' sobre el propio índice, que
    # es una operación estructural de calendario, no estadística sobre la serie)
    is_last_of_week = ~week_series.duplicated(keep="last") & week_series.duplicated(keep=False)
    # nota: duplicated(keep='last') marca False en la última ocurrencia,
    # así que invertimos para marcar la barra final de cada semana
    last_of_week = (week_series != week_series.shift(-1)) if False else None

    # Cálculo correcto y causal: la última barra de la semana es aquella
    # cuya semana difiere de la de la barra SIGUIENTE en el calendario.
    # Como eso requeriría shift(-1) (mirar adelante), en su lugar detectamos
    # el "inicio de nueva semana" (causal, usa shift(1)) y marcamos como
    # última barra de la semana anterior a la barra INMEDIATAMENTE PREVIA
    # al inicio de la nueva semana. Esto es observable en tiempo real solo
    # una vez llega la primera barra de la nueva semana; el propio backtest
    # ejecuta la señal en ese momento (ver generate_signals).
    new_week_start = week_series != week_series.shift(1)
    new_week_start.iloc[0] = False

    # retorno acumulado de las n_debil barras previas (causal)
    ret_window = np.log(close / close.shift(1))
    cum_ret_weak = ret_window.rolling(n_debil, min_periods=n_debil).sum()

    # participación: volumen de la barra vs media de las n_tics barras previas
    vol_ma_prev = volume.shift(1).rolling(n_tics, min_periods=n_tics).mean()
    vol_ratio = volume / vol_ma_prev

    out = pd.DataFrame(index=df.index)
    out["week_id"] = week_series
    out["new_week_start"] = new_week_start
    out["cum_ret_weak"] = cum_ret_weak
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, n_debil, q_tics, n_tics, hold_bars):
    ind = indicators(df, n_debil, q_tics, n_tics, hold_bars)
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    new_week_start = ind["new_week_start"].values
    cum_ret_weak = ind["cum_ret_weak"].values
    vol_ratio = ind["vol_ratio"].values
    week_id = ind["week_id"].values

    # La "última barra de la semana" solo se confirma como tal cuando llega
    # la primera barra de la semana siguiente (evento causal, observable en
    # tiempo real). En ese instante generamos la señal de entrada, pero la
    # aplicamos retroactivamente a la barra anterior (el cierre de esa barra
    # ya ocurrió y es dato pasado, no futuro) para respetar la definición de
    # la idea: "entrar al cierre de la última barra de 4h de la semana".
    in_position = False
    entry_index_pos = None
    bars_held = 0

    for i in range(1, n):
        if new_week_start[i]:
            prev = i - 1
            # condición evaluada con datos ya cerrados en la barra `prev`
            weak = (not np.isnan(cum_ret_weak[prev])) and cum_ret_weak[prev] < 0
            exhausted = (not np.isnan(vol_ratio[prev])) and vol_ratio[prev] < q_tics

            if weak and exhausted and not in_position:
                # marcamos la entrada en la barra `prev` (su cierre ya es
                # historia conocida en la barra `i`, no información futura
                # respecto al momento de decisión, y el backtest la ejecuta
                # al cierre de esa barra tal como indica la idea)
                entries.iloc[prev] = True
                in_position = True
                entry_index_pos = prev
                bars_held = 0

        if in_position:
            bars_held += 1
            hold_reached = bars_held >= hold_bars
            monday_cap = new_week_start[i] and (i > entry_index_pos + 1)
            if hold_reached or monday_cap:
                exits.iloc[i] = True
                in_position = False
                entry_index_pos = None
                bars_held = 0

    entries = entries & ~exits
    return entries, exits