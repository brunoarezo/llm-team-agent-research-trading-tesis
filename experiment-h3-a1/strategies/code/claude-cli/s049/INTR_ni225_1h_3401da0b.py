import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Prima de mantener el riesgo durante la sesión asiática en el Nikkei:
# compra al cierre europeo (contado de Tokio ya cerrado) y venta poco después
# de la apertura de Tokio del día siguiente.
#
# Se asume df indexado en UTC (u hora homogénea a lo largo de toda la serie).
#   - entry_hour: hora (UTC) de la tarde/noche europea usada como cierre de
#     entrada, con el contado de Tokio ya cerrado ese día.
#   - exit_hour:  hora (UTC) poco después de la apertura del contado de Tokio,
#     usada tanto para salir como para anclar el cálculo causal del retorno
#     de la sesión de contado japonesa del propio día (proxy de "apertura de
#     Tokio" para ese cálculo).
#   - max_day_ret: techo (en %) al retorno de esa sesión de contado japonesa
#     ya cerrada; si se superó, no se entra ese día (evita comprar tras un
#     día ya eufórico).
#   - hold_max: número máximo de barras que se mantiene la posición; si se
#     alcanza antes de llegar a exit_hour, fuerza el cierre.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "entry_hour": (13, 21, "int"),
    "exit_hour": (0, 6, "int"),
    "max_day_ret": (0.5, 5.0, "float"),
    "hold_max": (4, 40, "int"),
}


def _session_return(df, exit_hour):
    """Retorno causal desde la última barra con hour == exit_hour (proxy de
    apertura de Tokio) hasta la barra actual. No usa información futura:
    ffill() solo propaga hacia adelante en el tiempo."""
    hours = df.index.hour
    is_session_open_bar = pd.Series(hours == exit_hour, index=df.index)
    session_open_price = df["open"].where(is_session_open_bar).ffill()
    session_ret = df["close"] / session_open_price - 1.0
    return session_ret


def indicators(df, entry_hour, exit_hour, max_day_ret, hold_max):
    hours = pd.Series(df.index.hour, index=df.index)
    weekday = pd.Series(df.index.weekday, index=df.index)
    session_ret = _session_return(df, exit_hour)

    out = pd.DataFrame(index=df.index)
    out["hour"] = hours
    out["weekday"] = weekday
    out["session_ret_pct"] = session_ret * 100.0
    out["is_entry_hour"] = (hours == entry_hour).astype(int)
    out["is_exit_hour"] = (hours == exit_hour).astype(int)
    return out


def generate_signals(df, entry_hour, exit_hour, max_day_ret, hold_max):
    n = len(df)
    hours = df.index.hour.to_numpy()
    weekday = df.index.weekday.to_numpy()
    session_ret = _session_return(df, exit_hour).to_numpy()
    max_ret_frac = max_day_ret / 100.0

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if hours[i] == exit_hour or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if (
                hours[i] == entry_hour
                and weekday[i] < 5
                and not np.isnan(session_ret[i])
                and session_ret[i] <= max_ret_frac
            ):
                entries[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits