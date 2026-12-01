import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Compra del lunes débil en el DAX con salida a mitad de semana
#
# Nota sobre el diseño anti-lookahead:
#   El "cierre del lunes" y el "cierre del viernes" solo quedan
#   completamente materializados cuando el DÍA CALENDARIO ya terminó, es
#   decir, cuando llega la PRIMERA barra del día siguiente. Detectar "esta
#   es la última barra del día" en el momento en que ocurre requeriría mirar
#   la barra siguiente (shift(-1)) para saber si hay más barras hoy, lo cual
#   es información futura.
#
#   En cambio, detectar "esta es la primera barra de un nuevo día" solo usa
#   la barra ANTERIOR (shift(1)) frente a la fecha actual, algo que ya se
#   conoce en el momento de operar. Por eso el disparo se ejecuta en la
#   primera barra del martes, usando el close de la barra previa (que es la
#   última barra ya cerrada del lunes) y, de forma análoga, se captura el
#   close del viernes en la primera barra del lunes. Ambos valores quedan
#   fijados con ffill (propagación hacia adelante de valores ya conocidos,
#   nunca hacia atrás) por lo que en ningún punto se usa un dato posterior a
#   la barra actual.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "umbral": (0.002, 0.03, "float"),      # caída mínima del lunes vs viernes para entrar
    "hold_days": (2, 8, "int"),            # sesiones (días calendario) máximas en posición
    "pct_target": (0.005, 0.04, "float"),  # recuperación sobre el precio de entrada para salir antes
}


def _build_calendar_features(df):
    """Construye, sin usar datos futuros, las series necesarias:
    marca de primera barra del día, y los cierres de viernes/lunes ya
    materializados y propagados hacia adelante (ffill)."""
    idx = df.index
    dates = idx.normalize()
    weekday = idx.dayofweek  # lunes = 0 ... viernes = 4, domingo = 6

    dates_series = pd.Series(dates, index=idx)
    is_first_bar_of_day = dates_series.ne(dates_series.shift(1))
    if len(is_first_bar_of_day) > 0:
        is_first_bar_of_day.iloc[0] = True

    prev_close = df["close"].shift(1)  # close de la barra anterior, siempre ya conocido

    weekday_series = pd.Series(weekday, index=idx)

    # Close del viernes (o última sesión previa al lunes): se materializa en
    # la primera barra del lunes, usando prev_close (última barra ya cerrada
    # de la sesión anterior).
    friday_close_raw = prev_close.where(is_first_bar_of_day & (weekday_series == 0))
    friday_close = friday_close_raw.ffill()

    # Close del lunes: se materializa en la primera barra del martes, usando
    # prev_close (última barra ya cerrada del lunes).
    monday_close_raw = prev_close.where(is_first_bar_of_day & (weekday_series == 1))
    monday_close = monday_close_raw.ffill()

    return dates, weekday_series, is_first_bar_of_day, prev_close, friday_close, monday_close


def indicators(df, umbral, hold_days, pct_target):
    dates, weekday_series, is_first_bar_of_day, prev_close, friday_close, monday_close = (
        _build_calendar_features(df)
    )

    monday_return = monday_close / friday_close - 1.0

    out = pd.DataFrame(index=df.index)
    out["friday_close"] = friday_close
    out["monday_close"] = monday_close
    out["monday_return"] = monday_return
    out["umbral_ref"] = -float(umbral)
    out["is_first_bar_of_day"] = is_first_bar_of_day.astype(float)
    out["is_tuesday_first_bar"] = (is_first_bar_of_day & (weekday_series == 1)).astype(float)
    # hold_days / pct_target no alteran indicadores continuos (afectan solo
    # a la lógica de salida, que es dependiente de trayectoria), pero se
    # declaran explícitamente para respetar el contrato de parámetros.
    out["hold_days_param"] = float(hold_days)
    out["pct_target_param"] = float(pct_target)
    return out


def generate_signals(df, umbral, hold_days, pct_target):
    dates, weekday_series, is_first_bar_of_day, prev_close, friday_close, monday_close = (
        _build_calendar_features(df)
    )

    monday_return = monday_close / friday_close - 1.0

    n = len(df)
    close_vals = df["close"].values
    prev_close_vals = prev_close.values
    is_first_arr = is_first_bar_of_day.values
    weekday_arr = weekday_series.values
    monday_return_arr = monday_return.values
    dates_arr = dates.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    entry_date = None

    for i in range(n):
        if not in_position:
            if (
                is_first_arr[i]
                and weekday_arr[i] == 1  # primera barra del martes
                and not np.isnan(monday_return_arr[i])
                and monday_return_arr[i] < -umbral
            ):
                entries[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_date = dates_arr[i]
        else:
            if is_first_arr[i]:
                # días calendario transcurridos desde la entrada, evaluados
                # solo con la barra actual y la de entrada (pasado/presente)
                days_elapsed = (
                    pd.Timestamp(dates_arr[i]) - pd.Timestamp(entry_date)
                ).days

                price_now = prev_close_vals[i]  # último close ya cerrado del día previo
                target_hit = (
                    not np.isnan(price_now) and price_now >= entry_price * (1.0 + pct_target)
                )
                time_hit = days_elapsed >= hold_days

                if target_hit or time_hit:
                    exits[i] = True
                    in_position = False
                    entry_price = 0.0
                    entry_date = None

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s