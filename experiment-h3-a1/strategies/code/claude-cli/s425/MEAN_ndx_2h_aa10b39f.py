import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_down": (2, 6, "int"),
    "drop_pct": (0.3, 2.0, "float"),
    "hold_bars": (1, 10, "int"),
}


def indicators(df, n_down, drop_pct, hold_bars):
    close = df["close"]
    prev_close = close.shift(1)

    # Señal booleana de cierre a la baja en cada barra (continua en el sentido
    # de que se recalcula barra a barra, sin usar información futura)
    down_bar = (close < prev_close).astype(float)

    # Número de cierres consecutivos a la baja terminando en la barra actual
    down_streak = down_bar.groupby((down_bar != down_bar.shift(1)).cumsum()).cumsum()
    down_streak = down_streak.where(down_bar == 1, 0.0)

    # Retorno acumulado de la racha: desde el cierre previo al inicio de la
    # racha hasta el cierre actual. Se calcula con el close de hace
    # `down_streak` barras (shift dinámico vía log-retornos acumulados).
    log_ret = np.log(close / prev_close)
    # retorno acumulado de los últimos n_down periodos (ventana fija, usado
    # para medir la caída de la secuencia de longitud n_down)
    cum_ret_ndown = log_ret.rolling(window=n_down, min_periods=n_down).sum()
    cum_ret_pct = (np.exp(cum_ret_ndown) - 1.0) * 100.0

    # Nivel de referencia para la salida: cierre inmediatamente anterior al
    # inicio de la secuencia de n_down barras a la baja (shift hacia atrás
    # usando solo datos ya conocidos en la barra actual)
    ref_close = close.shift(n_down)

    out = pd.DataFrame(
        {
            "down_streak": down_streak,
            "cum_ret_pct": cum_ret_pct,
            "ref_close": ref_close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_down, drop_pct, hold_bars):
    close = df["close"]
    prev_close = close.shift(1)

    down_bar = (close < prev_close).astype(float)
    down_streak = down_bar.groupby((down_bar != down_bar.shift(1)).cumsum()).cumsum()
    down_streak = down_streak.where(down_bar == 1, 0.0)

    log_ret = np.log(close / prev_close)
    cum_ret_ndown = log_ret.rolling(window=n_down, min_periods=n_down).sum()
    cum_ret_pct = (np.exp(cum_ret_ndown) - 1.0) * 100.0

    ref_close = close.shift(n_down)

    entry_condition = (down_streak >= n_down) & (cum_ret_pct < -drop_pct)
    entries = entry_condition.fillna(False)

    # Salida: cierre supera el cierre previo al inicio de la secuencia, o se
    # agotan hold_bars barras desde la entrada. Se recorre barra a barra para
    # rastrear el estado de posición y el nivel/plazo de referencia sin usar
    # información futura.
    n = len(df)
    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_held = 0
    exit_level = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    ref_arr = ref_close.to_numpy()

    for i in range(n):
        if in_position:
            bars_held += 1
            cond_price = (not np.isnan(exit_level)) and (close_arr[i] > exit_level)
            cond_time = bars_held >= hold_bars
            if cond_price or cond_time:
                exits.iat[i] = True
                in_position = False
                exit_level = np.nan
                bars_held = 0
                # Permitir re-entrada en la misma barra si se cumplen las
                # condiciones (no se fuerza, entries ya fue calculado antes)
        if (not in_position) and entries_arr[i]:
            in_position = True
            bars_held = 0
            exit_level = ref_arr[i]

    entries = entries & (~exits | True)  # entries queda tal cual (señal cruda)
    return entries, exits