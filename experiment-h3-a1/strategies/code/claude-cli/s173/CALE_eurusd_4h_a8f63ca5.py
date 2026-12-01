import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_ret": (0.3, 2.5, "float"),
    "n_sem": (8, 52, "int"),
    "hold_bars": (2, 16, "int"),
}


def indicators(df, k_ret, n_sem, hold_bars):
    """
    Calcula, sobre barras de 4h ya cerradas, los valores continuos que
    sostienen la estrategia: el retorno acumulado de la semana en curso
    (materializado al cierre del miércoles) y la desviación típica de ese
    retorno semanal medida sobre las n_sem semanas previas (excluyendo la
    semana en curso). Todo se construye con ffill/shift(1) hacia atrás,
    nunca con información futura.
    """
    close = df["close"]
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)  # Lunes=0 ... Domingo=6

    # Último cierre observado de miércoles (día 2). Se mantiene constante
    # (ffill) hasta que aparece el siguiente miércoles: durante jueves y
    # viernes ya representa el cierre FINAL del miércoles de esa semana.
    close_miercoles = close.where(dow == 2).ffill()

    # Cierre de viernes actualizándose barra a barra mientras es viernes.
    close_viernes_running = close.where(dow == 4).ffill()

    # Ancla semanal: se congela el valor de close_viernes_running tal como
    # estaba en cada barra de miércoles (momento en que aún no ha llegado
    # ningún viernes de la semana en curso), y se mantiene fijo (ffill) a
    # lo largo de jueves y viernes. Así nunca se contamina con los propios
    # cierres del viernes en curso.
    close_viernes_previo = close_viernes_running.where(dow == 2).ffill()

    # Retorno acumulado de la semana en curso, ya cerrado el miércoles.
    ret_semana = close_miercoles / close_viernes_previo - 1.0

    # Primera barra de 4h del jueves (transición hacia dow==3).
    is_first_thu = (dow == 3) & (dow.shift(1) != 3)

    # Muestra el retorno semanal solo una vez por semana, en la apertura
    # del jueves, para poder calcular su dispersión histórica sin mezclar
    # la meseta constante de ret_semana dentro de cada semana.
    ret_thu_sparse = ret_semana.where(is_first_thu)
    ret_thu_vals = ret_thu_sparse.dropna()

    # Desviación típica de las n_sem semanas PREVIAS (shift(1) excluye la
    # semana en curso de su propio umbral).
    std_weekly = ret_thu_vals.rolling(window=n_sem, min_periods=n_sem).std().shift(1)
    std_semanal = std_weekly.reindex(idx).ffill()

    out = pd.DataFrame(
        {
            "ret_semana": ret_semana,
            "close_miercoles": close_miercoles,
            "close_viernes_previo": close_viernes_previo,
            "std_semanal": std_semanal,
        },
        index=idx,
    )
    return out


def generate_signals(df, k_ret, n_sem, hold_bars):
    ind = indicators(df, k_ret, n_sem, hold_bars)
    close = df["close"]
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)

    is_first_thu = (dow == 3) & (dow.shift(1) != 3)

    ret_semana = ind["ret_semana"]
    std_semanal = ind["std_semanal"]
    close_viernes_previo = ind["close_viernes_previo"]

    # Entrada larga: primera barra de 4h del jueves, con la semana ya
    # cerrada (hasta el miércoles) suficientemente débil.
    entries = is_first_thu & std_semanal.notna() & (ret_semana <= -k_ret * std_semanal)
    entries = entries.fillna(False).astype(bool)

    # Barras transcurridas desde la última entrada (vectorizado, causal:
    # solo usa índices de entradas ya ocurridas, propagados hacia delante).
    pos = np.arange(len(idx))
    entry_pos = pd.Series(np.where(entries.values, pos, np.nan), index=idx).ffill()
    bars_since_entry = pd.Series(pos - entry_pos.values, index=idx)
    hold_exit = (bars_since_entry >= hold_bars) & entry_pos.notna()

    # Última barra de 4h del viernes: aquella cuya ventana de 4h cruza la
    # medianoche siendo el día actual viernes (cálculo puramente de
    # calendario sobre el propio timestamp de la barra, no de precios).
    crosses_midnight = (idx + pd.Timedelta(hours=4)).normalize() > idx.normalize()
    last_bar_of_day = pd.Series(crosses_midnight, index=idx)
    friday_close_exit = (dow == 4) & last_bar_of_day

    # El precio recupera el nivel del cierre del viernes anterior.
    recover_exit = close >= close_viernes_previo

    exits = friday_close_exit | recover_exit.fillna(False) | hold_exit.fillna(False)
    exits = exits.fillna(False).astype(bool)

    return entries, exits