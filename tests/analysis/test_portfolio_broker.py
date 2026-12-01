"""La cartera reconstruida desde las curvas del bróker.

Dos trampas del dato real están en los tests: las series se muestrean en días
distintos —así que alinearlas sin rellenar las deja en nada— y cada estrategia
tiene su propio inicio de fuera de muestra.
"""
import json

import pandas as pd
import pytest

from team_agent.analysis.portfolio_broker import portfolio_broker
from team_agent.persistence.db import init_db


def _experimento(carpeta, equipo, ids, n_retornos=40):
    """Un experimento con `ids` aprobadas, cada una con retornos suficientes.

    `MIN_OBSERVACIONES` en portfolio_creator.py es 30: con menos, la estrategia
    queda fuera del reparto del motor propio y esta cartera no tendría de dónde
    partir.
    """
    carpeta.mkdir(parents=True, exist_ok=True)
    conn = init_db(str(carpeta / "experiment.db"))
    conn.execute(
        "INSERT INTO sessions (id, team, session_num, started_at, data_source,"
        " config_sha) VALUES (?,?,?,?,?,?)",
        (f"ses-{equipo}", equipo, 1, "2026-08-01T10:00:00", "dukascopy", "abc"))
    for k, sid in enumerate(ids):
        conn.execute(
            "INSERT INTO strategies (id, idea_id, team, session_num, name,"
            " symbol, timeframe, status, code_file, created_at, config_sha)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (sid, f"idea-{sid}", equipo, 1, f"nombre de {sid}", "xauusd", "4h",
             "ACTIVE", f"code/{sid}.py", "2026-08-01T10:00:00", "abc"))
        idx = pd.date_range("2022-01-07", periods=n_retornos, freq="1D",
                            name="timestamp")
        # Retornos distintos por estrategia: con series idénticas la varianza
        # conjunta se degenera y el reparto excluye por correlación perfecta.
        vals = [0.01 if (i + k) % 3 else -0.008 for i in range(n_retornos)]
        rel = f"backtests/{sid}/outsample_returns.parquet"
        (carpeta / f"backtests/{sid}").mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"return": vals}, index=idx).to_parquet(carpeta / rel)
        conn.execute(
            "INSERT INTO backtest_results (id, strategy_id, phase, period_start,"
            " period_end, sharpe, max_dd, total_return, n_trades, returns_file,"
            " config_sha) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (f"b-{sid}", sid, "outsample", "2022-01-07", "2022-12-30",
             1.2, -0.1, 0.3, 40, rel, "abc"))
    conn.commit()
    conn.close()
    (carpeta / "code").mkdir(exist_ok=True)
    for sid in ids:
        (carpeta / f"code/{sid}.py").write_text("x = 1\n", encoding="utf-8")
    return carpeta


def _curva(fechas, valores):
    """Una curva de MT5: [fecha, python, etapa1, etapa2]."""
    return [[f, v, v, v] for f, v in zip(fechas, valores)]


def _semanas(inicio, n, paso_dias=7):
    d = pd.date_range(inicio, periods=n, freq=f"{paso_dias}D")
    return [x.strftime("%Y-%m-%d") for x in d]


@pytest.fixture
def repo(tmp_path):
    """Dos aprobadas con curva del bróker y una tercera sin ella."""
    base = _experimento(tmp_path / "exp", "kimi", ["A", "B", "C"])
    fechas = _semanas("2022-01-07", 40)
    mt5 = {
        "A": {"curva": _curva(fechas, [1 + 0.004 * i for i in range(40)])},
        "B": {"curva": _curva(fechas, [1 + 0.002 * i for i in range(40)])},
        # C existe en MT5 pero sin curva del bróker: la cuarta columna es null.
        "C": {"curva": [[f, 1.0, 1.0, None] for f in fechas]},
    }
    ruta = tmp_path / "mt5.json"
    ruta.write_text(json.dumps(mt5), encoding="utf-8")
    return base, ruta


def test_solo_entran_las_que_tienen_curva_del_broker(repo):
    base, ruta = repo
    p = portfolio_broker(base, ruta)
    assert sorted(p.pesos) == ["A", "B"]
    assert "C" in p.excluidas


def test_la_excluida_dice_por_que(repo):
    base, ruta = repo
    p = portfolio_broker(base, ruta)
    assert "curva" in p.excluidas["C"].lower()


def test_los_pesos_son_iguales_y_suman_uno(repo):
    """Partes iguales: con 201 observaciones no se pueden estimar 231
    correlaciones, así que no se calcula HRP sobre datos del bróker."""
    base, ruta = repo
    p = portfolio_broker(base, ruta)
    assert set(p.pesos.values()) == {0.5}
    assert sum(p.pesos.values()) == pytest.approx(1.0)


def test_la_curva_empieza_en_uno_y_tiene_una_semana_por_punto(repo):
    base, ruta = repo
    p = portfolio_broker(base, ruta)
    assert p.curva[0]["v"] == pytest.approx(1.0)
    assert p.semanas == len(p.curva)
    assert set(p.curva[0]) == {"t", "v"}


def test_no_se_rellena_antes_de_la_primera_observacion(repo, tmp_path):
    """Rellenar hacia atrás inventaría un valor de la cartera anterior a los
    datos que existen. La serie que empieza tarde acorta el tramo común."""
    base, ruta = repo
    mt5 = json.loads(ruta.read_text(encoding="utf-8"))
    fechas = _semanas("2022-01-07", 40)
    tarde = fechas[20:]
    mt5["B"]["curva"] = _curva(tarde, [1 + 0.002 * i for i in range(len(tarde))])
    ruta.write_text(json.dumps(mt5), encoding="utf-8")
    p = portfolio_broker(base, ruta)
    assert p.semanas <= 20
    assert p.curva[0]["t"] >= tarde[0]


def test_una_semana_sin_muestra_se_rellena_hacia_delante(repo):
    """Una curva de capital es un nivel, no un flujo: sin observación nueva el
    nivel es el último conocido. Sin esto la intersección se desploma."""
    base, ruta = repo
    mt5 = json.loads(ruta.read_text(encoding="utf-8"))
    faltan = [f for i, f in enumerate(_semanas("2022-01-07", 40)) if i % 4]
    mt5["A"]["curva"] = _curva(faltan, [1 + 0.004 * i for i in range(len(faltan))])
    ruta.write_text(json.dumps(mt5), encoding="utf-8")
    p = portfolio_broker(base, ruta)
    assert p.semanas > 20
    assert p.pct_rellenado > 0


def test_declara_cuanto_se_relleno(repo):
    base, ruta = repo
    p = portfolio_broker(base, ruta)
    assert 0.0 <= p.pct_rellenado <= 1.0


def test_con_menos_de_dos_curvas_no_se_inventa_cartera(repo):
    base, ruta = repo
    mt5 = json.loads(ruta.read_text(encoding="utf-8"))
    fechas = _semanas("2022-01-07", 40)
    for sid in ("B", "C"):
        mt5[sid]["curva"] = [[f, 1.0, 1.0, None] for f in fechas]
    ruta.write_text(json.dumps(mt5), encoding="utf-8")
    p = portfolio_broker(base, ruta)
    assert p.pesos == {}
    assert p.n_estrategias == 0
    assert set(p.excluidas) >= {"B", "C"}


def test_sin_archivo_de_mt5_no_revienta(repo, tmp_path):
    base, _ = repo
    p = portfolio_broker(base, tmp_path / "no-existe.json")
    assert p.pesos == {}
    assert p.curva == []


def test_las_metricas_son_none_cuando_no_hay_cartera(repo, tmp_path):
    """Una raya, nunca un cero: un Sharpe que no se midió no es un Sharpe de 0."""
    base, _ = repo
    p = portfolio_broker(base, tmp_path / "no-existe.json")
    assert p.sharpe is None and p.max_drawdown is None
    assert p.retorno_total is None


def test_lleva_los_nombres_para_no_ensenar_ids(repo):
    base, ruta = repo
    p = portfolio_broker(base, ruta)
    assert p.nombres["A"] == "nombre de A"


def test_sharpe_none_cuando_la_desviacion_es_degenerada(repo):
    """Sin variación entre semanas, el Sharpe no se puede calcular: no es un
    Sharpe de 0.0, es un Sharpe que no se midió. Confundir las dos cosas es el
    defecto que este codebase trata como crítico en cualquier otra métrica."""
    base, ruta = repo
    fechas = _semanas("2022-01-07", 20)
    # Crecimiento a tasa semanal constante: el retorno de cada semana es el
    # mismo, así que la desviación de la cartera es (numéricamente) cero.
    constante = [1.01 ** i for i in range(20)]
    mt5 = {
        "A": {"curva": _curva(fechas, constante)},
        "B": {"curva": _curva(fechas, constante)},
    }
    ruta.write_text(json.dumps(mt5), encoding="utf-8")
    p = portfolio_broker(base, ruta)
    assert p.sharpe is None
    assert p.max_drawdown is not None  # el resto de la cartera sí se calculó


def test_una_fecha_ilegible_no_tumba_el_calculo_y_queda_fuera_del_corte(repo):
    """Una fila con una fecha que no se puede leer en absoluto —ni con
    guiones ni con puntos, un dato de MT5 corrupto— no puede tumbar el
    cálculo: antes de esta guarda, `_fecha` propagaba la excepción y
    `/api/portfolio/broker` devolvía 500 para todos los equipos por una fila
    de una sola estrategia. La fila con fecha ilegible se descarta como si no
    pasara el corte de fuera de muestra, nunca como si lo pasara: el
    resultado tiene que ser idéntico a quitar esa fila a mano."""
    base, ruta = repo
    fechas = _semanas("2022-01-07", 10)
    valores = [1 + 0.004 * i for i in range(10)]

    con_fila_mala = _curva(fechas, valores)
    con_fila_mala[3][0] = "fecha-invalida"
    mt5 = {"A": {"curva": con_fila_mala}, "B": {"curva": _curva(fechas, valores)}}
    ruta.write_text(json.dumps(mt5), encoding="utf-8")
    p_con_fila_mala = portfolio_broker(base, ruta)  # no debe lanzar

    sin_esa_fila = _curva(fechas, valores)[:3] + _curva(fechas, valores)[4:]
    mt5["A"]["curva"] = sin_esa_fila
    ruta.write_text(json.dumps(mt5), encoding="utf-8")
    p_sin_esa_fila = portfolio_broker(base, ruta)

    assert p_con_fila_mala.semanas == p_sin_esa_fila.semanas
    assert p_con_fila_mala.curva == p_sin_esa_fila.curva


def test_el_corte_de_fecha_parsea_en_vez_de_comparar_texto(repo):
    """Si MetaTrader exportara fechas como `2022.01.05` en vez de
    `2022-01-07`, comparar las cadenas tal cual dejaría pasar el corte: el
    punto ordena por encima del guion en ASCII, así que "2022.01.05" >=
    "2022-01-07" como texto aunque el 5 de enero sea ANTERIOR al corte fuera
    de muestra (period_start = "2022-01-07" en `backtest_results`). Parseando
    a fecha real, esas filas quedan fuera."""
    base, ruta = repo
    antes = ["2022.01.01", "2022.01.02", "2022.01.03", "2022.01.04",
             "2022.01.05", "2022.01.06"]
    despues = [f.replace("-", ".") for f in _semanas("2022-01-07", 12)]
    fechas = antes + despues
    valores = [1 + 0.004 * i for i in range(len(fechas))]
    mt5 = {
        "A": {"curva": _curva(fechas, valores)},
        "B": {"curva": _curva(fechas, valores)},
    }
    ruta.write_text(json.dumps(mt5), encoding="utf-8")
    p = portfolio_broker(base, ruta)
    assert p.curva[0]["t"][:10] >= "2022-01-07"
