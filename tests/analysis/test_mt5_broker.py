"""El cruce entre el JSON de MT5 y las bases de los experimentos.

El caso que importa está en el nombre del primer test: el archivo vive en el
directorio de un equipo y sus estrategias son de otro.
"""
import json

import pytest

from team_agent.analysis.mt5 import curva_broker, resultados_broker
from team_agent.persistence.db import init_db


def _base(carpeta, equipo, ids):
    """Un experimento con `ids` estrategias aprobadas del equipo dado.

    `idea_id` y `code_file` son NOT NULL en el esquema aunque este test no los
    mire: sin ellos el INSERT revienta con IntegrityError.
    """
    carpeta.mkdir(parents=True, exist_ok=True)
    conn = init_db(str(carpeta / "experiment.db"))
    for sid in ids:
        conn.execute(
            "INSERT INTO strategies (id, idea_id, team, session_num, name,"
            " symbol, timeframe, status, code_file, created_at, config_sha)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (sid, f"idea-{sid}", equipo, 1, f"nombre de {sid}", "xauusd", "4h",
             "ACTIVE", f"code/{sid}.py", "2026-08-01T10:00:00", "abc123"))
    conn.commit()
    conn.close()
    return carpeta


def _entrada(**cambios):
    """Una entrada del JSON con la forma real, nueve métricas incluidas."""
    d = {
        "nombre": "da igual, el nombre bueno sale de la base",
        "simbolo": "XAUUSD", "tf": "4h", "brokerSimbolo": "XAUUSD",
        "emparejadas": 1.0, "salida": 1.0, "pasa": True,
        "nPy": 100, "nE1": 100, "nE2": 98,
        "nBarrasPy": 1000, "nBarrasBroker": 1010,
        "metricas": {
            "n_trades": [100.0, 100.0, 98.0],
            "sharpe_ratio": [1.00, 0.99, 1.40],
            "sortino_ratio": [1.20, 1.19, 1.60],
            "calmar_ratio": [0.80, 0.79, 1.00],
            "max_drawdown": [-0.10, -0.11, -0.09],
            "total_return": [0.40, 0.39, 0.55],
            "win_rate": [0.33, 0.33, 0.35],
            "profit_factor": [1.30, 1.29, 1.45],
            "expectancy": [0.05, 0.05, 0.07],
        },
        "curva": [["2018-01-02", 1.0, 1.0, 1.0],
                  ["2018-02-02", 1.1, 1.1, 1.2],
                  ["2018-03-02", 1.2, 1.2, 1.3]],
    }
    d.update(cambios)
    return d


@pytest.fixture
def repo(tmp_path):
    """Dos experimentos y un JSON dentro del de kimi con estrategias de la otra.

    Es la situación real: `experiment/mt5_resultados.json` vive en la carpeta
    de kimi pero cruza los dos equipos -- de las 15 estrategias que verifica,
    12 son de `claude-cli` y 3 son de `kimi` (decisión 0088). Este fixture
    reproduce el caso mínimo, una entrada que referencia una estrategia del
    otro equipo, para probar que el equipo sale de la base y no de la carpeta.
    """
    kimi = _base(tmp_path / "exp-a", "kimi", ["K1"])
    claude = _base(tmp_path / "exp-b", "claude-cli", ["C1", "C2"])
    ruta = kimi / "mt5_resultados.json"
    ruta.write_text(json.dumps({"C1": _entrada()}), encoding="utf-8")
    return [kimi, claude], ruta


def test_el_equipo_sale_de_la_base_y_no_de_la_carpeta_del_json(repo):
    dirs, ruta = repo
    r = resultados_broker(dirs, ruta)
    assert [f.id for f in r.verificadas] == ["C1"]
    assert r.verificadas[0].equipo == "claude-cli"
    assert r.verificadas[0].nombre == "nombre de C1"


def test_las_pendientes_son_la_diferencia_real(repo):
    """No una lista fija: la cifra tiene que seguir siendo cierta al verificar
    más estrategias."""
    dirs, ruta = repo
    r = resultados_broker(dirs, ruta)
    assert sorted(p.id for p in r.pendientes) == ["C2", "K1"]
    assert r.resumen["pendientes"] == 2


def test_una_metrica_nula_sobrevive_como_nula(repo):
    """El caso del crudo: cero operaciones y las nueve métricas en None."""
    dirs, ruta = repo
    sin = _entrada(nE2=0, metricas={k: [v[0], v[1], None]
                                    for k, v in _entrada()["metricas"].items()})
    ruta.write_text(json.dumps({"C1": sin}), encoding="utf-8")
    r = resultados_broker(dirs, ruta)
    f = r.verificadas[0]
    assert f.metricas["sharpe_ratio"]["broker"] is None
    assert f.metricas["sharpe_ratio"]["python"] == 1.00
    assert f.delta_sharpe is None
    assert f.veredicto == "no ejecuta"
    assert r.resumen["no_ejecutan"] == 1


def test_opero_pero_el_sharpe_del_broker_no_esta(repo):
    """Distinto de `no ejecuta`: sí hubo operaciones, pero falta el dato."""
    dirs, ruta = repo
    m = _entrada()["metricas"]
    sin_sharpe = _entrada(metricas={**m, "sharpe_ratio": [1.00, 0.99, None]})
    ruta.write_text(json.dumps({"C1": sin_sharpe}), encoding="utf-8")
    r = resultados_broker(dirs, ruta)
    f = r.verificadas[0]
    assert f.veredicto == "sin dato"
    assert r.resumen["sin_dato"] == 1


def test_clasifica_por_sharpe_del_broker_contra_el_de_python(repo):
    dirs, ruta = repo
    m = _entrada()["metricas"]
    peor = _entrada(metricas={**m, "sharpe_ratio": [1.00, 0.99, 0.40]})
    ruta.write_text(json.dumps({"C1": _entrada(), "C2": peor}), encoding="utf-8")
    r = resultados_broker(dirs, ruta)
    por_id = {f.id: f.veredicto for f in r.verificadas}
    assert por_id == {"C1": "mejora", "C2": "empeora"}
    assert r.resumen["mejoran"] == 1 and r.resumen["empeoran"] == 1


def test_se_ordenan_por_cuanto_cambio_el_sharpe(repo):
    dirs, ruta = repo
    m = _entrada()["metricas"]
    peor = _entrada(metricas={**m, "sharpe_ratio": [1.00, 0.99, 0.40]})
    ruta.write_text(json.dumps({"C2": peor, "C1": _entrada()}), encoding="utf-8")
    r = resultados_broker(dirs, ruta)
    assert [f.id for f in r.verificadas] == ["C1", "C2"]


def test_la_que_no_ejecuta_va_al_final_del_orden(repo):
    """No tiene delta, y colarla en medio del orden fingiría que sí."""
    dirs, ruta = repo
    m = _entrada()["metricas"]
    sin = _entrada(nE2=0, metricas={k: [v[0], v[1], None] for k, v in m.items()})
    ruta.write_text(json.dumps({"C1": sin, "C2": _entrada()}), encoding="utf-8")
    r = resultados_broker(dirs, ruta)
    assert [f.id for f in r.verificadas] == ["C2", "C1"]


def test_un_resultado_de_una_estrategia_que_ya_no_esta_aprobada_se_cuenta(repo):
    dirs, ruta = repo
    ruta.write_text(json.dumps({"C1": _entrada(), "FANTASMA": _entrada()}),
                    encoding="utf-8")
    r = resultados_broker(dirs, ruta)
    assert [f.id for f in r.verificadas] == ["C1"]
    assert r.huerfanas == 1


def test_cuenta_cuantas_emparejan_al_cien_por_cien(repo):
    dirs, ruta = repo
    ruta.write_text(json.dumps({"C1": _entrada(),
                                "C2": _entrada(emparejadas=0.94)}),
                    encoding="utf-8")
    r = resultados_broker(dirs, ruta)
    assert r.resumen["emparejan_100"] == 1
    assert r.resumen["verificadas"] == 2


def test_sin_json_no_revienta_y_lo_dice(repo):
    dirs, ruta = repo
    ruta.unlink()
    r = resultados_broker(dirs, ruta)
    assert r.disponible is False
    assert r.verificadas == [] and r.pendientes == []


def test_la_curva_devuelve_dos_series_alineadas_y_rebasadas(repo):
    _, ruta = repo
    c = curva_broker("C1", ruta)
    assert len(c["broker"]) == len(c["python"]) == 3
    assert [p["t"] for p in c["broker"]] == [p["t"] for p in c["python"]]
    assert c["broker"][0]["v"] == 1.0 and c["python"][0]["v"] == 1.0


def test_sin_curva_del_broker_no_hay_ninguna_de_las_dos(repo):
    """Emitir la de Python sola daría un gráfico que parece del bróker."""
    _, ruta = repo
    ruta.write_text(json.dumps({"C1": _entrada(
        curva=[["2018-01-02", 1.0, 1.0, None], ["2018-02-02", 1.1, 1.1, None]])}),
        encoding="utf-8")
    c = curva_broker("C1", ruta)
    assert c == {"broker": [], "python": []}


def test_una_estrategia_que_no_esta_en_el_json_da_curvas_vacias(repo):
    _, ruta = repo
    assert curva_broker("NO_EXISTE", ruta) == {"broker": [], "python": []}


# ---------------------------------------------------------------------------
# Los pares y la curva realizada del bróker (decisions/0113).
# ---------------------------------------------------------------------------

def _base_con(tmp_path, sids):
    """Una base mínima con esas estrategias en ACTIVE."""
    import sqlite3
    d = tmp_path / "exp"
    d.mkdir(exist_ok=True)
    c = sqlite3.connect(d / "experiment.db")
    c.execute("CREATE TABLE strategies (id TEXT, team TEXT, name TEXT,"
              " symbol TEXT, timeframe TEXT, status TEXT)")
    for sid in sids:
        c.execute("INSERT INTO strategies VALUES (?,?,?,?,?,'ACTIVE')",
                  (sid, "claude", f"nombre de {sid}", sid.split("_")[1],
                   sid.split("_")[2]))
    c.commit(); c.close()
    return d


def _fila_v2(**extra):
    base = {
        "nombre": "x", "simbolo": "X", "tf": "4h", "brokerSimbolo": "X",
        "emparejadas": 1.0, "salida": 1.0, "pasa": True,
        "nPy": 10, "nE1": 10, "nE2": 10,
        "metricas": {"sharpe_ratio": [1.0, 1.0, 2.0],
                     "total_return": [0.1, 0.1, 0.9]},
        "curva": [["2020-01-01", 1.0, 1.0, 1.0, 1.0],
                  ["2020-06-01", 1.1, 1.1, 1.9, 1.5]],
    }
    base.update(extra)
    return base


class TestPares:
    def test_las_de_par_entran_en_el_informe(self, tmp_path):
        """Sin esto, las 6 verificadas de par no aparecen en la web."""
        from team_agent.analysis.mt5 import resultados_broker
        d = _base_con(tmp_path, ["TREN_xauusd_4h_aaaaaaaa",
                                 "PAIR_audjpy-gbpjpy_4h_bbbbbbbb"])
        uno = tmp_path / "uno.json"
        par = tmp_path / "par.json"
        uno.write_text(json.dumps({"TREN_xauusd_4h_aaaaaaaa": _fila_v2()}),
                       encoding="utf-8")
        par.write_text(json.dumps({"PAIR_audjpy-gbpjpy_4h_bbbbbbbb": _fila_v2()}),
                       encoding="utf-8")
        r = resultados_broker([d], uno, par)
        assert {f.id for f in r.verificadas} == {"TREN_xauusd_4h_aaaaaaaa",
                                                 "PAIR_audjpy-gbpjpy_4h_bbbbbbbb"}
        assert r.pendientes == []

    def test_sin_archivo_de_pares_sigue_funcionando(self, tmp_path):
        from team_agent.analysis.mt5 import resultados_broker
        d = _base_con(tmp_path, ["TREN_xauusd_4h_aaaaaaaa"])
        uno = tmp_path / "uno.json"
        uno.write_text(json.dumps({"TREN_xauusd_4h_aaaaaaaa": _fila_v2()}),
                       encoding="utf-8")
        r = resultados_broker([d], uno, tmp_path / "no-existe.json")
        assert len(r.verificadas) == 1


class TestFuenteDelBroker:
    """La columna «bróker» sale SIEMPRE del P&L reconstruido desde precios.

    El realizado —con swap y comisión— sigue en el JSON pero no se muestra: el
    tester aplica el swap de HOY, nominal por lote, a los ocho años, y en 2018
    pesa tres veces más que ahora (decisions/0120). Mostrarlo era enseñar una
    cota superior como si fuera una medición.
    """

    _REALIZADO = {"sharpe_ratio": 1.5, "total_return": 2.0,
                  "max_drawdown": -0.3, "n_trades": 10.0,
                  "win_rate": 0.5, "profit_factor": 1.8, "expectancy": 1.2}

    def test_ignora_el_realizado_aunque_lo_haya(self, tmp_path):
        from team_agent.analysis.mt5 import resultados_broker
        d = _base_con(tmp_path, ["TREN_xauusd_4h_aaaaaaaa"])
        uno = tmp_path / "uno.json"
        uno.write_text(json.dumps({"TREN_xauusd_4h_aaaaaaaa": _fila_v2(
            metricasBroker=self._REALIZADO)}), encoding="utf-8")
        f = resultados_broker([d], uno).verificadas[0]
        # 2.0 del reconstruido desde precios, no 1.5 del realizado.
        assert f.metricas["sharpe_ratio"]["broker"] == pytest.approx(2.0)
        assert f.fuente_broker == "precios"

    def test_sin_realizado_da_lo_mismo(self, tmp_path):
        from team_agent.analysis.mt5 import resultados_broker
        d = _base_con(tmp_path, ["TREN_xauusd_4h_aaaaaaaa"])
        uno = tmp_path / "uno.json"
        uno.write_text(json.dumps({"TREN_xauusd_4h_aaaaaaaa": _fila_v2()}),
                       encoding="utf-8")
        f = resultados_broker([d], uno).verificadas[0]
        assert f.metricas["sharpe_ratio"]["broker"] == pytest.approx(2.0)
        assert f.fuente_broker == "precios"

    def test_sortino_y_calmar_se_muestran(self, tmp_path):
        """Con la curva por precio no hay métrica que falte: la curva es de
        equity barra a barra, no escalonada."""
        from team_agent.analysis.mt5 import resultados_broker
        d = _base_con(tmp_path, ["TREN_xauusd_4h_aaaaaaaa"])
        uno = tmp_path / "uno.json"
        e = _fila_v2(metricasBroker=self._REALIZADO)
        e["metricas"]["sortino_ratio"] = [1.0, 1.0, 3.0]
        uno.write_text(json.dumps({"TREN_xauusd_4h_aaaaaaaa": e}), encoding="utf-8")
        f = resultados_broker([d], uno).verificadas[0]
        assert f.metricas["sortino_ratio"]["python"] == pytest.approx(1.0)
        assert f.metricas["sortino_ratio"]["broker"] == pytest.approx(3.0)


class TestCurvaPorPrecio:
    def test_la_curva_del_broker_usa_la_cuarta_columna(self, tmp_path):
        from team_agent.analysis.mt5 import curva_broker
        uno = tmp_path / "uno.json"
        uno.write_text(json.dumps({"S": _fila_v2()}), encoding="utf-8")
        c = curva_broker("S", uno)
        # La cuarta columna (precios) es 1.0 -> 1.9; la quinta (realizada,
        # 1.0 -> 1.5) está en el archivo y NO se usa (decisions/0120).
        assert c["broker"][-1]["v"] == pytest.approx(1.9)
        assert c["python"][-1]["v"] == pytest.approx(1.1)

    def test_sin_quinta_columna_da_lo_mismo(self, tmp_path):
        from team_agent.analysis.mt5 import curva_broker
        uno = tmp_path / "uno.json"
        e = _fila_v2()
        e["curva"] = [[f[0], f[1], f[2], f[3]] for f in e["curva"]]
        uno.write_text(json.dumps({"S": e}), encoding="utf-8")
        c = curva_broker("S", uno)
        assert c["broker"][-1]["v"] == pytest.approx(1.9)

    def test_busca_tambien_en_el_archivo_de_pares(self, tmp_path):
        from team_agent.analysis.mt5 import curva_broker
        uno = tmp_path / "uno.json"
        par = tmp_path / "par.json"
        uno.write_text("{}", encoding="utf-8")
        par.write_text(json.dumps({"PAIR_x": _fila_v2()}), encoding="utf-8")
        c = curva_broker("PAIR_x", uno, par)
        assert c["broker"][-1]["v"] == pytest.approx(1.9)
