"""Verifica el chequeo de fidelidad del resumen del agente.

No necesita GPU ni API key: usa el resumen mock (determinista) y cadenas de ejemplo.
Comprueba que:
- `summary_faithfulness` detecta coincidencias y errores (un id en la lista equivocada);
- el resumen incluye los motivos que la persona escribió y NO inventa motivos para las
  variaciones sin motivo (anti-alucinación, lado determinista).
La medición por entailment NLI (`nli_faithfulness`) cubre el lado del LLM y se corre
donde haya transformers (Kaggle/Colab).
"""
from src.agent.explainer import mock_summary
from src.evaluation.metrics import summary_faithfulness


def _log(reasons=None):
    reasons = reasons or {}
    base = [(1, "accepted", "foto"), (2, "rejected", "cine"), (3, "accepted", "byn"),
            (4, "accepted", "acuarela"), (5, "rejected", "sunset")]
    return {"variations": [
        {"id": i, "decision": d, "params": {"preset": p}, "reason": reasons.get(i, "")}
        for i, d, p in base
    ]}


def test_mock_summary_is_faithful():
    log = _log()
    assert summary_faithfulness(log, mock_summary(log))["faithful"]


def test_natural_summary_matching():
    log = _log()
    s = "Se quedó con tres de las cinco propuestas. Aceptadas: 1, 3 y 4. Rechazadas: 2 y 5."
    assert summary_faithfulness(log, s)["faithful"]


def test_detects_wrong_summary():
    log = _log()
    s = "Aceptadas: 1, 2 y 4. Rechazadas: 3 y 5."  # 2 y 3 quedaron en la lista equivocada
    r = summary_faithfulness(log, s)
    assert not r["faithful"] and not r["accepted_ok"]


def test_unparseable_is_not_faithful():
    log = _log()
    r = summary_faithfulness(log, "El usuario tomó sus decisiones.")
    assert not r["faithful"] and not r["parseable"]


def test_mock_includes_given_reasons_and_does_not_invent():
    log = _log({1: "me gusta la luz", 5: "cambió demasiado la cara"})
    s = mock_summary(log)
    # incluye los motivos reales...
    assert "me gusta la luz" in s and "cambió demasiado la cara" in s
    # ...y solo esos dos (no inventa para las variaciones 2, 3, 4 que no tienen motivo)
    assert s.count("variación") == 2
    # las decisiones siguen siendo fieles
    assert summary_faithfulness(log, s)["faithful"]


def test_realistic_prose_before_labels():
    # Resumen estilo agente real: la prosa menciona varios números ("fue aceptada", etc.)
    # ANTES de las líneas 'Aceptadas:'/'Rechazadas:'. El parser debe anclar en la etiqueta.
    log = _log({1: "me gusta la luz", 5: "cambió demasiado la cara"})
    s = ("La variación 1, de estilo foto natural, fue aceptada porque me gusta la luz. "
         "La variación 2 y la variación 5 no fueron aceptadas, esta última porque cambió "
         "demasiado la cara. Las variaciones 3 y 4 también fueron aceptadas.\n\n"
         "Aceptadas: 1, 3, 4\nRechazadas: 2, 5")
    r = summary_faithfulness(log, s)
    assert r["parsed_accepted"] == [1, 3, 4] and r["parsed_rejected"] == [2, 5]
    assert r["faithful"]


if __name__ == "__main__":
    log = _log({1: "me gusta la luz", 5: "cambió demasiado la cara"})
    print("--- resumen mock (con 2 motivos, 3 sin motivo) ---")
    print(mock_summary(log))
    print("--- chequeo de fidelidad de decisiones ---")
    casos = [
        ("resumen mock", mock_summary(log)),
        ("natural correcto", "Aceptadas: 1, 3 y 4. Rechazadas: 2 y 5."),
        ("con error", "Aceptadas: 1, 2 y 4. Rechazadas: 3 y 5."),
        ("sin listas", "El usuario tomó sus decisiones."),
    ]
    for nombre, s in casos:
        r = summary_faithfulness(log, s)
        print(f"[{nombre:18}] faithful={str(r['faithful']):5}  "
              f"aceptadas={r['parsed_accepted']}  rechazadas={r['parsed_rejected']}")
    test_mock_summary_is_faithful()
    test_natural_summary_matching()
    test_detects_wrong_summary()
    test_unparseable_is_not_faithful()
    test_mock_includes_given_reasons_and_does_not_invent()
    test_realistic_prose_before_labels()
    print("OK: 6/6 casos como se esperaba")
