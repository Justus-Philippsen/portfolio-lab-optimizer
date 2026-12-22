# Arbeitsweise

Die Skills und Agenten in `.claude/` stammen aus ECC (siehe `.claude/ECC-SOURCE.md`). Bei passenden Aufgaben ohne Nachfrage nutzen:

- Python-Tests schreiben: Skill `python-testing`
- FastAPI-Backend: Skill `fastapi-patterns`
- React-Oberfläche: Skills `react-patterns` und `react-testing`
- Zwei Quellen zeigen verschiedene Zahlen: Skill `metric-reconciliation`
- Vor dem Abschluss einer größeren Änderung: Skill `verification-loop`

Nach größeren Code-Änderungen den passenden Review-Agenten starten:

- Python: `python-reviewer`, bei API-Code `fastapi-reviewer`
- React: `react-reviewer`
- Datenabruf und Fehlerbehandlung: `silent-failure-hunter`
- API-Schlüssel, Uploads, Endpunkte: `security-reviewer`

Bei kleinen Änderungen keine Agenten starten.
