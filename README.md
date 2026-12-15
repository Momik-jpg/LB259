# CO2 Emissions Analysis

[![CI](https://github.com/Momik-jpg/LB259/actions/workflows/ci.yml/badge.svg)](https://github.com/Momik-jpg/LB259/actions/workflows/ci.yml) [![Lizenz: Projektlizenz](https://img.shields.io/badge/Lizenz-Project-lightgrey.svg)](LICENSE)

Schulprojekt zur Frage, wie gut sich jährliche CO₂-Emissionen aus Bevölkerungs-, Wirtschafts- und Energiedaten abschätzen lassen. Datenbasis: [CO₂-Datenkatalog von Our World in Data](https://catalog.ourworldindata.org/emissions/owid_co2/).

**Im Demo-Sample** schlägt das Modell den Median in vier von fünf Länderaufteilungen. In der fünften gewinnt der Median. [Vergleich nachrechnen](#reproduzieren).

## Ergebnisse

### Gruppierte Validierung mit 22 Ländern

Der Entscheidungsbaum mit Tiefe 6 hatte den kleinsten MAE auf der Validierungsgruppe (4 Länder). Nach der Modellwahl wurden Baum und Median-Baseline nur mit den Trainings- und Validierungsdaten trainiert. Die Schlussbewertung auf 6 bisher unbekannten Ländern (256 Zeilen) ergibt:

- **Entscheidungsbaum:** MAE je Zeile 16,698; MAE bei gleicher Gewichtung je Land 15,143; RMSE 25,394; R² 0,687.
- **Konstanter Median:** MAE je Zeile 41,993; MAE bei gleicher Gewichtung je Land 39,683; RMSE 46,422; R² −0,045.

MAE ist der mittlere absolute Fehler. MAE und RMSE verwenden die Einheit des Zielfelds. Im Demo-Sample bezeichnet `co2` die jährlichen territorialen CO₂-Emissionen aus fossilen Brennstoffen und Industrie in Millionen Tonnen (Mt).

### Wie stark hängt das Ergebnis von der Länderaufteilung ab?

`python validate_model.py --sensitivity` wiederholt die Modellwahl auf fünf festgelegten Aufteilungen. In vier davon ist das ausgewählte Modell besser als der konstante Median. In der Aufteilung mit Seed 17 ist der Median jedoch deutlich besser (MAE 25,733 statt 48,556). Der Modell-MAE liegt je nach Aufteilung zwischen 16,698 und 69,617. Die Testgruppen überlappen; daraus lässt sich weder ein Konfidenzintervall noch eine globale Prognose ableiten. Der stärkere Median wird im Diagramm auch mit Text markiert, nicht nur mit Farbe.

![Fünf Länderaufteilungen mit Modellwahl nach Validierungs-MAE je Zeile. Beim Test-MAE je Zeile gewinnt das Modell viermal; der Median gewinnt bei Seed 17.](plots/country-holdout-sensitivity.svg)

Die Grafik lässt sich aus dem JSON-Report neu erzeugen (Bash, PowerShell 7 oder Windows PowerShell 5.1). Ein Stern bei «Median besser» erklärt, wenn die gerundeten Zahlen gleich aussehen, der ungerundete Medianfehler aber tiefer ist:

```shell
python validate_model.py --sensitivity --json > holdout.json
python tools/render_sensitivity.py holdout.json plots/country-holdout-sensitivity.svg
```

Der Renderer akzeptiert UTF-8 und UTF-16 mit BOM. Letzteres ist das [Weiterleitungsformat von Windows PowerShell 5.1](https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.core/about/about_character_encoding?view=powershell-5.1#character-encoding-in-windows-powershell).
Eine vorhandene Grafik wird erst ersetzt, wenn die neue Datei vollständig geschrieben ist. Scheitert das Schreiben, bleibt die bisherige SVG-Datei erhalten.

## Inhalt

- `data_description.ipynb`: Datenqualität, Kennzahlen und Verteilungen
- `model.ipynb`: ursprünglicher Modellvergleich der Abgabe
- `evaluation.ipynb`: ursprüngliche Auswertung und Visualisierungen
- `validate_model.py`: strengere, gruppierte Validierung auf unbekannten Ländern
- [Versioniertes Demo-Sample](data/co2_clean_1000.csv): 1'000 Zeilen aus 22 Ländern, 1965–2022

## Reproduzieren

**Voraussetzung: Python 3.12** (dieselbe Version wie in der CI). Für den reinen Modellvergleich brauchst du weder Jupyter noch eine grafische Oberfläche.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-validate.txt
python validate_model.py
```

Unter Linux und macOS: `python3.12 -m venv .venv` und `source .venv/bin/activate`. Die übrigen Python-Befehle bleiben gleich.

Für die drei ursprünglichen Notebooks installierst du die Zusatzwerkzeuge in derselben Umgebung:

```powershell
python -m pip install -r requirements.txt
jupyter lab
```

Mit `python validate_model.py --data pfad/zur/datei.csv` lässt sich eine andere CSV mit den Spalten `country`, `population`, `gdp`, `energy_per_capita`, `methane` und `co2` prüfen. Fehlende und doppelte Pflichtspalten werden namentlich gemeldet. Ohne `--data` wird nur das versionierte Sample verwendet; der Modelllauf lädt keine Daten aus dem Netz.

Die CSV darf UTF-8 mit oder ohne BOM oder UTF-16 mit BOM sein. So lassen sich auch UTF-16-Exporte von Windows einlesen, ohne sie zuerst umzuwandeln. Das Dateiformat für Trennzeichen und Dezimalzahlen wählst du unabhängig davon mit `--csv-style`.

Mit `python validate_model.py --sensitivity --json` lassen sich dieselben Resultate als JSON weiterverwenden. Die [GitHub-Prüfung](https://github.com/Momik-jpg/LB259/actions/workflows/ci.yml) stellt den Report für das versionierte Demo-Sample als Artefakt `co2-country-holdout` bereit. Er enthält Kennzahlen und Ländergruppen, keine Eingabepfade oder Rohdaten. Die Eingabeprüfung meldet, wie viele CSV-Datensätze verwendet wurden und wie viele wegen fehlender Länderangaben, ungültiger Zahlen oder falscher Spaltenanzahl ausgeschlossen wurden. Fehlerhafte CSV-Anführungszeichen brechen den Lauf ab, statt einen Teilreport zu erzeugen. Die Meldung nennt die physische Zeile, bei der der Parser den Fehler erkannt hat; bei mehrzeiligen Feldern kann die Ursache weiter oben liegen. Bei ungültigen Jahren oder doppelten Länderjahren nennt die Meldung zusätzlich die physische Endzeile der betroffenen Datensätze. Jeder übersprungene Datensatz zählt nur einmal. Mit `--strict-input` bricht die Prüfung vor dem Training ab, sobald ein Datensatz ausgeschlossen würde. Die Meldung nennt für bis zu fünf betroffene Datensätze die physische Endzeile und den Grund, ohne Zellinhalte auszugeben. Diese Hinweise erscheinen auch dann, wenn danach weniger als sechs gültige Länder übrig wären. So lässt sich etwa in CI sicherstellen, dass das Demo-Sample vollständig verwendet wird; ohne Flag bleibt die bisherige Auswertung mit Qualitätszählern erhalten. Extrem grosse, aber endliche Werte ausserhalb des unterstützten Float32-Bereichs brechen den Modelllauf mit Datensatznummer ab, statt Zeilen still zu entfernen oder einen Fehler aus der Modellbibliothek anzuzeigen. Der SHA-256-Fingerabdruck bezeichnet die eingelesene CSV-Datei exakt, einschliesslich ihrer Zeilenumbrüche und einer allfälligen BOM-Kennung. Git verwendet für das mitgelieferte Demo-Sample und die Grafik LF-Zeilenumbrüche auf allen Plattformen.

Der JSON-Report nennt ausserdem die Python-, NumPy- und scikit-learn-Versionen. Unter `countries_by_split` stehen pro Durchlauf die Länder und ihre Zeilenzahl für Training, Validierung und Test. So lässt sich direkt im Artefakt prüfen, dass jedes Land nur einer Menge angehört und die Summen zur Stichprobe passen. Jeder Split hat eine SHA-256-Prüfsumme seiner Train-, Validierungs- und Testzuordnung innerhalb der bereinigten Zeilen. Damit lassen sich zwei Läufe auf gleicher Eingabe vergleichen, ohne zusätzliche Rohdaten oder Dateipfade in den Report zu schreiben.

Mit `python validate_model.py --by-country` zeigt der Textbericht für den Standardsplit die Testzeilen und den MAE pro Land für Modell und Median. JSON enthält diese Aufschlüsselung für jeden berechneten Split. Am einfachen Mittel der Länder-MAE erkennt man den Fehler bei gleicher Gewichtung je Land; der Gesamt-MAE gewichtet nach der Anzahl Testzeilen. Aufgeschlüsselt werden nur die Testländer, nicht die Trainingsdaten.

Standardmässig wählt der zeilengewichtete Validierungs-MAE das Modell. Mit `python validate_model.py --selection-metric country-mae --sensitivity` haben alle Länder der Validierungsgruppe bei der Modellwahl dasselbe Gewicht, auch wenn sie unterschiedlich viele Jahre abdecken. Trainings-, Validierungs- und Testgruppen bleiben gleich; die Testdaten entscheiden nicht über das Modell. Der JSON-Bericht kennzeichnet die alternative Wahl mit `"selection_metric": "country-mae"`; fehlt das Feld, gilt der bisherige Zeilen-MAE. Die Grafik nennt dieses Wahlkriterium separat vom dargestellten Test-MAE je Zeile. Für die alternative Variante den JSON-Report mit `--selection-metric country-mae` erzeugen und ihn mit demselben Renderer in eine separate SVG-Datei umwandeln.

Im enthaltenen Demo-Sample bleiben alle fünf Aufteilungen identisch, aber die Modellwahl ändert sich in zwei Fällen. Die Pfeile zeigen den Wechsel von Zeilen- zu Ländergewichtung bei der **Validierung**; die gemeldeten Fehler stammen jeweils aus derselben zurückgehaltenen Testgruppe.

| Seed | Gewähltes Modell | Test-MAE je Zeile | Test-MAE je Land |
| --- | --- | ---: | ---: |
| 84 | Baum Tiefe 2 → Baum Tiefe 6 | 54,408 → 52,007 | 50,703 → 46,870 |
| 124 | Baum Tiefe 6 → Linear | 42,856 → 72,309 | 30,117 → 49,858 |

Bei den übrigen drei Aufteilungen bleibt die Wahl gleich. Das Beispiel zeigt, dass die alternative Gewichtung die Modellwahl beeinflussen kann, aber den Testfehler nicht durchgehend senkt.

## Automatisierte Prüfungen

```shell
python -m unittest discover -v
```

Die Tests prüfen fehlende Ländernamen, numerisch ungültige Zeilen und die vollständige, reproduzierbare Trennung der Ländergruppen. Zeilen ohne Ländernamen werden übersprungen. Unterschiede in Gross-/Kleinschreibung, Leerzeichen und Unicode-Darstellung bilden keine zusätzlichen Ländergruppen. Solche Unterschiede ändern auch nicht, welche Länder bei gleicher Startzahl für Training, Validierung und Test ausgewählt werden. Wenn die CSV eine optionale Spalte `iso_code` enthält, prüft das Skript die Zuordnung zwischen dreibuchstabigem Code und normalisiertem Ländernamen. Ein Code mit mehreren Namen oder ein Name mit mehreren Codes stoppt die Validierung, bevor dieselbe Ländergruppe unter zwei Bezeichnungen in getrennten Prüfmengen landen kann. Fehlende Codes und die Platzhalter `NAN`, `UNK` und `XXX` werden ignoriert. Ohne passenden Code müssen unterschiedliche Bezeichnungen weiterhin vorab vereinheitlicht werden.

Bei einer widersprüchlichen Zuordnung von Code und Ländername nennt die
Validierung beide Datensatznummern und die physischen Zeilen, an denen die
Datensätze enden. Bei einem fehlerhaft geschriebenen `iso_code` nennt sie den
Datensatz und seine physische Endzeile. Ein regulärer Code besteht nach der
Unicode-Normalisierung aus drei ASCII-Buchstaben.

Vor dem Einlesen einer vollständigen OWID-Tabelle entferne Sammelzeilen wie Weltregionen, Einkommensgruppen und historische Entitäten. Eigene `OWID_…`-Codes werden nicht als Ländergruppen akzeptiert, ausser dem von OWID dokumentierten `OWID_KOS` für Kosovo; das Skript meldet den betroffenen Datensatz, statt ihn still zu entfernen. Ohne Code kann das Skript Sammelzeilen nicht erkennen. [OWID erklärt die Entitätscodes](https://github.com/owid/skills/blob/main/skills/owid/references/data-api.md#the-code-column).

Für Tabellenexporte mit Semikolon und Dezimalkomma verwende
`python validate_model.py --data export.csv --csv-style semicolon-comma`.
Bei Semikolon und Dezimalpunkt wähle `semicolon-dot`. Zahlen dürfen ein Vorzeichen und einen Exponenten enthalten. Ziffern ausserhalb von `0–9`, Tausendertrennzeichen und Unterstriche gelten als ungültige Eingabe, nicht als Modellwerte. Ohne Option bleibt das
bisherige Format (Komma als Spaltentrenner, Dezimalpunkt). Wähle das Format
passend zur Datei. Zahlen mit Tausendertrennzeichen oder gemischten Dezimalzeichen
werden im Dezimalkomma-Modus als ungültig ausgewiesen und nicht umgedeutet.
[Microsoft erklärt die Excel-Trennzeichen](https://support.microsoft.com/en-us/excel/get-started/import-or-export-text-txt-or-csv-files).

Wenn die CSV eine Spalte `year` enthält, erwartet die Validierung wie bei der [OWID-Quelle](https://github.com/owid/co2-data#the-complete-our-world-in-data-co2-and-greenhouse-gas-emissions-dataset) eine Beobachtung pro Land und Jahr. Ungültige Jahre oder doppelte Land-Jahr-Paare stoppen die Auswertung mit den betroffenen CSV-Datensatznummern statt Zeilen still zu gewichten oder zu löschen. Eine CSV ohne `year` bleibt möglich; dann entfällt diese Prüfung.

Die CI prüft zuerst Tests und Modellvergleich nur mit den kleinen Validierungs-Abhängigkeiten. Die Notebook-Werkzeuge werden erst danach installiert.

## Ursprüngliche Notebook-Grafiken

Diese beiden Grafiken stammen aus der ursprünglichen Auswertung, nicht aus der Prüfung auf bisher unbekannten Ländern.

### Zusammenhang zwischen BIP und CO₂

![Regressionsdarstellung von BIP und CO₂-Emissionen](plots/gdp_vs_co2_regression.png)

### Modellvorhersagen

![Vergleich von Modellvorhersagen und tatsächlichen Werten](plots/model_predictions.png)

## Methodik

Die ursprünglichen Notebooks verwenden einen zufälligen Zeilen-Split. Das ist für eine erste Schulabgabe verständlich, kann aber Informationen desselben Landes auf Training und Test verteilen. `validate_model.py` verwendet deshalb drei getrennte Mengen:

1. Training auf einer Gruppe von Ländern
2. Modellwahl auf anderen Ländern
3. einmalige Schlussbewertung auf vollständig unbekannten Ländern

Als Modelle werden eine lineare Regression und Entscheidungsbäume mit mehreren Tiefen verglichen. Bewertet wird mit MAE, RMSE und R².
Bei konstanten Zielwerten oder weniger als zwei Testzeilen ist R² nicht definiert. Wenn der Wert ausserhalb des darstellbaren Zahlenbereichs liegt, wird er ebenfalls als nicht verfügbar ausgewiesen. Sehr kleine, aber unterschiedliche Zielwerte werden vor dem Quadrieren skaliert. Der Bericht zeigt dafür «n/a» bzw. `null` im JSON, während MAE und RMSE weiterhin berechnet werden.

## Grenzen

Das mitgelieferte Demo-Sample enthält nur 1'000 alphabetisch ausgewählte Zeilen und damit keine repräsentative Länderstichprobe. Die Resultate sind eine technische Demonstration und keine belastbare globale Emissionsprognose. Für eine wissenschaftliche Auswertung muss das Sample reproduzierbar aus einer festgehaltenen OWID-Version gezogen und zeitlich oder geografisch repräsentativ aufgebaut werden.

`energy_per_capita` stammt aus demselben Berichtsjahr wie der Zielwert. Das Projekt beschreibt daher Zusammenhänge und ist ohne klaren Prognosezeitpunkt noch kein Vorhersagesystem für zukünftige Emissionen.

## Daten und Lizenz

- Quelle: [Our World in Data, `owid/co2-data`](https://github.com/owid/co2-data). Die genaue ursprüngliche OWID-Version des Samples ist nicht dokumentiert. Die heutige OWID-Datenausgabe ist kein Ersatz für das versionierte Sample; OWID weist auf eine Änderung der Energiedefinition hin.
- Datensatz-Lizenz: Die einzelnen Datenfelder können Bedingungen ihrer jeweiligen Originalquellen unterliegen. Für eine Weiterveröffentlichung müssen die Angaben im OWID-Codebook geprüft werden.
- Personenbezogene Daten: keine; die Zeilen beschreiben Länder und Jahre.


## Mein Beitrag

Ich habe die Daten bereinigt, die explorative Analyse dokumentiert, die Modelle verglichen und die strengere Ländergruppen-Validierung ergänzt.

## Code-Lizenz

Für die eigenen Projektinhalte gilt die [Projektlizenz](LICENSE). Nutzung, Bearbeitung, Weitergabe und Verkauf sind auch kommerziell erlaubt. Pro Anbieter, Projekt und Kalenderjahr sind die ersten CHF 10’000 Umsatz aus der Software abgabefrei. Auf den Umsatz darüber gehen 5 % an die Rechteinhaber. Bei CHF 12’000 Umsatz beträgt die Abgabe CHF 100. Bei der Weitergabe müssen die Namensnennung von Andrin Maag (Momik-jpg), die übrigen Urheberhinweise und der Lizenztext erhalten bleiben. Die Nutzung muss dem anwendbaren Recht entsprechen. Die Bereitstellung erfolgt ohne Gewähr und, soweit gesetzlich zulässig, ohne Haftung. Für den Datensatz in `data/` gelten die Bedingungen der jeweiligen Originalquellen.
