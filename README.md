# Watershed-basierte Spielfeldlinien-Erkennung — POC für Handball

Dieses Projekt prüft, ob der **stochastische Watershed-Algorithmus** aus dem
Fußball-Paper von Berjón, Cuevas und García (2023) auf Handball-Broadcasts
übertragbar ist, um daraus eine Homographie für die Vogelperspektive
abzuleiten.

**Ergebnis vorweg: nein, nicht in dieser Form.** Die im Paper gemachten
Annahmen (saubere Spielfläche ohne linienähnliche Strukturen) sind im
Handball-Broadcast verletzt — Werbe-Rechtecke direkt auf dem Boden sind
für jeden klassischen Bildverarbeitungs-Algorithmus visuell nicht von
echten Spielfeldlinien unterscheidbar. Der Output reicht nicht für eine
verwertbare Homographie. Details und Empfehlungen in Abschnitt 5 und 6.

Dieses README erklärt den Algorithmus, dokumentiert die Pipeline und
fasst die praktischen Erfahrungen zusammen, damit das Team selbst
einschätzen kann, ob es bei Watershed bleiben oder direkt auf
lernbasierte Verfahren umsteigen will.

Quelle: *Daniel Berjón, Carlos Cuevas, Narciso García — "Soccer line mark
segmentation and classification with stochastic watershed transform",
Signal Processing: Image Communication 118 (2023) 117014.*


## 1. Was macht Watershed überhaupt?

Watershed (deutsch "Wasserscheide") ist ein klassischer Segmentierungs­algorithmus
aus der mathematischen Morphologie. Die Bildhelligkeit wird als
Höhenkarte interpretiert: helle Pixel sind Berge, dunkle Pixel sind Täler.

Beim **Seeded Watershed** setzt man Markierungen ("Seeds") in Täler und
lässt von dort virtuelles Wasser steigen. Dort, wo Wasser aus zwei
verschiedenen Tälern aufeinander­trifft, entsteht eine **Wasserscheide-Linie**.
Diese Linien folgen exakt den lokal hellsten Pixelketten (Bergrücken).

**Pointe für unseren Use-Case:** Spielfeldlinien sind heller als der
Hallenboden. Wenn man rechts und links jeder Linie einen Seed setzt,
entsteht zwischen den beiden Tälern eine Wasserscheide — genau auf der
Linie. Der Watershed segmentiert also "Linie zwischen zwei Regionen"
ohne die Linie als Kante zu suchen.

Vorteil gegenüber Hough/Canny:

- Macht keine Annahmen über Geradlinigkeit (gut für Halbkreise).
- Robust gegen Unterbrechungen durch Spieler.
- Kann mit radialer Verzerrung umgehen.


## 2. Was bedeutet "stochastisch"?

Naive Watershed-Anwendung erzeugt viele falsche Linien zwischen
zufälligen Seed-Paaren. Berjón et al. lösen das so:

1. **Viele Experimente:** N-mal werden zufällig viele Seeds platziert
   und Watershed gelaufen.
2. **Ergebnis-Mittelung:** Pixel, die in *vielen* Experimenten als
   Wasserscheide-Linie auftauchen, sind wahre Linien. Pixel, die nur
   sporadisch erscheinen, sind Rauschen.
3. **Schwellwert:** Wir behalten nur Pixel, die in ≥ 80–90 % der
   Experimente Linie waren.

Das Paper schlägt zusätzlich **Windowed Random Seeds** vor: das Bild
wird in ein Gitter (z. B. 20×30) zerlegt, in jeder Zelle wird genau ein
zufälliger Seed platziert. Damit ist garantiert, dass jede Bildregion
abgedeckt wird, ohne die Anzahl der Seeds explodieren zu lassen.


## 3. Pipeline in diesem Repo

```
Frame (BGR)
  │
  ▼  field_mask.py  (HSV Color Filter + Morphological Closing)
Court-Maske  (Hallenboden ja/nein)
  │
  ▼  inpaint.py  (Werbe-Rechtecke per Inpainting überdecken)
"sauberer" Frame
  │
  ▼  preprocessing.py  (Top-Hat per RGB-Kanal, dann Min)
Lineamps-Helligkeit
  │
  ▼  watershed_lines.py  (Stochastic Watershed)
Binäre Linien-Maske
  │
  ▼  classification.py  (Berjón 5-Schritte: CC → Fit → Merge → Refine)
Liste von Geraden + Ellipsen
  │
  ▼  homography.py / birds_eye.py  (TODO)
Vogelperspektive mit Spielerpositionen
```

### Kernmodule

| Datei | Aufgabe |
|---|---|
| `field_mask.py` | Court-Segmentierung über HSV-Hue-Range. Liefert Court-Maske + optional Roh-Maske vor Closing/CC. |
| `inpaint.py` | Erkennt Werbe-Rechtecke als Löcher in der Court-Maske und füllt sie mit `cv2.inpaint(... TELEA)` auf. |
| `preprocessing.py` | Top-Hat-Transform pro Farbkanal (R, G, B), dann pixelweises Minimum. Verstärkt nur weiße, schmale Strukturen. |
| `watershed_lines.py` | Stochastischer Watershed mit windowed random seeds. |
| `classification.py` | Connected Components, Linien-/Ellipsen-Fit, Merging-Stufen 3–5 aus dem Paper. |
| `field_model.py` | IHF-Maße des Handballfelds (40×20 m), 14 Keypoints, Top-Down-Renderer. |
| `homography.py` / `birds_eye.py` | (Stubs) RANSAC-Homographie und Spielerprojektion. |
| `pipeline.py` | End-to-End-Verkabelung mit Debug-Output je Stufe. |

### Frame-Extraktion aus dem Video

```bash
make info                          # Video-Metadaten
make sample SAMPLE_COUNT=10        # 10 gleichmäßig verteilte Frames
make frames INTERVAL=60            # alle 60 s ein Frame
make frame-at AT=00:18:30          # einzelner Frame an Timestamp
make run                           # Pipeline auf alle Bilder unter input/
```


## 4. Erfahrungen mit der Pipeline

Folgendes wurde anhand eines realen Bundesliga-Frames (TVB Stuttgart vs.
SCM, Schiller-Arena, blauer Hallenboden, gemischte Halogen/LED-Beleuchtung)
durchgearbeitet. Das Spielfeld war gut sichtbar, die Kamera oberhalb der
Mittellinie. Was wir gelernt haben — chronologisch:

### 4.1. Field Mask: das HSV-Auto-Picking ist nicht robust genug

Erste Implementierung pickte automatisch die zwei stärksten Hue-Peaks
des Bildes. Auf Handball-Frames sind das aber Werbebanner (rot) und
Tribüne (grün), nicht der Hallenboden. Ergebnis: Court-Maske komplett
invertiert, gesamte nachfolgende Pipeline arbeitete auf der falschen
Region.

**Fix:** Hue-Range explizit auf blau (`(90, 130)` in OpenCV-HSV)
festlegen. Halle-spezifisch, kein Auto-Picking.

**Lesson:** Auto-Detection von dominanten Farben funktioniert nur bei
"sauberen" Bildern (wie Fußballrasen). Sobald Werbung und Tribüne
flächenmäßig dominieren, braucht es eine manuelle Vorgabe pro Halle/Spiel.

### 4.2. Top-Hat-Output muss VOR Watershed gemaskt werden

Im Paper läuft Watershed nur innerhalb der Spielfeld­maske. Erste
Implementierung wendete die Maske *nach* dem Watershed an — Werbe­schrift,
Tribünenstreben und das Tor-Netz erzeugten dann Watershed-Lines, die
zwar gefiltert wurden, aber das Verhalten des Algorithmus an den
Bildrändern verfälschten.

**Fix:** `tophat[court == 0] = 0` direkt nach dem Top-Hat — so sieht der
Watershed nur Court-Pixel.

### 4.3. Skelettierung + Aspect-Ratio-Filter sind essentiell

Der Watershed produziert dicke "wolkige" Linien. Ohne Skelettierung
werden später bei der Klassifikation klumpige Connected Components als
Geraden gefittet. Mit `skimage.morphology.skeletonize` werden daraus
1-Pixel-breite Kurven, die per PCA sinnvoll klassifizierbar sind.

Zusätzlich filtert ein Aspect-Ratio-Test (Verhältnis der PCA-Stddev
Major/Minor) klumpige Cluster aus Werbeschrift heraus — echte Linien
haben Ratio ≥ 5, klumpige Cluster ~1.

**Achtung:** Halbkreise haben PCA-Ratio von nur ~2.3. Wenn der
Schwellwert zu hoch ist, fallen die 6-m- und 9-m-Bögen raus. Wir landen
bei 2.0 als Kompromiss.

### 4.4. Werbe-Rechtecke auf dem Boden sind der Hauptstörfaktor

**Das ist der kritische Punkt für die Übertragbarkeit auf Handball.**

Im Fußball gibt es keine Werbung *auf* dem Spielfeld. Beim Handball
liegen typischerweise 4–6 große weiße Rechtecke direkt auf dem Boden
("DAIKIN", "Volksbank Stuttgart eG", "DATAGROUP", "WGV", "CITIZEN", …).
Für die Pipeline sehen die exakt aus wie Linienmarkierungen:

- Sie liegen *innerhalb* der Field-Maske.
- Ihre Kanten sind weiß und schmal (Top-Hat-positiv).
- Ihre Ecken erzeugen kurze Bögen.

Wir haben diese Rechtecke per Inpainting unterdrückt: Boards = große
rechteckige Löcher in der HSV-Roh-Maske (Closing/CC werden umgangen).
`cv2.inpaint(... TELEA)` füllt sie mit der umgebenden Boden-Farbe.

**Resultat des Inpaintings im Test:** 2 von 4 Boards werden zuverlässig
inpainted (DAIKIN, Volksbank); 2 bleiben übrig (DATAGROUP, WGV), weil
ihre Rechteckform durch internen Text/Logos zu fragmentiert ist. Eine
Lockerung der Filter (Solidity, min Area) erfasst die fehlenden Boards,
*aber* verursacht Falsch-Inpainting auf Tribüne und Hallenrand.

**Lesson:** Das Erkennen der Boards anhand "rechteckiges Loch in der
Court-Maske" ist robust für klar designte Boards, aber fragil bei
text-lastigen Boards. Eine produktreife Variante würde wahrscheinlich
**halle-spezifische Polygon-Masken** der Werbeflächen voraussetzen
(einmalig pro Stadion definiert).

### 4.5. Berjón-Merging-Stufen helfen — aber nicht magisch

Schritte 3–5 des Papers (Linien-Merging, Ellipsen-Merging, Refinement)
sind im Modul `classification.py` implementiert. Sie reduzieren die
Anzahl der Primitive deutlich, aber bei verrauschtem Input können sie
keine Wunder vollbringen:

| Pipeline-Stand | Geraden / Ellipsen |
|---|---|
| Rohe Klassifikation, ohne Merging | 44 / 11 |
| Mit Merging (Steps 3–5) | 29 / 14 |
| + Inpainting (2 von 4 Boards) | 15 / 6 |

Der gestrichelte 9-m-Bogen wird nicht zuverlässig zu **einer** Ellipse
verschmolzen, weil seine Fragmente einzeln sehr kurz sind und die
Distanz/Winkel-Constraints der Merge-Schritte sie nicht zusammenführen,
ohne gleichzeitig falsche Ellipsen aus Werbe-Resten zu erzeugen. Das
Tuning ist ein Trade-off, kein eindeutiger Gewinn.

### 4.6. Sichtbarkeit der Keypoints

In Broadcast-Frames ist nur ein **Teil** der 14 Spielfeld-Keypoints
sichtbar (typischerweise eine Spielfeldhälfte plus Mittellinie). Der
Homographie-Schritt muss damit umgehen können — `cv2.findHomography`
mit RANSAC braucht *mindestens 4* Korrespondenzen und filtert Outlier
selbst, ist also für Teilsichtbarkeit gut geeignet. Wichtig: Beim
Keypoint-Matching nicht alle Modell-Punkte erzwingen, sondern nur die
überhaupt auffindbaren Korrespondenzen prüfen.


## 5. Was funktioniert, was nicht — *ehrlich*

### Was die Pipeline tatsächlich liefert

Auf einem realen Bundesliga-Frame mit gutem Spielfeld-Überblick werden
am Ende **15 Geraden und 6 Ellipsen** detektiert. Beim Blick auf das
Klassifikations-Overlay (`output/.../05_classification.png`):

- **Keine** der 6 detektierten Ellipsen sitzt auf einem echten 6-m- oder
  9-m-Bogen. Eine davon spannt die halbe Bildbreite und entspricht
  keiner realen Struktur, andere sitzen über Werbeboards.
- Die echten Bögen (rechte Seite des Bildes) sind höchstens als kurze
  grüne Fragmente zu erahnen, *nicht* als zusammen­hängende Primitive.
- Die meisten Geraden liegen *nicht* auf Spielfeldlinien — sie
  entstehen aus Watershed-Ridges an Werbeboard-Kanten, an
  Spieler-Übergängen und in verrauschten Bodenpartien.
- Mittellinie, Seitenlinien, Torauslinien sind nicht zuverlässig als
  einzelne, klare Geraden vorhanden.

**Damit ist der Output für die nachgelagerte Homographie nicht
verwertbar:** ohne eindeutige Zuordnung "diese erkannte Linie = die
Mittellinie / dieser Bogen = der 9-m-Bogen rechts" gibt es keine
brauchbaren Punkt-Korrespondenzen, und auch RANSAC kann aus einem
nahezu rauschigen Set von 21 Primitiven keine stabile Homographie
herausziehen.

### Was vom Algorithmus selbst tatsächlich gut funktioniert

- **Court-Maske via HSV** (mit explizitem Hue-Range, *ohne* das
  Auto-Picking) — sauber.
- **Top-Hat min(R, G, B)** — verstärkt weiße Strukturen wie versprochen.
- **Stochastic Watershed mit windowed random seeds** — produziert
  prinzipiell die gewünschten Ridges.
- **Skelettierung + PCA-Aspect-Ratio** — ordentliches Filterkriterium
  für klumpige Cluster.

Diese Bausteine arbeiten in ihrer Einzelfunktion *technisch korrekt*.
Das Gesamtergebnis scheitert an Punkt 6.

### Was *nicht* funktioniert hat

- **Auto-Picking des Court-Hue-Range** (siehe 4.1).
- **Inpainting der Werbeboards:** 2 von 4 Boards werden bei robusten
  Filtern erfasst, die anderen 2 (text-/logo-lastig) bleiben stehen
  und sabotieren alle nachfolgenden Stufen.
- **Berjón Merging-Stufen 3–5:** Reduzieren die Primitiv-Anzahl von
  44/11 auf 15/6 — aber qualitativ sind die übrig gebliebenen
  Detektionen *immer noch nicht* die echten Spielfeldlinien.
- **Homographie-Vorbedingung "genug stabile Linien":** nicht erfüllt.


## 6. Ehrliche Einschätzung für das Team

**Kurzfassung: Watershed lohnt sich für Handball-Broadcasts in dieser
Form nicht.** Das Paper liefert auf Fußball zweistellige F1-Werte, weil
sein Input "weiße Linien auf Rasen" prinzipiell sauber ist. Beim
Handball wird der gleiche Algorithmus mit drei strukturellen Problemen
konfrontiert, die er nicht lösen kann:

1. **Werbe-Rechtecke auf dem Boden** sind für Top-Hat ununterscheidbar
   von Linien. Polygon-Masking pro Halle würde das fixen, ist aber
   manueller Pflegeaufwand pro Stadion.
2. **Beleuchtung in Hallen** verfärbt weiße Werbeflächen leicht
   bläulich, sodass Court-Maske und Inpainting fragile Schwellwerte
   brauchen.
3. **Spieler-Verdeckungen** sind beim Handball dichter als beim
   Fußball — Bogenfragmente werden zu klein, um zuverlässig als
   Ellipse zu mergen.

Selbst mit halle-spezifischen Polygon-Masken bleibt das Ergebnis
fragil und braucht permanentes Tuning pro Spielort/Bildmaterial. Der
Testlauf zeigt, dass weder die Linien- noch die Ellipsen-Detektion
qualitativ ausreicht, um eine Homographie zu berechnen.

### Empfehlung

**Nicht weiter in Watershed investieren — auf lernbasierte Verfahren
umsteigen.** Konkret:

- **TVCalib** (Theiner & Ewerth, WACV 2023) oder **PnLCalib** —
  Heatmap-basierte Keypoint-Detection direkt auf den Spielfeld­schnitt­punkten,
  trainiert auf SoccerNet. Mit moderatem Fine-Tuning auf Handball-Daten
  voraussichtlich deutlich robuster.
- **No-Calibration-Approaches** — Self-Supervised Learning auf
  Broadcast-Videos (unterstützt durch Spieler-Tracking als zusätzliches
  Signal).
- **Manuell annotiertes Eichen** pro Kamera-Setup als Fallback, wenn
  pro Halle/Saison nur eine feste Kamera verwendet wird.

### Was dieses POC trotzdem geliefert hat

- Eine **funktionierende Frame-Extraktions-Pipeline** über `make`-Targets,
  unabhängig vom Erkennungsalgorithmus weiternutzbar.
- Ein **modulares Pipeline-Skelett** mit Debug-Output pro Stufe
  (`output/<frame>/00_*` bis `05_*`), das man als Vergleichsbaseline
  oder Visualisierungs-Werkzeug für andere Verfahren behalten kann.
- **Konkrete Erkenntnisse** zu den genauen Failure-Modes (siehe 4.1–4.6),
  die beim Bewerten anderer Verfahren als Sanity-Check dienen.
- Ein **Top-Down-Court-Modell** (`field_model.py`) mit IHF-Maßen und
  benannten Keypoints, das bei jedem nachfolgenden Verfahren wieder­
  verwendet werden kann.

Das negative Ergebnis ist also auch ein Ergebnis: wir wissen jetzt
*konkret*, an welchen Stellen klassische Bildverarbeitung beim Handball
scheitert. Diese Failure-Modes sollten beim Auswählen/Trainieren eines
DL-Verfahrens berücksichtigt werden — insbesondere die Bodenwerbung als
Hauptstörquelle.


## 7. Konfiguration & wichtigste Schrauben

```python
# pipeline.py
PipelineConfig(
    tophat_kernel=19,          # leicht > maximale Linienbreite
    watershed_threshold=0.85,  # 0.8 = mehr Linien, 0.9 = strenger
    watershed_experiments=20,  # > 20 selten lohnenswert
    hue_ranges=[(90, 130)],    # MUSS pro Halle gesetzt werden
    sat_min=70,                # höher → boards werden besser als Löcher erkannt
    crop_top_frac=0.25,        # obere 25 % (Tribüne) ausblenden
    inpaint_ads=True,
)
```


## 8. Verzeichnisstruktur

```
.
├── input/                       # Video + extrahierte Frames
│   ├── test_video.mp4
│   └── frames/                  # via `make sample` o. ä.
├── output/                      # Debug-Bilder pro Frame
│   └── <frame-name>/
│       ├── 00_holes.png         # Roh-Loch-Maske vor Filterung
│       ├── 00_ad_mask.png       # erkannte Werbe-Bereiche
│       ├── 00_inpainted.png     # nach Inpainting
│       ├── 01_field_mask.png    # finale Court-Maske
│       ├── 02_tophat.png        # Top-Hat-Output (gemaskt)
│       ├── 03_line_mask.png     # Watershed-Output
│       ├── 04_field_overlay.png # Court-Mask grün auf Original
│       └── 05_classification.png # erkannte Geraden/Ellipsen
├── src/cv_court_test/           # Pipeline-Module
├── main.py                      # Entry-Point
├── Makefile                     # ffmpeg + Pipeline-Targets
└── pyproject.toml
```


## 9. Quellen & weiterführend

- Berjón, Cuevas, García (2023): das Original-Paper für Fußball.
- Angulo & Jeulin (2007): "Stochastic watershed segmentation" — die
  Grundlage des stochastischen Ansatzes.
- TVCalib (Theiner & Ewerth, WACV 2023) und PnLCalib — moderne
  DL-Alternativen mit Keypoint-Heatmaps.
- OpenCV-Doku zu `cv2.watershed`, `cv2.inpaint`, `cv2.findHomography`.

