# JetBot SumoSim (`JetBotSumo-v0`) — World-Space Planning (WSP)

Ein **MuJoCo**-Simulator + **World-Space Planning (WSP)**-Stack für 1v1-Robot-Sumo: unser **JetBot Nano** mit 3D-gedruckter Ramme gegen wechselnde Gegner in einem Nachbau der **echten Arena** (weiße Linie auf glänzendem Laborboden).

Statt instabilem End-to-End-PPO nutzt der Bot eine modulare, echtzeitfähige WSP-Pipeline für den **Jetson Nano (20 Hz, Kamera-only)**:
1. **2-Frame Ego-Encoder (`sumosim/wsp_encoder.py`)** — kompakter 2-Frame CoordConv + Spatial-Softmax CNN (`~135k` Params, 100 % Sim-only trainiert, `128×96` 4:3-Fischaugenbilder), der raum- und pitch-invariant den Vektor zum Arena-Zentrum `(cx_ego, cy_ego)` sowie Gegner-Sichtbarkeit, -Lage und -Ausrichtung schätzt (inkl. TorchScript/ONNX-Export).
2. **Belief-Observer & Online-Adaption (`sumosim/wsp_belief.py`)** — 14D Alpha-Beta-Observer, kreisförmiges **2D-Bayesian-Belief-Grid** (`~130` Arena-Zellen mit negativer Information im 125°-Sichtkegel) sowie 5 orthogonale Online-Residuen-Schätzer (`own_drive`, `own_grip`, `opp_resistance`, `opp_charge`, `opp_steer`).
3. **Grey-Box-Weltmodell (`sumosim/wsp_wm.py`)** — differenzierbare 14D-Physik mit 17 per SysID gefitteten Skalaren, symmetrischem **L4-Rounded-Box-Kontakt** (inkl. Ecken-Drehmoment) und Motor-Latenzpuffer (`~80 ms`).
4. **Pure-NumPy BPTT-Planer (`sumosim/wsp_planner.py`)** — Stage 1: vektorisiertes 5-Knoten-Halton-CEM (ohne handcodierte Makro-Seeds); Stage 2: hand-abgeleitetes **Reverse-Mode BPTT + Two-Loop L-BFGS** mit einheitlicher differenzierbarer **Expected-Free-Energy (EFE)**-Zielfunktion (Grip-adaptiver Edge-CBF, Center-Seeking unter Unsicherheit, Angriff & aktive Suche ohne State-Machine).

Die Werte für Kamera, Antrieb, Verzögerung und Farben sind aus Teleop-Aufnahmen des echten Bots gemessen (siehe [Realismus](#realismus)).

---

## Überblick

| Eigenschaft | Spezifikation |
| --- | --- |
| **Gymnasium-ID** | `JetBotSumo-v0` |
| **Physik-Engine** | MuJoCo (`500 Hz` Physik, `20 Hz` Steuerung) |
| **3D-Modelle (im Repo enthalten)** | `assets/JetBot_Nano.stl` (Chassis) + `assets/jetbot_gruppe_c-Body.stl` (Front-Rampe) |
| **Observation (Input)** | Fischaugen-Kamerabild, 640×480 exakt 5× auf `128×96` (4:3) verkleinert – `Box(0, 255, shape=(96, 128, 3), dtype=uint8)` |
| **Action (Output)** | Motorwerte `[links, rechts]` in `[-1, 1]` (Tastgrad, + = vorwärts), wirken nach 60–110 ms |
| **Arena** | Flach, weiße Linie mit `Ø 1,52 m` innen, `3,5 cm` breit, matt glänzender dunkler Boden, Laborraum mit Zuschauern |
| **Raus** | sobald ein Rad über der Linie ist, d. h. hinter ihrem Außenrand (`--out-rule wheel`; zum Testen `center`, `full`) |
| **Gegner** | JetBot mit/ohne Ramme, schwarzes Gehäuse mit Keil, kleiner schwarzer Bot; Spielstile charge/flank/wait/wiggle/evade; WSP Self-Play; archivierter PPO-v4-Baseline-Loader |
| **Planung & Wahrnehmung** | 17-Param L4-Box-WM + 5 Online-Skalare + 2D-Belief-Grid + Pure-NumPy BPTT L-BFGS (`EFE`) + ~135k-Param 2-Frame Ego-Encoder |

---

## Schnellstart (Setup in 2 Minuten)

### Voraussetzungen
- **Python 3.11 oder 3.12** (bei Verwendung von `uv` wird Python 3.12 automatisch installiert)
- **Linux** (empfohlen, hardwarebeschleunigtes Headless-Rendering über EGL), **macOS** oder **Windows**

### Option A: Mit `uv` (Empfohlen – am schnellsten)

Falls `uv` noch nicht installiert ist:
```bash
# Linux / macOS
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Repository klonen und Abhängigkeiten installieren:
```bash
git clone https://github.com/ProfessorNova/sumosim.git
cd sumosim
uv sync --python 3.12
```

Installation mit den Tests prüfen:
```bash
uv run pytest -v
```

### Option B: Klassisch mit `python` & `pip`

```bash
git clone https://github.com/ProfessorNova/sumosim.git
cd sumosim
python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -e .
pytest -v
```

> **Hinweis zum Rendering (`MUJOCO_GL`):**
> Unter Linux nutzt das Environment standardmäßig `MUJOCO_GL=egl` für schnelles GPU-Headless-Rendering.
> Falls auf einem System ohne EGL (z. B. reiner Server ohne GPU-Treiber) ein OpenGL-Fehler auftritt, einfach `MUJOCO_GL=osmesa` setzen. Unter macOS/Windows `MUJOCO_GL=glfw` verwenden oder die Variable leer lassen.

---

## WSP Workflow: SysID → Encoder-Training → Evaluierung

### 1. Weltmodell-SysID & Gradient-Check
Fittet die 16 Physik-Skalare des L4-Box-Weltmodells gegen MuJoCo-Rollouts (~25 s) und prüft den analytischen Reverse-Mode-BPTT-Gradienten (`rel_L2 < 1e-6`):

```bash
uv run sumosim-sysid --episodes 60 --steps 34 --iters 300 --out runs/wsp/sumo_wm.json
uv run python -m sumosim.wsp_planner --grad-check
```

### 2. Mix-Datensatz generieren & 128×96 Ego-Encoder trainieren
Erzeugt parallel einen 50/50-Mix-Datensatz (Zufallsposen über die gesamte Arena + dynamische Kampf-Rollouts inkl. Motion-Blur & Nahkontakt), trainiert den ~135k-Param Ego-Encoder mit Sim2Real-Augmentierung & horizontaler Flip-Symmetrie, exportiert TorchScript/ONNX und rendert (falls vorhanden) direkt ein Diagnose-Overlay auf echten Aufnahmen (`assets/jetbot-recordings/`):

```bash
uv run sumosim-train \
  --frames 80000 \
  --workers 16 \
  --epochs 35 \
  --out-dir runs/wsp
```

Für ONNX-Export auf Wunsch `pip install -e ".[export]"` (`onnx`, `onnxscript`) installieren; TorchScript (`wsp_encoder.ts`) wird immer automatisch miterzeugt.

### 3. Evaluierung, Diagnose-MP4 & Duell gegen den archivierten PPO-v4-Baseline
```bash
# Kamera-only WSP gegen gemischte Gegner inkl. Diagnose-MP4 (Kamera + 2D-Belief-Heatmap + Trajektorie + Online-Schätzer)
uv run sumosim-eval --mode vision --encoder runs/wsp/wsp_encoder.pt \
  --opponent mixed --episodes 10 --record-video runs/wsp/eval_vision_mixed.mp4

# Direkter Vergleich: Kamera-only WSP gegen das archivierte beste PPO-v4-Modell (Pure-PyTorch-Loader ohne SB3)
uv run sumosim-eval --mode vision --encoder runs/wsp/wsp_encoder.pt \
  --opponent runs/baselines/ppo_v4_final.zip --episodes 20 --record-video runs/wsp/duel_wsp_vs_ppo_v4.mp4

# GT- oder GT-FoV-Benchmark (Planer + Belief ohne Encoder-Fehler) / WSP Self-Play / Live-3D-Viewer
uv run sumosim-eval --mode gt-fov --opponent mixed --episodes 10 --record-video runs/wsp/eval_gtfov.mp4
uv run sumosim-eval --mode vision --encoder runs/wsp/wsp_encoder.pt --opponent self --episodes 5 --human
```

---

## Direkte Nutzung in Python

```python
import gymnasium as gym
import sumosim  # registriert "JetBotSumo-v0"

env = gym.make(
    "JetBotSumo-v0",
    opponent_mode="mixed",      # "stationary" | "random" | "scripted" | "mixed"
    randomize=True,             # Domain-Randomisierung (Bot, Kamera, Raum, Gegner)
    out_rule="wheel",           # wann ein Bot draußen ist
    render_mode="rgb_array",    # oder "human"
)

obs, info = env.reset(seed=42)
# obs: np.ndarray der Form (96, 128, 3), uint8 (Fischaugen-Kamerabild unseres Bots)

for _ in range(300):
    action = env.action_space.sample()  # [links, rechts] Motorwerte in [-1.0, 1.0]
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        print("Ergebnis:", info["outcome"])
        break

env.close()
```

---

## Projektstruktur

```text
sumosim/
├── assets/
│   ├── JetBot_Nano.stl            # Original JetBot-Nano 3D-Modell
│   ├── jetbot_gruppe_c-Body.stl   # 3D-gedruckte Sumo-Frontrampe
│   ├── lab_room_photo.png         # Foto des Labors (Blick nach Süden zu den Fenstern; Arena rechts)
│   ├── room_layout.json           # der eingerichtete Laborraum (aus room.blend, sumosim-room import)
│   └── room.blend                 # Laborraum zum Einrichten in Blender (sumosim-room)
├── sumosim/
│   ├── __init__.py                # Gymnasium-Registrierung ("JetBotSumo-v0")
│   ├── realism.py                 # Gemessene Werte (mit Quelle) und Zufallsbereiche
│   ├── room.py                    # Laborraum als Layout (Wände, Fenster, Möbel, Arena), Blender-Import/-Export
│   ├── blender_room.py            # läuft in Blender: baut die .blend-Datei bzw. liest sie aus
│   ├── scene.py                   # MuJoCo-MJCF-Szene (Arena, Laborraum, Zuschauer, Bots, Ramme)
│   ├── fisheye.py                 # Kamera: Fischauge, Farbschattierung, Belichtung, Unschärfe, Rauschen
│   ├── env.py                     # JetBotSumoEnv (128x96 Fischauge, Motormodell, Randomisierung, Ego-Labels)
│   ├── opponents.py               # Gegner (Stationary, Random, Scripted mit Stilen, Mixed, Pure-PyTorch PPO-v4)
│   ├── wsp_wm.py                  # 14D Grey-Box L4-Box-Weltmodell & SysID-Fitter (sumosim-sysid)
│   ├── wsp_belief.py              # Ego-Lifting, Alpha-Beta-Observer, 2D-Belief-Grid & Online-Schätzer
│   ├── wsp_planner.py             # Halton-CEM + Pure-NumPy Exact Reverse-Mode BPTT L-BFGS (EFE)
│   ├── wsp_encoder.py             # ~135k-Param CoordConv+SpatialSoftmax Ego-Encoder, Trainer & Export (sumosim-train)
│   ├── calibrate.py               # Messung am echten Bot aus Teleop-Aufnahmen, Replay-Vergleich
│   └── evaluate.py                # WSP-Evaluierung, PPO-v4-Duell & Diagnose-MP4 (sumosim-eval)
├── tests/
│   └── test_sumosim.py            # Pytest-Suite (Physik, Kamera, WM-SysID, BPTT grad-check, Belief, Encoder)
├── pyproject.toml                 # Projekt- & Abhängigkeitskonfiguration
└── README.md
```

### Eigenes STL-Modell verwenden
Neue STL-Modelle können direkt über CLI-Parameter getestet werden, ohne Code zu ändern:
```bash
uv run sumosim-train --stl-path path/to/bot.stl --ramp-stl-path path/to/ramp.stl
```

---

## Realismus

Alles, was die Simulation aus der Wirklichkeit übernimmt, steht mit Quelle in `sumosim/realism.py`.
Gemessen wurde an drei Teleop-Aufnahmen in der Final-Arena (16.12.2026, aus `~/workspace/jetbot/recordings`).

| Was | Wert | Herkunft |
| --- | --- | --- |
| Arena | Ø 1,52 m bis zur Innenkante, Linie 3,5 cm; raus, sobald ein Rad über der Linie ist | Team |
| Ramme | schwarz, 150 g, Form aus `jetbot_gruppe_c-Body.stl`, ragt 5,5 cm vor die Linse; ganzer Bot ca. 0,85 kg | Team / STL |
| Kamera | Fischauge f ≈ 300 px bei 640×480 (≈125° horizontal, ≈160° diagonal), k1 ≈ −0,03, 5–9° nach unten geneigt | Selbstkalibrierung aus Drehungen |
| Farben | Mitte neutral, Rand magenta (R/G 0,93 → 1,37, B/G 1,03 → 1,22) | Mittelwert aus 3643 Bildern |
| Verzögerung | 55–60 ms Befehl am Motortreiber → Bild, dazu Inferenz auf dem Jetson: 60–110 ms | Modellfit, R² 0,88 |
| Antrieb | 2,95 rad/s Raddrehzahl pro Volt (Tastgrad × Akku), Zeitkonstante ~30 ms, keine Anlaufschwelle | Modellfit + Replay |
| Akku | 3S Li-Ion, voll 12,6 V; die Aufnahmen liefen bei 8,3–8,7 V | INA219 |

**Replay-Test:** `calibrate replay` fährt den simulierten Bot mit den aufgezeichneten Motorbefehlen. Seine Drehgeschwindigkeit korreliert mit 0,87–0,94 mit der aus dem Video gemessenen.

**Zufallsvariation pro Episode** (Generalisierung): Akku 9,6–12,6 V, Motordrehzahl 2,2–3,6 rad/s pro Volt (zusammen 0,7–1,5 m/s Höchstgeschwindigkeit), Drehmoment/Anlaufzeit, Motor links/rechts ±8 %, Masse unser Bot 0,65–1,1 kg und Gegner 0,45–2,2 kg (inkl. höherer oberer Radreibung bis 1,8 und Motordämpfung bis 0,045), Schwerpunkt ±1,2 cm, Radreibung 0,45–1,1, Verzögerung 60–110 ms, Kamera (Brennweite, Verzeichnung, Neigung 1–14°, Rollwinkel, Bildmitte, Höhe), Bildlook (Belichtung, Farbschattierung, Streulicht, Schwarzwert, Weißabgleich, Rauschen, Unschärfe, Bewegungsunschärfe), Raum (Lage, Farben, schwache Spiegelung des Bodens, Licht), Licht von draußen (siehe unten), 2–10 Zuschauer, Kabel, Klebestreifen, zweite Arena, weitere weiße Bodenmarkierungen außerhalb der Arena (bis zu 6: Linien, gestrichelt, parallel, Bögen, Kreise, Rechtecke, Zickzack; Form, Größe, Strichbreite und Lage jede Episode neu, gleiche Helligkeit wie der eigene Ring, damit die Policy nur ihren Ring beachtet; Kabel, Klebestreifen, Markierungen und zweite Arena liegen immer vollständig mindestens 12 cm außerhalb der eigenen Linie), die roten Kreuze (pro Episode zufällige Lage, Drehung und Sichtbarkeit in der Arena), Gegnertyp und -farbe.

**Kamerafarben** (gemessen an den 84×84-Bildern der Aufnahmen, `sumosim.domain_gap`): zum Rand hin magenta (fehlende Linsenschattierungs-Korrektur, `SHADING_*`), zusätzlich additives Streulicht, das dunkle Flächen am Rand stärker färbt als helle (`FLARE_*`), ein blauer Schwarzwert (dunkelste Pixel um (3, 12, 31), `BLACK_OFFSET_RGB`) und ein leichter Weißabgleich Richtung Magenta. Der JetBot ist nur unten grün (gedämpftes Gelbgrün wie in den Aufnahmen), Platine, Kühlkörper und Kameraplatte oben sind schwarz; das STL wird dafür beim Bauen geteilt (Cache in `~/.cache/sumosim`). Die Kollisionsboxen umschließen das sichtbare Modell samt Kamera, damit nichts in die Linse oder durch den Roboter ragt.

### Am echten Bot messen
Aufnahmen werden als Ordner, als Name im Aufnahme-Ordner oder als `arena` (die drei Arena-Aufnahmen vom 16.12.) angegeben.
Der Aufnahme-Ordner ist `$SUMOSIM_RECORDINGS`, sonst `~/workspace/jetbot/recordings`.
```bash
export SUMOSIM_RECORDINGS=/pfad/zu/jetbot-recordings   # nur nötig, wenn die Aufnahmen woanders liegen
uv run python -m sumosim.calibrate turn   arena            # Totzeit, Verzögerung, Lenkverstärkung
uv run python -m sumosim.calibrate spins  <aufnahme> ...   # volle Umdrehungen finden -> Pixel pro 360°
uv run python -m sumosim.calibrate lens   arena            # Brennweite, Verzeichnung, Neigung
uv run python -m sumosim.calibrate colors arena            # Boden-/Linienfarbe, Farbschattierung
uv run python -m sumosim.calibrate replay arena            # Sim mit den aufgezeichneten Befehlen fahren
```
Die neuen Werte in `sumosim/realism.py` eintragen.

### Wie weit ist das Sim-Bild vom echten weg?
```bash
uv run python -m sumosim.domain_gap arena --out runs/domain_gap
```
Vergleicht die 84×84-Bilder, die die Policy sieht: alle echten Frames gegen Sim-Frames aus Teleop-ähnlichen Fahrten
(einmal wie im Training, einmal ohne unsere Ramme). Ergebnis in `runs/domain_gap/`: Kennzahlen (Helligkeit,
Überbelichtung, Rauschen, Farbe pro Bildzeile) und Klassifikatoren „Sim oder echt?“ (je eine Aufnahme zum Testen
zurückgehalten), auf dem ganzen Bild und auf Teilen davon. Trefferquote 0,5 = nicht zu unterscheiden, 1,0 = trivial.
Welche Bildteile die Sim noch verraten, zeigen die Varianten und die Saliency-Bilder. Nach jeder Änderung an Szene oder
Kamera erneut laufen lassen (vorher `runs/domain_gap/frames.npz` löschen, sonst werden die alten Sim-Bilder genommen).

**Kalibrierfahrt** (mit voll geladenem Akku, Ramme montiert): Bot allein in die Arena-Mitte, langsam je 2–3 volle Umdrehungen links- und rechtsherum, dann einige Male langsam von der Mitte bis zur Linie.

**Raum und Licht von draußen**: Der Raum ist nach dem echten Labor eingerichtet (`assets/room.blend`): die lange Südwand mit zwei Fensterreihen, Heizkörpern, Außenjalousien und vier bodenlangen blauen Vorhängen; zwei Tischreihen mit Monitoren und Bürostühlen, Werkbänke mit Geräten, Schränke und Lichtbänder an der Decke. Die Arena steht dort, wo das Raum-Layout sie hat (± `arena_jitter`); der Raum wird pro Episode beliebig um sie gedreht. Pro Episode zufällig:
- **draußen**: Nacht (35 %), bewölkter Tag (30 %) oder Sonne (35 %)
- **Sonnenstand**: Mittagshöhe 15–62° (Dezember bis Juni, ~48,5° N), Tageszeit zufällig; von innen gesehen wandert die Sonne von links (Osten) nach rechts (Westen). Die Sonne wirft echte Schatten: Lichtflecken durch die Fenster, Schatten von Möbeln, Leuten und Bots. Sie ist 4–12-mal so hell wie die Deckenlampen, die Flecken brennen also oft aus. Jalousien und zugezogene Vorhänge werfen Schatten.
- **Jalousien**: alle unten (30 %), alle oben (30 %) oder jedes Fenster anders (40 %); sie halten auch die Sonne ab
- **Vorhänge**: offen (60 %, wie in den Aufnahmen) oder jeder für sich teilweise bis ganz zugezogen

Ohne Zufall (`--no-randomize`, Tests, `domain_gap`) gilt das Licht der Aufnahmen: Dämmerung, Jalousien unten, Vorhänge offen.

**Raum in Blender einrichten**: Der Raum ist ein Layout (`sumosim/room.py`): Wände, Fenster in der Südwand, Kästen für alles andere und die Lage der Arena. Es liegt als `assets/room_layout.json` vor; fehlt die Datei, gilt `default_layout()`. Zum Bearbeiten:

```bash
uv run sumosim-room export assets/room.blend    # Layout -> Blender-Datei (liegt schon bei)
blender assets/room.blend                       # einrichten, speichern
uv run sumosim-room import assets/room.blend    # -> assets/room_layout.json, ab dann in Sim und Training
```

In Blender ist jedes Möbel ein Quader. Es zählen Lage, Größe (Skalierung im Objektmodus oder Vertices im Edit-Modus), Drehung um die Hochachse und Farbe (Objekt → Viewport Display → Color). Neue Teile: einen Quader duplizieren (Shift+D) und in die passende Collection legen. Andere Formen gehen auch, sie werden zu ihrem umschließenden Quader.
- **Raum**: der Quader „Raum“. Seine Seiten sind die Innenseiten der Wände, die Oberseite ist die Decke. +X ist Süden (die Fensterseite), +Y Osten.
- **Fenster**: Öffnungen in der Südwand, nebeneinander oder übereinander; es zählen nur Lage entlang der Wand, Breite, Brüstungs- und Sturzhöhe. Die Außenjalousien ergänzt die Sim. Kanten, die weniger als 1,5 cm auseinanderliegen, gelten als eine.
- **Vorhänge**: so, wie sie offen (zusammengeschoben) hängen. Zugezogen breitet sich jeder bis zur Mitte zum Nachbarvorhang aus, ganz zugezogen decken alle zusammen das Fensterband.
- **Möbel**, **Schränke** (Farbe variiert stärker), **Geräte** (zufällige Farben), **Lampen** (leuchten, werfen keinen Schatten)
- **Hilfen**: die Scheibe „Arena“ dorthin schieben, wo die Arena wirklich steht; ihre Eigenschaft `Variation_m` (Objekt → Custom Properties) ist, wie weit sie pro Episode wandert.
- **Kreuze**: die roten Klebeband-Kreuze auf dem Arenaboden. Sie hängen an der Arena und wandern mit ihr; es zählen Lage, Drehung um die Hochachse und Armlänge.
- **Lampen**: drei Reihen langer Leuchten, die auf die Fenster zulaufen (`sumosim.room.lamp_rows`).
- **Gruppen** wie die Tischreihen hängen an einem Pfeil-Objekt (Empty) in ihrer Mitte, z. B. `Tischreihe_Ost`, `Tischreihe_Mitte`: Wer dieses verschiebt oder dreht, bewegt die ganze Reihe. Neue Reihen baut `sumosim.room.desk_row` (weiße Tische auf vier Beinen, Monitore, Tastaturen, Bürostühle; einfach oder doppelt, mit Geräteschiene).

Zuschauer, Kabel und Klebestreifen stellt die Sim nur auf freie Bodenfläche im Raum.

### Offen
- Kalibrierfahrt (Kamera mit montierter Ramme, Vorwärtsgeschwindigkeit, voller Akku)
- Gewicht unseres Bots nachwiegen (angenommen 0,85 kg)
- Regeln: Wie lange dauert eine Runde? Wo wird gestartet (die roten Kreuze)?
- Bodenglanz: MuJoCo spiegelt nur scharf, der echte Boden glänzt matt; deshalb nur 0–2 % Spiegelung
- Policy auf dem Jetson: Export (z. B. ONNX/TensorRT) und Laufzeit pro Bild messen
