# JetBot SumoSim (`JetBotSumo-v0`)

Ein **Gymnasium**- & **MuJoCo**-Environment für 1v1-Robot-Sumo: unser **JetBot Nano** mit 3D-gedruckter Ramme gegen wechselnde Gegner, in einem Nachbau der **echten Arena** (weiße Linie auf glänzendem Laborboden). Input ist das Bild der **Fischaugen-Kamera** des Bots, so wie die echte Kamera es liefert, Output sind die **Motorwerte** wie auf dem echten Bot. Trainiert wird mit **rekurrentem PPO (CNN + LSTM)**, damit der Bot sich merkt, wo der Gegner ist, auch wenn er ihn gerade nicht sieht.

Die Werte für Kamera, Antrieb, Verzögerung und Farben sind aus Teleop-Aufnahmen des echten Bots gemessen (siehe [Realismus](#realismus)).

---

## Überblick

| Eigenschaft | Spezifikation |
| --- | --- |
| **Gymnasium-ID** | `JetBotSumo-v0` |
| **Physik-Engine** | MuJoCo (`500 Hz` Physik, `20 Hz` Steuerung) |
| **3D-Modelle (im Repo enthalten)** | `assets/JetBot_Nano.stl` (Chassis) + `assets/jetbot_gruppe_c-Body.stl` (Front-Rampe) |
| **Observation (Input)** | Fischaugen-Kamerabild, echtes 640×480-Bild auf 84×84 verkleinert – `Box(0, 255, shape=(84, 84, 3), dtype=uint8)` |
| **Action (Output)** | Motorwerte `[links, rechts]` in `[-1, 1]` (Tastgrad, + = vorwärts), wie `robot_server.py` sie annimmt; wirken nach 60–110 ms (Policy läuft auf dem Jetson) |
| **Arena** | Flach, weiße Linie mit `Ø 1,52 m` innen, `3,5 cm` breit, matt glänzender dunkler Boden, Laborraum mit Zuschauern |
| **Raus** | sobald ein Rad über der Linie ist, d. h. hinter ihrem Außenrand (`--out-rule wheel`; zum Testen `center`, `full`) |
| **Gegner** | JetBot mit/ohne Ramme, schwarzes Gehäuse mit Keil, kleiner schwarzer Bot; Spielstile charge/flank/wait/wiggle/evade; Self-Play |
| **RL-Algorithmus** | sb3-contrib `RecurrentPPO` (`CnnLstmPolicy`); alternativ `PPO` + `VecFrameStack` (`--algo ppo`) |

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

## Training

### 1. Empfohlen: Win-Rate-Curriculum → Vision Self-Play (LSTM)
Der Agent durchläuft automatisch vier Stufen und steigt erst auf, wenn er die aktuelle Stufe beherrscht:
- **Stage 0**: Stehender Gegner (`stationary`, Aufstieg ab 65 % Win-Rate)
- **Stage 1**: Gemischte Scripted-Gegner (`mixed`, `strength=0.5`: jede Episode ein anderer Stil, andere Reaktionszeit, anderes Tempo; Aufstieg ab 60 %)
- **Stage 2**: Gemischte Scripted-Gegner (`strength=0.9`, Aufstieg ab 55 %)
- **Stage 3**: **Vision Self-Play** (frühere eigene Versionen als Gegner, 30 % gemischte Scripted-Gegner gegen das Vergessen)

```bash
uv run sumosim-train \
  --mode curriculum \
  --total-timesteps 2000000 \
  --n-envs 8 \
  --save-dir runs/sumo_lstm
```

Ohne GPU schafft ein Laptop rund 150 Schritte/s (8 Umgebungen, CPU-Update), 2 Mio. Schritte dauern dann einige Stunden. Mit `Ctrl+C` lässt sich jederzeit sauber abbrechen; das Modell wird trotzdem als `jetbot_sumo_lstm_final.zip` gespeichert.

### 2. Weitere Trainingsmodi

```bash
# Direkt gegen die gemischten Scripted-Gegner trainieren
uv run sumosim-train --mode mixed --total-timesteps 500000 --n-envs 8 --save-dir runs/sumo_mixed

# Bestehendes Modell im Self-Play weitertrainieren
uv run sumosim-train --resume runs/sumo_lstm/jetbot_sumo_lstm_final.zip --mode self_play --total-timesteps 500000 --n-envs 8 --save-dir runs/sumo_selfplay

# Altes Verfahren: PPO ohne Gedächtnis mit 4 gestapelten Bildern
uv run sumosim-train --algo ppo --mode curriculum --total-timesteps 500000 --n-envs 8 --save-dir runs/sumo_ppo

# Andere Raus-Regel / ohne Zufallsvariation (zum Debuggen)
uv run sumosim-train --out-rule center --no-randomize --total-timesteps 100000 --save-dir runs/debug
```

### 3. Live-Metriken in TensorBoard verfolgen

```bash
uv run tensorboard --logdir runs
```
Danach im Browser **`http://localhost:6006`** öffnen. Wichtige Metriken:
- `sumo/win_rate`, `sumo/loss_rate`, `sumo/contact_rate`, `sumo/curriculum_stage`
- `rollout/ep_rew_mean`, `rollout/ep_len_mean`, `time/fps`

---

## Evaluierung, 3D-Viewer & Videoaufnahme

### Live im interaktiven 3D-MuJoCo-Fenster anschauen
```bash
uv run sumosim-eval runs/sumo_lstm/jetbot_sumo_lstm_final.zip \
  --opponent mixed \
  --episodes 5 \
  --deterministic \
  --human
```

### MP4-Video aufnehmen (Arena + beide Live-Kamerabilder als Bild-im-Bild)
```bash
# Gegen gemischte Scripted-Gegner
uv run sumosim-eval runs/sumo_lstm/jetbot_sumo_lstm_final.zip \
  --opponent mixed \
  --episodes 10 \
  --deterministic \
  --record-video runs/eval_mixed.mp4

# Modell gegen sich selbst (beide Bots nutzen nur ihr eigenes Kamerabild)
uv run sumosim-eval runs/sumo_lstm/jetbot_sumo_lstm_final.zip \
  --opponent self \
  --episodes 5 \
  --record-video runs/eval_self_play.mp4

# Nominaler Bot und Raum statt zufälliger (z. B. zum Vergleich mit echten Videos)
uv run sumosim-eval runs/sumo_lstm/jetbot_sumo_lstm_final.zip --no-randomize --episodes 5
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
# obs: np.ndarray der Form (84, 84, 3), uint8 (Fischaugen-Kamerabild unseres Bots)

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
│   └── jetbot_gruppe_c-Body.stl   # 3D-gedruckte Sumo-Frontrampe
├── sumosim/
│   ├── __init__.py                # Gymnasium-Registrierung ("JetBotSumo-v0")
│   ├── realism.py                 # Gemessene Werte (mit Quelle) und Zufallsbereiche
│   ├── scene.py                   # MuJoCo-MJCF-Szene (Arena, Laborraum, Zuschauer, Bots, Ramme)
│   ├── fisheye.py                 # Kamera: Fischauge, Farbschattierung, Belichtung, Unschärfe, Rauschen
│   ├── env.py                     # JetBotSumoEnv (Motormodell, Verzögerung, Randomisierung, Reward)
│   ├── opponents.py               # Gegner (Stationary, Random, Scripted mit Stilen, Mixed, Policy/LSTM)
│   ├── calibrate.py               # Messung am echten Bot aus Teleop-Aufnahmen, Replay-Vergleich
│   ├── train.py                   # Training (RecurrentPPO/PPO, Curriculum & Self-Play)
│   └── evaluate.py                # Evaluierung, 3D-Viewer & MP4-Videoaufnahme
├── tests/
│   └── test_sumosim.py            # Pytest-Suite (Physik, Kamera, Regeln, Gegner, PPO-/LSTM-Smoke-Tests)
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
Gemessen wurde an drei Teleop-Aufnahmen in der Final-Arena (16.12.2026, `~/workspace/jetbot/recordings`).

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

**Zufallsvariation pro Episode** (Generalisierung): Akku 9,6–12,6 V, Motordrehzahl 2,2–3,6 rad/s pro Volt (zusammen 0,7–1,5 m/s Höchstgeschwindigkeit), Drehmoment/Anlaufzeit, Motor links/rechts ±8 %, Masse unser Bot 0,65–1,1 kg und Gegner 0,45–1,4 kg, Schwerpunkt ±1,2 cm, Radreibung 0,45–1,1, Verzögerung 60–110 ms, Kamera (Brennweite, Verzeichnung, Neigung 3–11°, Rollwinkel, Bildmitte, Höhe), Bildlook (Belichtung, Farbschattierung, Weißabgleich, Rauschen, Unschärfe, Bewegungsunschärfe), Raum (Lage, Farben, schwache Spiegelung des Bodens, Licht), 2–10 Zuschauer, Kabel, Klebestreifen, zweite Arena, rote Kreuze, Gegnertyp und -farbe.

### Am echten Bot messen
```bash
R=~/workspace/jetbot/recordings
uv run python -m sumosim.calibrate turn   $R/<aufnahme> ...   # Totzeit, Verzögerung, Lenkverstärkung
uv run python -m sumosim.calibrate spins  $R/<aufnahme> ...   # volle Umdrehungen finden -> Pixel pro 360°
uv run python -m sumosim.calibrate lens   $R/<aufnahme> ...   # Brennweite, Verzeichnung, Neigung
uv run python -m sumosim.calibrate colors $R/<aufnahme> ...   # Boden-/Linienfarbe, Farbschattierung
uv run python -m sumosim.calibrate replay $R/<aufnahme> ...   # Sim mit den aufgezeichneten Befehlen fahren
```
Die neuen Werte in `sumosim/realism.py` eintragen.

**Kalibrierfahrt** (mit voll geladenem Akku, Ramme montiert): Bot allein in die Arena-Mitte, langsam je 2–3 volle Umdrehungen links- und rechtsherum, dann einige Male langsam von der Mitte bis zur Linie.

### Offen
- Kalibrierfahrt (Kamera mit montierter Ramme, Vorwärtsgeschwindigkeit, voller Akku)
- Gewicht unseres Bots nachwiegen (angenommen 0,85 kg)
- Regeln: Wie lange dauert eine Runde? Wo wird gestartet (die roten Kreuze)?
- Bodenglanz: MuJoCo spiegelt nur scharf, der echte Boden glänzt matt; deshalb nur 0–2 % Spiegelung
- Policy auf dem Jetson: Export (z. B. ONNX/TensorRT) und Laufzeit pro Bild messen
