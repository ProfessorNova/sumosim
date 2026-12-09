# JetBot SumoSim (`JetBotSumo-v0`)

Ein **Gymnasium**- & **MuJoCo**-Environment für 1v1-Robot-Sumo zwischen zwei **JetBot-Nano**-Robotern (inkl. 3D-gedruckter Sumo-Rampe) mit **On-Board-Kamerabildern** als Input, **Radgeschwindigkeiten** als Output und komplett fertiger **PPO-Trainingspipeline** (inkl. Win-Rate-Curriculum & Vision-Self-Play).

---

## Überblick

| Eigenschaft | Spezifikation |
| --- | --- |
| **Gymnasium-ID** | `JetBotSumo-v0` |
| **Physik-Engine** | MuJoCo (`500 Hz` Physik, `20 Hz` Steuerung) |
| **3D-Modelle (im Repo enthalten)** | `assets/JetBot_Nano.stl` (Chassis) + `assets/jetbot_gruppe_c-Body.stl` (Front-Rampe) |
| **Observation (Input)** | RGB-Kamerabild der Frontkamera – `Box(0, 255, shape=(84, 84, 3), dtype=uint8)` |
| **Action (Output)** | Normierte Radgeschwindigkeiten `[v_left, v_right]` – `Box(-1.0, 1.0, shape=(2,), dtype=float32)` (`±18 rad/s`) |
| **Arena (Dohyo)** | Erhöhter schwarzer Ring (`Ø 1,10 m`), weiße Außenlinie (*Tawara*), *Shikiri-sen*-Startlinien |
| **RL-Algorithmus** | Stable-Baselines3 `PPO` (`CnnPolicy`) + `VecFrameStack` (4 Frames) |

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

## Training mit PPO

### 1. Empfohlen: Win-Rate-Curriculum → Vision Self-Play
Der Agent durchläuft automatisch vier Stufen und steigt erst auf, wenn er die aktuelle Stufe beherrscht:
- **Stage 0**: Stehender Gegner (`stationary`, Aufstieg ab 65 % Win-Rate)
- **Stage 1**: Leichter Scripted-Gegner (`strength=0.45`, Aufstieg ab 60 % Win-Rate)
- **Stage 2**: Starker Scripted-Gegner (`strength=0.85`, Aufstieg ab 55 % Win-Rate)
- **Stage 3**: **Vision Self-Play** (periodische PPO-Snapshots als Gegner – beide Bots sehen ausschließlich ihr eigenes Kamerabild)

```bash
uv run sumosim-train \
  --mode curriculum \
  --total-timesteps 300000 \
  --n-envs 4 \
  --save-dir runs/ppo_sumo
```

*(Für einen schnellen 5-Minuten-Test einfach `--total-timesteps 100000` verwenden. Mit `Ctrl+C` lässt sich jederzeit sauber abbrechen – das Modell wird trotzdem als `jetbot_sumo_ppo_final.zip` gespeichert.)*

### 2. Weitere Trainingsmodi

```bash
# Direkt gegen den Scripted-Gegner trainieren
uv run sumosim-train --mode scripted --total-timesteps 200000 --n-envs 4 --save-dir runs/ppo_scripted

# Bestehendes Modell im Self-Play weitertrainieren
uv run sumosim-train --resume runs/ppo_sumo/jetbot_sumo_ppo_final.zip --mode self_play --total-timesteps 200000 --n-envs 4 --save-dir runs/ppo_selfplay

# Ohne Front-Rampe trainieren
uv run sumosim-train --no-ramp --mode curriculum --total-timesteps 200000 --n-envs 4 --save-dir runs/ppo_noramp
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
uv run sumosim-eval runs/ppo_sumo/jetbot_sumo_ppo_final.zip \
  --opponent scripted \
  --episodes 5 \
  --deterministic \
  --human
```

### MP4-Video aufnehmen (Arena + beide Live-Kamerabilder als Bild-im-Bild)
```bash
# Gegen Scripted-Gegner
uv run sumosim-eval runs/ppo_sumo/jetbot_sumo_ppo_final.zip \
  --opponent scripted \
  --episodes 10 \
  --deterministic \
  --record-video runs/eval_scripted.mp4

# PPO vs. PPO (beide Bots nutzen nur ihr eigenes Kamerabild)
uv run sumosim-eval runs/ppo_sumo/jetbot_sumo_ppo_final.zip \
  --opponent self \
  --episodes 5 \
  --record-video runs/eval_self_play.mp4

# Asymmetrischer Vergleich: Eigener Bot mit Rampe vs. Gegner ohne Rampe
uv run sumosim-eval runs/ppo_sumo/jetbot_sumo_ppo_final.zip \
  --no-opponent-ramp \
  --opponent scripted \
  --episodes 5 \
  --deterministic \
  --record-video runs/eval_vs_noramp.mp4
```

---

## Direkte Nutzung in Python

```python
import gymnasium as gym
import sumosim  # registriert "JetBotSumo-v0"

env = gym.make(
    "JetBotSumo-v0",
    opponent_mode="scripted",   # "stationary" | "random" | "scripted"
    bot_a_ramp=True,            # Front-Rampe für Bot A
    bot_b_ramp=True,            # Front-Rampe für Bot B
    render_mode="rgb_array",    # oder "human"
)

obs, info = env.reset(seed=42)
# obs: np.ndarray der Form (84, 84, 3), uint8 (RGB-Kamerabild von Bot A)

for _ in range(300):
    action = env.action_space.sample()  # [v_left, v_right] in [-1.0, 1.0]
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
│   ├── scene.py                   # MuJoCo-MJCF-Szene (Dohyo, JetBots, Räder, Rampe, Kameras)
│   ├── env.py                     # JetBotSumoEnv (Gymnasium-API, Reward, Ring-Out, PiP-Render)
│   ├── opponents.py               # Gegner-Controller (Stationary, Random, Scripted, PPO-Policy)
│   ├── train.py                   # PPO-Training (CnnPolicy, FrameStack, Curriculum & Self-Play)
│   └── evaluate.py                # Evaluierung, 3D-Viewer & MP4-Videoaufnahme
├── tests/
│   └── test_sumosim.py            # Pytest-Suite (check_env, Physik, Gegner, PPO-Smoke-Test)
├── pyproject.toml                 # Projekt- & Abhängigkeitskonfiguration
└── README.md
```

### Eigenes STL-Modell verwenden
Neue STL-Modelle können direkt über CLI-Parameter getestet werden, ohne Code zu ändern:
```bash
uv run sumosim-train --stl-path path/to/bot.stl --ramp-stl-path path/to/ramp.stl
```
