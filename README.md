# VanishCam 消失

Vanish from your webcam with an anime hand sign.

<p align="center"><img src="docs/demo.gif" width="640" alt="Vanishing on webcam with three hand signs"></p>

| Do this | What happens |
| --- | --- |
| Two fingers to your forehead | Goku-style teleport: aura, lightning and speed lines |
| Both palms together | Naruto-style substitution: smoke, and a wooden log in your place |
| Hold a peace sign | You dissolve into particles |
| Repeat the same hand sign used to vanish, held steadily | Reappear with that effect's matching animation |\n| Hold one closed fist for 0.5 seconds after disappearing | Reappear with the matching effect animation |

It runs on your own computer with Python, MediaPipe and OpenCV. VanishCam does not save or upload your video.

**Works on:** Windows 10/11 and Mac (tested on Apple silicon). Jump to [Quick Start](#quick-start).

---

## Live Call & Streaming Integration

Use it in calls and streams:

- **Virtual Camera**: Sends video to **OBS Virtual Camera** or **Unity Capture** if one is installed. Then pick that camera in Discord, Zoom, Google Meet or Teams. Not tested on a Mac yet.
- **OBS Studio Window Capture**: Select the clean window `Webcam - Preview` as an OBS source.

---

## Quick Start

### Prerequisites
- Windows 10/11, or a Mac (tested on Apple Silicon)
- Python 3.10, 3.11, or 3.12 (Python 3.11 recommended)
- A connected webcam

### Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/TaxCollector23/VanishCam.git
   cd VanishCam
   ```

2. **Launch with One Click (Windows Batch Launchers)**:
   - **`START_ALL_CAMERAS.bat`**: Universal All-In-One Mode (Recommended).
   - **`START_GOKU.bat`**: Direct launch into Goku Instant Transmission mode.
   - **`START_NARUTO.bat`**: Direct launch into Naruto Substitution mode.
   - **`START_NORMAL.bat`**: Direct launch into Normal Dissolve mode.
   - **`START_OBS.bat`**: Clean preview window for OBS Window Capture.

   *The batch launchers automatically configure a local `.venv-local` virtual environment and install all dependencies on the first run.*

3. **On a Mac**, start it from Terminal:
   ```bash
   ./START_MAC.command
   ```
   - The first run installs everything into `.venv-local`. After that you can also double-click the file in Finder.
   - Click **Allow** when macOS asks for the camera.
   - For one effect only, add a mode: `./START_MAC.command --mode naruto`.
   - The preview window works on its own. Using VanishCam as a camera in calls needs [OBS Studio](https://obsproject.com/download), and that part has not been tested on a Mac yet.

4. **Or run manually with Python**:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Windows
   source .venv/bin/activate       # Mac
   pip install -r requirements.txt
   python local_app/vanish_cam.py --mode all
   ```

---

## How It Works: The 4-Second Calibration

1. When you launch VanishCam, **step out of the camera frame for 4 seconds**.
2. The system computes a median background frame from multiple clean camera samples.
3. The console tells you when the background is saved. On a Mac, the window title also shows the countdown.
4. Step back into view — you're ready.

---

## Controls & Shortcuts

| Key | Action |
| :---: | :--- |
| **`SPACE`** | Recalibrate background (step out of frame for 4s) |
| **`R`** | Reappear manually / reset state |
| **`1`** | Manually trigger Normal Dissolve vanish (or reappear) |
| **`2`** | Manually trigger Naruto Substitution Jutsu (or reappear) |
| **`3`** | Manually trigger Goku Instant Transmission (or reappear) |
| **`C`** | Cycle to next available webcam index (0, 1, 2, ...) |
| **`F`** | Toggle Fullscreen window |
| **`Q` / `ESC`** | Quit application and release camera devices |

Click the preview window first so it receives the keys. On a Mac, keys pressed in the Terminal window work too.

Release and repeat the same sign to return. You can repeat it while the vanish animation is still playing. Hold the new sign steadily for about a quarter second. Joined palms confirm in about 0.12 seconds when both hands track clearly. The app requires a matching pose across consecutive hand-tracking results, and the return animation matches that last effect: the dissolve reverses, Naruto smoke and log reverse, or Goku teleport returns with its aura and speed lines. You can also hold one closed fist steadily for 0.5 seconds as a universal return gesture. Keep the hand in frame; the fist timer resets if it moves, disappears, or a second hand is detected. **`R`** and the number keys remain available. Raised arms or a classifier label alone do not trigger the V-sign effect; visible hand landmarks must form a V.

---

## Command Line Options

```text
python local_app/vanish_cam.py [OPTIONS]

Options:
  --mode {all,normal,naruto,goku}  Effect mode (default: all)
  --camera INT                     Webcam device index (default: 0)
  --width INT                      Capture width (default: 960)
  --height INT                     Capture height (default: 540)
  --fps FLOAT                      Virtual camera max FPS (default: 30.0)
  --gesture-fps FLOAT              Hand/face inference cap (default: 12.0)
  --segmentation-fps FLOAT         Person-mask inference cap (default: 20.0)
  --profile                        Print rolling FPS, mean frame time, and p95 latency
  --no-mirror                      Disable horizontal mirroring
  --no-virtual-camera              Disable virtual camera driver output
  --menu                           Show interactive startup mode selection menu
  --gesture-debug                  Print real-time tracking diagnostics in console
  --self-test                      Verify model assets and audio pipeline offline
```

---

## Technical Architecture

```mermaid
flowchart LR
    A[Webcam Feed] --> B[Selfie Segmenter]
    A --> C[Hand Landmarker]
    A --> D[Face Landmarker]
    B --> E[Universal Tracker]
    C --> E
    D --> E
    E -->|Goku Pose| F[Ki Aura & Anime Speedlines]
    E -->|Joined Hands| G[Smoke Shader & Kawarimi Log]
    E -->|Peace Sign| H[Particle Dissolve Engine]
    F --> I[Compositor]
    G --> I
    H --> I
    I --> J[Virtual Camera Driver]
    I --> K[DirectShow Preview Window]
```

- **Robust Gesture Disambiguation**: Hand geometries are normalized against palm scale and knuckle vector directions to reduce mix-ups between gestures.
- **Stillness Verification**: The peace sign requires a 0.25-second stationary hold to reduce accidental triggers.
- **Procedural FX Engine**: Smoke particles, anime warp lines, and Ki charge auras are rendered procedurally in OpenCV/NumPy.

## Performance

The preview and virtual camera target 30 FPS by default. Hand/face inference runs at up to 12 FPS and person segmentation at up to 20 FPS; the most recent mask is reused between segmentation runs. Tune these rates with `--gesture-fps` and `--segmentation-fps`. Lower rates reduce model work but make gesture recognition less responsive and masks less temporally smooth. The app keeps video processing on-device and adds no model dependency.

MediaPipe's Python Tasks base options currently document GPU support as Ubuntu-only, so this Mac path keeps the CPU delegate. Apple Silicon performance and 30 FPS stability still need a live camera run on the target Mac. See [MediaPipe BaseOptions](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/python/core/base_options.py).

Measure a live run with `./START_MAC.command --profile`; leave the camera pointed at a steady scene for several seconds and compare the reported FPS and p95 latency before and after changing either inference cap.

## Distribution

VanishCam is a local macOS desktop app, not a hosted web service. The current deployment path is a source checkout plus `START_MAC.command`; first launch creates `.venv-local` and installs the Python requirements. For sharing, publish the fork as a GitHub Release source archive and keep the one-click launcher with it. A signed and notarized standalone `.app` is not part of this project yet.

---

## Running Tests

VanishCam includes unit tests covering gesture mathematics, landmark invariants, compositing pipelines, and video output loops:

```bash
python -m unittest discover -s local_app -p "test_*.py"
```

To run offline model and asset validation:
```bash
python local_app/vanish_cam.py --self-test
```

---

## Building a Standalone Windows Executable

To compile a self-contained `.exe` without requiring Python on the target machine:

```cmd
cd local_app
BUILD_WINDOWS.bat
```

The resulting executable will be generated at `local_app\dist\VanishCam.exe`.

---

## License

Distributed under the MIT License. See [LICENSE](LICENSE) for details.

---

<p align="center">
  Built with ❤️ by <a href="https://github.com/tanmayybuilds">Tanmay</a>
</p>

