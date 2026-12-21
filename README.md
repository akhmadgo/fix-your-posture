# Fix your posture

<p align="center">
  <img src="assets/posture-demo.gif" alt="An orange cat slouches at his desk, gets a 'Sit tall' notification, and sits back up" width="720">
</p>

<p align="center"><a href="assets/posture-demo.mp4">Watch the demo with sound</a> · <em>illustration of how it works</em></p>

Put your phone on a tripod beside your desk. It watches you from the side, tracks your
ear, shoulder and hip with [MediaPipe](https://developers.google.com/mediapipe), and pops a
macOS notification when your head has been forward for about a minute.

- **Private:** everything runs on your Mac, and no video is saved or uploaded.
- **No extra hardware:** your iPhone works as the camera through Continuity Camera. A USB webcam works too.
- **Light:** it analyses about 5 frames a second.

## How it works

1. You sit up straight for a few seconds, and it records your neck angle as your baseline.
2. Each frame, it measures how far your ear sits ahead of your shoulder.
3. If that stays more than 12° past your baseline for a minute, you get a nudge.

## Setup (MacBook + iPhone on a tripod)

1. Put the iPhone on the tripod about 1.5–2 m to your side, at shoulder
   height, landscape, plugged into its charger. Same Apple ID, Wi-Fi and
   Bluetooth on for both devices (that's what Continuity Camera needs).
2. In Terminal:
   ```
   git clone https://github.com/akhmadgo/fix-your-posture.git
   cd fix-your-posture
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   python posture_coach.py --list-cameras
   ```
   The iPhone is usually camera 1 or 2.
3. First run with the preview so you can check the angle:
   ```
   python posture_coach.py --camera 1 --preview
   ```
   Sit up straight for the first 8 seconds; that's your baseline. Press q to quit.
4. After that, run it without `--preview` and it just sits in the background.

macOS will ask for camera access for Terminal the first time, and the first
notification may ask permission too (it shows up as Script Editor).

## Tuning

| Flag | Default | What it does |
|---|---|---|
| `--popup` | off | on each nudge, show a live view that shrinks as you sit up and closes once you're upright |
| `--baseline` | off | use a known upright neck angle and skip calibration; redo it if the camera or chair moves |
| `--calibrate` | 8 | seconds to sit up straight at start to set your baseline |
| `--slack` | 12 | degrees past your baseline that count as slouching |
| `--hold` | 60 | seconds of slouching before a nudge |
| `--cooldown` | 300 | minimum seconds between nudges |
| `--fps` | 5 | frames analysed per second (lower = less CPU) |

## License

MIT
