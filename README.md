# Fix your posture

<p align="center">
  <a href="assets/trailer.mp4"><img src="assets/trailer.gif" alt="A curly-haired man in glasses and a striped sweater talks to Claude Code at his desk, sinks toward the screen, gets a ping, sees himself in a red camera window, and sits back up while his cat watches" width="720"></a>
</p>

<p align="center"><a href="assets/trailer.mp4">Watch the trailer with sound (58 seconds)</a> · <a href="assets/posture-demo.mp4">the cat version</a><br><em>Animations that show how it works, not recordings of the app</em></p>

Put your phone on a tripod beside your desk. It watches you from the side, tracks your
ear, shoulder and hip with [MediaPipe](https://developers.google.com/mediapipe), and pops a
macOS notification when your head has been forward too long. With `--popup`, a live camera
view opens if you're still slouching 10 seconds later, so you can see your posture and watch it turn green as you fix it.

- **Private:** everything runs on your Mac, and no video is saved or uploaded. Posture
  photos are saved only if you turn on `--captures`, and they stay on your Mac.
- **No extra hardware:** your iPhone works as the camera through Continuity Camera. A USB webcam works too.
- **Light:** it analyses about 5 frames a second.

## How it works

1. You sit up straight for a few seconds, and it records your neck angle as your baseline
   (or you set a target with `--baseline`; see [Medical target](#medical-target)).
2. Each frame, it measures how far your ear sits ahead of your shoulder.
3. If that stays past your limit for long enough (a minute by default), you get a nudge.
4. With `--popup`, if you're still slouching 10 seconds after the nudge, a live view opens: red while you slouch, orange as you get close,
   green once you're upright. It stays green for a few seconds so you can see good form,
   then closes.
5. After 45 minutes of sitting it reminds you to take a break.

Shapes that can't be a seated person (an empty chair, you walking past) are ignored, so
there are no ghost dots or false pings, and coming back to your desk starts the slouch
timer fresh.

## Medical target

By default, green means "as upright as you usually sit". If your usual posture already
has your head forward, that's what it learns. Physiotherapists judge posture from the
side with a plumb line: earlobe, the bony point of the shoulder and the hip joint stacked
vertically. In this tool that's a neck angle near 0°. To aim for that instead of your
habit:

```
python posture_coach.py --camera 1 --popup --baseline 3 --slack 7 --hold 10 --cooldown 10 --linger 8
```

Green is up to about 7°, and you're nudged after 10 seconds past 10°. Expect some
muscle soreness for the first days while your neck and upper back adapt; sharp or
worsening pain, numbness or tingling is a reason to see a physiotherapist.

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
| `--popup` | off | if you're still slouching after a nudge, show a live view: a bar shrinks as you sit up, and it closes once you're upright |
| `--escalate` | 10 | seconds between the notification and that live view (0 = both at once) |
| `--linger` | 8 | seconds the popup stays open, showing good form, after you sit up |
| `--baseline` | off | use a known upright neck angle and skip calibration; redo it if the camera or chair moves |
| `--calibrate` | 8 | seconds to sit up straight at start to set your baseline |
| `--slack` | 12 | degrees past your baseline that count as slouching |
| `--hold` | 60 | seconds of slouching before a nudge |
| `--cooldown` | 300 | minimum seconds between nudges |
| `--break-after` | 45 | minutes of sitting before a "Take a break" notification (0 = off) |
| `--break-min` | 2 | minutes out of view that count as a break and reset the clock |
| `--break-repeat` | 10 | minutes between break reminders until you take one |
| `--captures` | off | folder for posture photos: one on each nudge, one when you correct, plus samples |
| `--sample-every` | 15 | minutes between sample photos (with `--captures`; 0 = off) |
| `--trace` | off | log every decision to a CSV, e.g. `"logs/%Y-%m-%d.csv"` for one file per day |
| `--fps` | 5 | frames analysed per second (lower = less CPU) |

## Check it's accurate

```
python check_accuracy.py --camera 1 --baseline 3 --slack 7
```

About 90 seconds, guided in a camera window: frame yourself (ear, shoulder and hip in
view), click the front edge of your desk, then follow six short steps. It reports your
real upright and slouched angles, whether green and slouching match them, how far you
tip your head to see your screen, your elbow and forearm angles against the ideal
ranges, eye and elbow height above the desk, and how much you lean on your chair.
Only numbers are saved, to `accuracy_report.json`.

To test the whole loop live, run the coach with `--trace` and then:

```
python verify_coach.py --trace logs/$(date +%F).csv
```

It walks you through sitting correctly, slouching, correcting, stepping away and coming
back, and scores what the coach did in each (for example, how many seconds after the
slouch the nudge came).

## Track your progress

Run the coach with `--captures captures --trace "logs/%Y-%m-%d.csv"`, then:

```
python report.py
```

One row per day: time at the desk, % of it in good posture, median neck angle, nudges
per hour and seconds to correct. Improving looks like the first going up and the rest
going down. Photos are in `captures/<date>/`, readable only by your Mac account.

## Trailer credits
The trailer is computer-made in Blender. The man, the room and the cat are 3D models, and the report numbers are examples.
- Cat: [3D scan of Dan Dan Cat](https://sketchfab.com/3d-models/6fd942297dc34b6cb12dca4be2710b80) by yiuvince, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with fur, eyes and movement added
- Man: [Microsoft Rocketbox](https://github.com/microsoft/Microsoft-Rocketbox), MIT, with a new face shape, hair, eyes, glasses and sweater pattern added
- Room and light: [Poly Haven](https://polyhaven.com), CC0
- Key sounds: "IBM M2 sound" by Anonimski, Wikimedia Commons, CC0. The music is calculated by a script.

## License

MIT
