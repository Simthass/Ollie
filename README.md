# Ollie

Headphones on. Still connected.

Ollie listens for sounds through your selected Linux microphone. Use the pretrained
YAMNet model or teach Ollie a particular chime with three examples.
Alerts appear in the terminal and, with a running notification daemon, on your desktop.

## Arch Linux setup

From the repository root, with Python 3.11 or newer installed, run

```bash
sudo pacman -S --needed portaudio libnotify
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
ollie --version
```

## Teach Ollie a doorbell

```bash
ollie learn doorbell
ollie list
ollie listen
```

Trigger the bell once immediately after each “Now!” prompt. Each clip lasts two seconds.
Learning the same name again replaces the previous profile after three accepted examples.
Try the sound again while listening. Press Ctrl+C to stop. On Hyprland, run a notification
daemon such as Mako for pop-ups. Check it separately with `notify-send Ollie "Test"`.

If you get too many alerts, try `ollie listen --threshold 0.92`. Lower the default
of 0.85 for more sensitivity. A score is a similarity measure, not a probability.
Ollie can miss sounds or produce false positives. Use it only for convenience.

## Pretrained sound classification

Install the optional CPU runtime in your active virtual environment, then download
the model and class labels once (about 16 MB).

```bash
python -m pip install -e '.[dev,ai]'
ollie model install
ollie model status
ollie model verify
ollie listen --ai
```

### Teach YAMNet a personal sound

After installing the model, choose a short sound that you can repeat clearly.
Make it once after each of the three “Now!” prompts, then try it again while listening.

```bash
ollie learn "Front door" --personal
ollie list --personal
ollie listen --personal --show-scores
```

Press Ctrl+C to stop. To check recorded examples, use three different WAVs for
learning and a fourth one for testing. Keep the target louder than other sounds.

```bash
ollie learn "Front door" --personal --files one.wav two.wav three.wav
ollie classify test.wav --personal
ollie listen --ai --personal --watch Knock --similarity 0.85
```

Ollie saves a normalized 1,024-value YAMNet embedding from the loudest 975 ms
of each example. It rejects quiet or inconsistent examples before replacing a
profile. The model stays unchanged. Profiles live in a separate folder for
each model revision. Original profiles still work with plain `ollie listen`.
Use `ollie forget "Front door" --personal` to delete just the personal profile.
Restart the listener after changing profiles.

- Each window gets the median cosine similarity to the three examples.
  At least two must match to reach the cutoff. Similar sounds can trigger the
  same alert even when they come from different sources.
- File classification reports the highest similarity for each profile.
  Live alerts also use the selected filter mode and a six-second cooldown.
  Try raising `--similarity` from 0.80 if you hear too many false alerts.
- Combine `--ai` and `--personal` to score both in one inference per window.
  Saved rules, `--watch` and `--threshold` apply to built-in labels only.
  `--show-scores` shows up to three results per group. Both groups share
  `--max-alerts`, ranked by raw score even though the scales differ.

### Measure speed and recognition

After model installation, run a local CPU benchmark. Neither command in this
section opens the microphone or sends desktop alerts.

```bash
ollie benchmark
ollie benchmark --windows 50 --json
```

After three warm-up calls Ollie feeds synthetic audio to YAMNet every 240 ms.
The default 20 windows take about five seconds. Median and p95 describe
inference time. The over-budget count shows calls longer than the 240 ms step.
Process CPU time per window includes worker activity between calls. Ollie lets
the runtime worker sleep between windows. Capture, optional denoising, profile
matching and desktop delivery are outside this benchmark.

To evaluate recognition, make a folder for each class of examples.

```bash
mkdir -p ~/ollie-check/{positive,negative}
```

Put new PCM WAVs containing your target in `positive/` and unrelated sounds
such as typing, other chimes and room noise in `negative/`. Use at least one
distinct clip in each folder. Keep learning recordings separate. Use clips
of 2–30 seconds with a little room before and after the sound.

```bash
ollie evaluate Knock ~/ollie-check
ollie evaluate Knock ~/ollie-check --threshold 0.45 --mode strict --denoise
ollie evaluate "Front door" ~/ollie-check --personal --similarity 0.8 --json
```

Each clip starts a fresh listener filter for one target. Ollie uses complete
975 ms windows, advancing 240 ms each time. Balanced and strict need at least
1.215 seconds. Instant needs 0.975 seconds. Any confirmed alert counts once
per clip. Built-in targets use their saved rule unless overridden. Personal
targets default to balanced at 0.80. No preferences are changed.

Review missed filenames and false alerts alongside the scores. Recall is the
share of positive clips detected. Precision is the share of alerted clips
that contained the target (undefined if there are no alerts). F1 balances
precision and recall. The false positive rate is the share of negative clips
that triggered an alert. Accuracy counts all correct decisions. Use separate
recordings to check any cutoff chosen with these results.

### Live AI alerts

By default, `ollie listen --ai` watches for Doorbell, Ding-dong and Knock.
No saved profiles are needed. Stop with Ctrl+C. To try the microphone with your
own voice, run the first example and speak for a few seconds.

```bash
ollie listen --ai --watch Speech --show-scores
ollie listen --ai --watch Doorbell --watch Knock --threshold 0.25
```

- Each `--watch` selects a label or @category. Choices replace the watch list for this run.
  Quote multiword labels. Names are case insensitive.
- `--show-scores` prints the three highest scores across all classes. Only watched
  sounds can trigger alerts. Scores are model outputs, not accuracy percentages.
- The default AI threshold is 0.35. Lower it to detect weaker matches at the cost
  of more false alerts. Ordinary `ollie listen` still uses saved profiles at 0.85.
- Live AI scores a 975 ms window every 240 ms. Up to three eligible sounds
  can trigger together. Each sound keeps its own filter and cooldown.

### Listen for overlapping sounds

```bash
ollie listen --ai --watch Knock --watch Speech --max-alerts 2 --show-scores
```

Ollie ranks confirmed labels by peak score, breaking ties in watch order.
Use `--max-alerts 1` for the previous single-alert behavior. The limit is
1–10 per window. Only reported labels start their cooldown. Each gets a
terminal line. Desktop-enabled labels share one pop-up per window. If the
desktop queue fills, the terminal still shows alerts.

YAMNet scores the mixed audio. One sound can mask another, and different
labels can refer to the same event. The limit controls alerts, not the
number of independent sources the model can identify.

### Reduce steady background noise

```bash
ollie listen --ai --denoise --show-scores
ollie classify clip.wav --top 5
ollie classify clip.wav --top 5 --denoise
```

The optional filter estimates steady noise in each frequency band. It runs
locally on each live window or on the whole WAV for file classification.
It leaves your source file and saved profiles untouched. It can weaken
sustained target sounds and may miss knocks masked by rain or other changing
noise. Compare the same clip with and without the flag before enabling it
for a listening session. No audio history is stored by the filter.

### Filter AI alerts

Existing rules use `balanced` unless you choose another mode. Test a mode
temporarily, or save a different mode for each sound.

```bash
ollie listen --ai --mode strict --show-scores
ollie rules set Knock --mode balanced
ollie rules set Speech --mode strict --cooldown 15
ollie rules list
```

| Mode | When Ollie alerts |
| --- | --- |
| `balanced` | Two adjacent scores support the same sound. One must reach the threshold, both must reach half of it, and their average must reach 80% of it. |
| `strict` | Two consecutive scores both reach the threshold. This may miss brief sounds. |
| `instant` | A single score reaches the threshold. An ongoing sound can alert again after cooldown. |

Balanced and strict modes add one window step (240 ms) for confirmation.
The alert shows the higher of the two scores. Each label stays suppressed until
two consecutive scores fall below half its threshold. After the cooldown also
expires, fresh evidence can trigger a new alert. This stops sustained sounds
from alerting repeatedly. A capture gap clears the evidence and keeps cooldowns.
Alert modes only affect live AI alerts. They leave file scores and custom profiles unchanged.

### Search sounds and save AI alerts

After `ollie model install`, browse the 521 verified labels without opening the
microphone. Ollie groups them into 22 categories. Search is case insensitive.

```bash
ollie sounds --categories
ollie sounds door
ollie sounds --category pets
ollie sounds "bell ringing" --category phones
```

Set a lower score cutoff for knocks, watch pets in the terminal, then enable
desktop notifications for barks. Restart the AI listener to pick up changes.

```bash
ollie rules set Knock --threshold 0.25 --cooldown 10
ollie rules set @pets --no-desktop
ollie rules set Bark --desktop
ollie rules list
ollie listen --ai
```

- `set` adds sounds or updates only the fields supplied. Group edits apply to
  each label in the group. Quote exact names that include spaces or commas.
- Thresholds are above 0 and at most 1. Cooldown is in seconds (0–86400).
  Zero removes the timer. Balanced and strict modes still suppress ongoing sounds.
- `ollie rules remove @pets` removes the group, including Bark. Removing the
  last sound leaves an empty list. Use `ollie rules reset` to delete all saved
  AI settings and restore Doorbell, Ding-dong and Knock.
- `ollie listen --ai --watch @doors --threshold 0.4` temporarily selects the doors
  group and overrides all thresholds for that run. Saved cooldowns and desktop
  preferences still apply to matching labels. A temporary `--mode` also leaves
  saved rules untouched. Unconfigured sounds use defaults.

Settings live in `$XDG_CONFIG_HOME/ollie/rules.json`, normally
`~/.config/ollie/rules.json`. They never modify custom recordings or profiles.

### Classify a file

```bash
ollie classify clip.wav --top 5
```

Use an integer PCM WAV up to 30 seconds long. Ollie accepts mono or stereo,
8/16/24/32-bit samples, and rates from 8 to 192 kHz. For WAVE_FORMAT_EXTENSIBLE
PCM files, use Python 3.12 or newer. Compressed and floating-point WAV files
are unsupported.

Ollie scales samples to their full-scale range, averages stereo channels and uses
SoXR to resample to 16 kHz. Output is bounded to [-1, 1]. Quiet recordings stay
quiet, so background noise isn't boosted to full volume.

File results rank the mean score across frames for each of 521 classes.
Brief sounds may be diluted.

Ollie downloads the [Audio Magic ONNX export](https://huggingface.co/audiomagic/yamnet-onnx/tree/f25b741c2f0bdc6d7e6db24b5fddda23347dbafd)
of [Google YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet)
(Apache 2.0). The export includes the waveform frontend. Ollie checks SHA-256
before installing and loading each asset. Files live under
`$XDG_DATA_HOME/ollie/models/yamnet` (default `~/.local/share/ollie/models/yamnet`).
Run `ollie model install` again to repair missing or damaged files.
`ollie model status` reports file integrity. `ollie model verify` also runs a local
silence test. `ollie model remove` deletes this version's model and labels only.

## Microphone capture and learned profiles

- Prefer 16 kHz mono capture. If unavailable, try the selected microphone's
  native rate in mono or stereo and convert continuously to 16 kHz mono.
- Reset resampling history on dropped input so audio across a gap isn't joined.

Without the optional model, Ollie takes these steps.

- Measure frequency patterns in four intervals after a sound begins.
- Compare a two-second rolling window with three examples every 200 ms.
- Alert when at least two examples match. Repeat alerts for that sound wait six seconds.

The microphone opens only during recording and listening. Ollie keeps raw audio in memory
and writes only feature arrays under `$XDG_DATA_HOME/ollie/profiles` (default
`~/.local/share/ollie/profiles`). Use `ollie forget doorbell` to remove an original profile.
After installation, classification and listening work offline.

## Audio device selection

Ollie uses the system default microphone until you select another input.
Discover the inputs exposed by PortAudio and choose one using its current ID:

```bash
ollie devices list
ollie devices list --json
ollie devices use 2
ollie devices status
ollie devices test --seconds 3
```

Replace 2 with the ID shown for your microphone. The level check opens the
selected microphone for 1–10 seconds and reports normalized RMS, peak and
dropped blocks after conversion to mono 16 kHz. Speak or make a sound during
the check. It saves no audio or history and sends no notifications. Stop any
running listener or service before using the microphone test or recording.

The saved preference identifies the input by its exact PortAudio name and host
API, under `$XDG_CONFIG_HOME/ollie/input.json` (normally
`~/.config/ollie/input.json`). Numeric IDs can change after hardware changes.
If the saved device is missing or multiple inputs match its identity, Ollie
fails with a message and does not silently record another input. Some devices'
names include changeable hardware indices, so reselect them if their names
change. Identically named devices on the same host API cannot be saved.

To override the saved preference for one invocation without changing it:

```bash
ollie listen --ai --device 2
ollie listen --ai --device default
ollie learn "Front door" --personal --device 2
ollie devices test --device 2
```

IDs are temporary; check the list again after plugging in or unplugging a
device. To restore the OS default permanently, run `ollie devices reset`.
Changes take effect the next time the microphone opens. Restart an existing
background listener with `ollie service restart`; the service reads the same
saved preference at startup. If the input disconnects during capture, stop
and restart the foreground listener after reconnecting. The service follows
its existing bounded restart policy. PortAudio may expose virtual inputs
such as `default` or `pulse`; use your desktop's audio controls to select
the physical device routed through those inputs.

## Background listening on Linux

Ollie can run as a systemd **user** service, with the same local recognition
and desktop notifications as the terminal listener. It does not need sudo
or an open terminal. Installation alone never starts the microphone.

From the repository root, activate the virtual environment and install the AI
extra and model if needed.

```bash
source .venv/bin/activate
python -m pip install -e '.[dev,ai]'
ollie model install
ollie service install
ollie service start
ollie service status
ollie service logs
```

Stop the foreground listener before starting the service. Ollie locks microphone
capture so a second Ollie listener or recording cannot capture concurrently.
Stop the service before recording new examples through the microphone.

| Command | Effect |
| --- | --- |
| `ollie service stop` | Release the microphone. |
| `ollie service restart` | Reload saved rules and profiles. |
| `ollie service enable` | Opt in to future graphical-session startup. |
| `ollie service disable` | Remove autostart and stop listening now. |
| `ollie service uninstall` | Disable, stop and remove the managed unit. Keeps models, profiles and rules. |

The unit uses the Python interpreter from your active installation, so reinstall
the service if you move or recreate the virtual environment. By default it
uses the AI listener and saved rules. For personal embeddings alone, choose
`--source personal`. Combine both, optionally with noise reduction:

```bash
ollie service install --source combined --denoise
ollie service restart
```

For the original lightweight profile matcher, choose `--source classic`
(no AI model required). Reinstalling the unit does not start or restart it.
Service preferences are stored in the user unit file under
`$XDG_CONFIG_HOME/systemd/user/ollie.service` (normally
`~/.config/systemd/user/ollie.service`). Start failures are retried at five
second intervals, with a bounded start rate. If the service stops retrying,
fix the problem shown in logs, then run
`systemctl --user reset-failed ollie.service` and start again.

### Desktop startup

The enabled service follows `graphical-session.target`. This works when the
desktop session manages that target (for example Hyprland launched through
UWSM). Check with `systemctl --user is-active graphical-session.target`.
If it stays inactive, use manual start and stop for the current session.
The unit does not enable lingering or install a system-wide service. If you
use a manually launched desktop that does not manage the graphical target,
stop the service before logging out to release the microphone.

Check your default audio input and your notification daemon before starting.
Status can report the process running before microphone initialization has
finished. Logs show the initialization result and detected sound names.
They contain event names and scores, never raw audio. The service uses your
user manager's desktop environment and journal. For live logs, run
`journalctl --user -u ollie.service -f`.

## Sound event history and desktop notification controls

History is off by default. Enable it explicitly to save confirmed listener
events (AI, personal and classic) on your own machine.

```bash
ollie history enable
ollie history
ollie history --sound Knock --source ai --hours 24
ollie history --limit 100 --json > events.json
```

Each event records a timestamp, sound name, source and score. History lists
newest detections first, after the normal alert filters and cooldown. Scores
are model scores or similarities depending on the source. They are not
calibrated probabilities or proof that a sound occurred.

```bash
ollie history status
ollie history disable
ollie history clear
```

Disabling history stops new records and keeps existing records. Clearing
deletes all recorded events from the history database and leaves the
settings unchanged. It does not clear terminal output, systemd journal
entries, exports or backups. If recording remains enabled, new events can
appear after clearing.

Ollie uses SQLite at `$XDG_STATE_HOME/ollie/events.sqlite3` (normally
`~/.local/state/ollie/events.sqlite3`). It creates a user-private file only
when a history or notification preference is changed. No recordings,
waveforms or embeddings are saved in this database. Queries exclude events
older than 30 days. On each recorded batch Ollie removes expired rows and
keeps the newest 10,000 events at most. If listening stops, expired rows
remain on disk until the next recorded batch or an explicit clear.

Mute or unmute all Ollie desktop pop-ups without stopping sound detection:

```bash
ollie notifications mute
ollie notifications status
ollie notifications unmute
```

Both settings apply to future confirmed alerts in a running listener,
including the systemd service. Muting leaves terminal alerts, service logs,
and any enabled history intact. Existing per-sound AI rules still apply
when unmuted. Notifications already displayed by the desktop daemon are
unaffected. A database lock or storage error can skip a history write and
suppress desktop delivery for that batch. The listener continues.

If your service was installed with a custom XDG state directory, reinstall
the unit using the same listener options and restart once to pass that
directory to the service. Standard installations use the same default
state directory.

## Live audio monitoring and diagnostics

Run the real-time microphone meter to inspect input levels before listening.
No model is needed for the meter.

```bash
ollie monitor
ollie monitor --seconds 10
ollie monitor --device 2 --seconds 5
ollie monitor --seconds 5 --json > audio-metrics.jsonl
```

Stop with Ctrl+C. The meter uses the normal microphone selection, capture
lock and mono 16 kHz conversion. Stop another Ollie listener or service
before running it. It processes five 200 ms blocks per second of audio,
without classification, notifications, history writes or saved recordings.

- RMS dBFS measures average signal strength and peak dBFS the loudest sample.
  A value of 0 dBFS is full scale; lower values are quieter. Digital silence
  appears as silence in the terminal and null in JSON.
- Near clipping indicates samples at or above 99% of full scale after
  conversion. Quiet indicates a peak below 0.001 of full scale. These are
  signal warnings, not calibrated sound pressure levels.
- Dropped blocks are excluded from level statistics. A completed meter with
  no usable audio returns an error. Read time includes waiting for audio
  and resampling; it is not end-to-end capture latency.

A bounded invocation requests the specified duration in audio blocks.
Elapsed wall-clock time can differ slightly. JSON output contains one object
per block and one final summary, with exit status 130 if interrupted.

To diagnose the local setup without recording audio:

```bash
ollie doctor
ollie doctor --inference
ollie doctor --device 2 --json > ollie-diagnostics.json
```

The doctor reports the OS and package version, selected input and supported
capture format, AI runtime package, verified model files, saved AI rules,
notification prerequisites, user service state and history/mute settings.
The optional inference check runs YAMNet on synthetic silence and reports
the result and inference time. It never downloads a model. No service or
preference is changed, and no notification is delivered.

Warnings describe optional or unverified capabilities. An absent optional
AI model or inactive optional service is a warning; invalid configuration,
unavailable audio input, corrupt model or failed service is a failure. The
command exits with status 1 when any check fails. Device capability and
notification prerequisite checks do not prove real capture or delivery.
Reports may include device names and local error paths; review them before
sharing.

## Development

```bash
python -m pytest -q
ruff check .
ruff format --check .
```

Run `OLLIE_TEST_YAMNET=1 python -m pytest -q` after installing the model to include
the offline inference and streaming tests. Default tests never download a model.

Tests use synthesized audio and simulated microphone input. For a hardware check,
record a real chime, listen for a repeat, then check for unwanted alerts during normal use.

Licensed under Apache 2.0.

## Desktop window and system tray

The optional Qt desktop uses the same local service, event history and notification
preferences as the CLI. It does not open the microphone, install a service, or
enable sound history on launch.

```bash
source .venv/bin/activate
python -m pip install -e '.[dev,ai,desktop]'
ollie desktop
```

For service controls, install the existing user unit first (this does not start it):

```bash
ollie service install --source ai
ollie desktop --tray
```

- Start or stop the user service from the window or tray menu. The status reflects
  systemd, not a verified microphone stream. Use `ollie doctor --inference` to
  investigate setup and `ollie monitor` when no listener is capturing.
- Mute desktop notifications without stopping listening or changing event history.
- Toggle opt-in event history and view the last 20 saved detections.
  Turning history off does not delete previous events; use `ollie history clear`
  to remove them. Scores are not probabilities.
- Check setup opens the same read-only report as `ollie doctor` (without inference).
- Service and preference operations run off the UI thread; the status refreshes
  every four seconds. History and settings are shared with the CLI.
- Closing the window hides it if a system tray is available. Quit desktop exits
  the control panel without stopping the background listener. Without a tray,
  the window opens normally even when `--tray` is supplied.

On Hyprland, enable a tray module in your bar (for example Waybar's tray module).
If desired, launch the UI at login with this line in your Hyprland configuration,
substituting your repository's absolute path:

```ini
exec-once = /absolute/path/to/Ollie/.venv/bin/ollie desktop --tray
```

This starts only the control panel. Service autostart remains a separate opt-in
through `ollie service enable`. No desktop configuration is changed automatically.
Qt's Wayland/X11 platform libraries and a tray host are provided by your desktop.
If the tray host is absent, all controls remain available in the window.

### Desktop settings

Open Settings in the desktop window to search AI labels, add or remove watched
sounds, tune threshold/cooldown/filter and select a microphone. Rule editing
requires installed YAMNet labels. Changes use the existing CLI preference files.
Restart listening after saving; settings do not silently restart capture.

### Sound event insights

Use View history in the desktop window to filter saved detections by time, source
and exact sound. The CLI provides matching summaries and CSV export:

```bash
ollie insights --hours 168
ollie insights --source ai --format json
ollie insights --hours 720 --format csv > detections.csv
```

Exports contain only existing saved event metadata; no audio is captured or
exported. Counts are detections, not measured recognition accuracy. CSV text
starting with spreadsheet formula characters is escaped.

### Notification snooze

Snooze alerts from the desktop or tray menu for 15, 30, 60 or 120 minutes, or
use a custom duration from the CLI:

```bash
ollie notifications snooze --minutes 45
ollie notifications status
ollie notifications resume
```

Snooze expires automatically, even across listener restarts. It never stops
capture or disables opted-in event history. Ending snooze does not override
permanent mute; use notifications unmute separately. Unreadable snooze settings
suppress desktop alerts until repaired with resume.

### Live listener health

```bash
ollie health
ollie health --json
```

The running listener publishes a small atomic heartbeat every two seconds,
including processing-window count, capture-gap count and freshness. The desktop
shows this alongside systemd status. A fresh processing heartbeat confirms
recent processing, not detection accuracy or audibility. It becomes degraded
if capture continues reporting gaps without usable windows, or stale when
updates stop. No raw samples, device names or events are included. The heartbeat
is removed on normal shutdown; a crash can leave stale metadata. Exit status
is zero only when fresh processing is reported.

### Linux application launcher

With the desktop extra installed in your virtual environment, register Ollie
in your application menu:

```bash
ollie launcher install
ollie launcher status
```

The launcher uses the Python interpreter from your active installation, so
reinstall the entry if you move the virtual environment. It launches the GUI,
never the microphone service. To opt into launching the control panel at login
on desktops supporting XDG autostart:

```bash
ollie launcher install --autostart
ollie launcher remove --autostart
ollie launcher remove
```

Hyprland installations without an XDG autostart runner can use the exec-once
configuration described earlier. Launcher removal does not remove preferences,
history, learned profiles or the systemd listener. Existing unmanaged entries
and symbolic links are never deliberately overwritten.

### Teach personal sounds from the desktop

Use Teach sound to collect three different WAV files or microphone examples.
Stop the listener before recording and make one sound per recording. The
trained embedding profile is saved only after all three examples pass the
existing similarity checks; raw audio is never saved by training. Existing
profiles require explicit replacement permission. Restart a personal or
combined listener to activate the new sound.

### Manage personal sound profiles

Open Sound profiles to list, rename or delete trained sounds. Restart the
listener after editing profiles. Feature-only JSON backups can be moved to
another Ollie installation using the same model revision:

```bash
ollie profile export "Front door" --personal > door-profile.json
ollie profile import door-profile.json
ollie profile rename "Front door" "Doorbell" --personal
```

Import refuses overwrites unless explicitly given --replace. Backups include
learned features, which may be sensitive; keep them private. No WAV audio is
included.

### Listening presets

Save named AI watch-rule sets for different environments, then apply them later.

```bash
ollie preset save Focus
ollie preset list
ollie preset use Focus
ollie preset remove Focus
```

Presets are also available from the desktop window. Applying one replaces
the active AI watch rules (thresholds, cooldowns, filtering and per-sound
notification flags). It does not change microphone selection, private history
preferences, learned sounds or the service. Restart listening afterwards.

### Daily quiet hours

```bash
ollie quiet set 22:00 07:00
ollie quiet status
ollie quiet off
```

The interval follows the machine's local time, including overnight schedules.
The start is inclusive and the end exclusive. Edit quiet hours using the
desktop Snooze menu. Scheduled suppression is independent of snooze and
permanent mute, and never stops capture or opted-in detection history.

### Detection threshold calibration

Use separate positive and negative PCM WAV clips (up to 30 seconds per clip
and 500 clips total) under a directory containing positive/ and negative/.
Do not reuse training recordings for calibration.

```bash
ollie calibrate Knock ./clips --thresholds 0.25 0.35 0.5 0.65
ollie calibrate "Front door" ./clips --personal --json
```

The sweep reuses one inference per window across up to 20 distinct thresholds
and applies the same live alert filter. It reports precision, recall, F1,
false-positive rate and confusion counts in JSON, choosing the highest F1
on supplied clips (ties favor lower false-positive rate then higher threshold).
Results are not a guarantee of real-world accuracy. Validate the suggested
threshold on independent recordings before manually adjusting rules or
personal similarity. No settings, microphone or event history are touched.

### Adaptive noise awareness

Use `ollie listen --ai --adaptive-noise` (or install the service with
`ollie service install --adaptive-noise`). After a short warm-up Ollie estimates
a rolling low-percentile RMS floor and blends stationary-noise reduction more
strongly in louder backgrounds, less strongly on transients. It never gates
a window and discards its scalar estimates on capture gaps. It retains no audio.
The mode is opt-in and mutually exclusive with --denoise. Compare it on your
own labeled WAVs with evaluate or calibrate --adaptive-noise before relying
on it; each replay clip begins with a fresh estimator. It is not a guarantee
of better recognition in every environment.

### Review detection quality

With event history explicitly enabled, open Review in the desktop and mark
a detection correct, incorrect or clear. CLI equivalents:

```bash
ollie feedback list
ollie feedback mark 42 incorrect
ollie feedback summary --hours 168
```

Reviews are stored with their events and deleted with history retention/clear.
Reviewed precision describes only manually reviewed detections, not recall
or overall accuracy. Ollie does not automatically retrain or change rules.

### Global notification budget

```bash
ollie alert-budget 6
ollie alert-budget
ollie alert-budget 0
```

Limit popup attempts across all watched sounds to a rolling 60-second budget
(0 = unlimited, the default). Settings are checked before each delivery.
Suppressed alerts are not queued or replayed, and stored detections remain
unchanged. This budget is in-memory per listener, resets when the setting
changes or the process restarts, and never overrides mute, snooze or quiet hours.

### Waybar and Linux status bars

Run `ollie status-bar` for a compact JSON status including capture health,
notification suppression and popup-budget state. It does not start capture.
See [Waybar integration](docs/waybar.md) for Hyprland configuration.

### Development and release checks

GitHub Actions checks Python 3.11–3.13 with the offscreen desktop backend,
runs Ruff and the default test suite, and builds and checks wheel and source
distributions. The release job installs the wheel and runs a clean-state
CLI smoke check. It does not publish packages or require secrets.

To reproduce locally:

```bash
python -m pip install -e '.[dev,desktop]'
ruff check .
ruff format --check .
QT_QPA_PLATFORM=offscreen python -m pytest -q
python -m pip install build twine
python -m build
python -m twine check dist/*
python -m pip install --force-reinstall --no-deps dist/*.whl
python scripts/check_release.py dist/*.whl
```

Model-dependent tests require the explicitly installed YAMNet assets and
OLLIE_TEST_YAMNET=1. Real microphone/desktop integration must also be checked
on a Linux desktop; default CI does not activate audio hardware or download
model assets.
