# Blamsoft XFX: XFX Chain

Blamsoft XFX is Blamsoft's free, open-source plugin that will hold future free modules. XFX Chain 2.0.6 is a 21 HP tabbed multi-effect for VCV Rack 2. Seven effects — compressor, EQ, chorus, phaser, distortion, delay, and reverb — share one panel. The tab row shows one effect's knobs at a time. The CHAIN display bypasses an effect on click and reorders the chain on drag. The ENABLE switch bypasses the whole chain. Sidechain, clock sync, and three assignable CV inputs stay on the panel.

Product page: https://blamsoft.com/vcv-rack/xfx-chain/

Manual: https://blamsoft.com/vcv-rack/xfx-chain/manual/

The effect code is Blamsoft's own, brought over from Expanse (compressor, EQ, phaser, distortion, delay, reverb), VK-2 (chorus) and Zero (delay width). It is adapted to Rack's sample rate and to ±5 V audio.

Poly cables on IN L, IN R, SIDE, and the CV inputs are summed to one channel; the module is not polyphonic.

## XFX Sampler

XFX Sampler is the second module in Blamsoft XFX. The module slug is `Sampler` and the display name stays XFX Sampler. It is a 24 HP sampler. MODE is One-shot, One-shot gated, Loop, and Loop gated. A new module opens in One-shot. The alpha does not keep cables or play mode from an older Sampler patch. One-shot, One-shot gated, and Loop gated play one voice per GATE and V/OCT channel, up to 16, pitched from ROOT. VEL is a dedicated velocity jack. ATTACK, RELEASE, and the VEL trim shape the note. LISTEN, in the audio row between IN II and SYNC, passes the input through to the output in every play mode. It records into paged stereo buffers A and B, up to 120 seconds. A and B tabs select the buffer. LOAD, drag and drop, and CROP put a sample in the buffer. CROP trims silence. The Engine switch is OFF, RESAMPLE, or GRANULAR, and those names are on the display. Blur is per voice. Overdub, multiply, divide, insert, reverse, replace, dynamic record, and sync remain. Buffer edits are undone from Rack's Edit menu. Opening a patch does not add an undo step. Multiply, Divide, Slices, Slice, Direction, Fit length, and Fit mode are on the right-click menu. Load and save are WAV files. With SYNC patched, Loop and Loop gated play locked to that clock, including a mono gate held high or rising once, and the PLAY transport, so the Start-to-End region lasts the chosen number of beats. A loaded sample can be fitted to 1, 2, 4, 8, 16, 32, or 64 beats. SYNC unpatched leaves playback as it was. One-shot notes are not tempo-fitted.

Playback follows the same polyphony as XFX Wave and XFX F-35. The channel count is the wider of the V/OCT input, the GATE jack, and the VEL jack, at least 1, and at most 16. V/OCT, GATE, and VEL are the first three jacks on the upper row, then CV 1, CV 2, and CV 3. The audio row is IN I, IN II, LISTEN, SYNC, REC, EOC, OUT I, and OUT II. EOC is the end-of-cycle pulse. Each channel has its own voice, allocated up front. V/OCT uses `60 + 12 * volts`, so 0 V is unity pitch. A per-channel cable uses that channel, and a shorter cable falls back to channel 0, as XFX F-35 does for its frequency CV. The right-click menu can sum the voices to one stereo pair. XFX Wave and XFX F-35 do not have that switch.

Key zones, edited from the right-click menu and stored in the patch, map a key range and a velocity range onto a slice of the loop. Velocity comes from a CV input assigned to Velocity, 0 to 10 V. Pitch tracking is per zone, relative to a root note. The recorder itself stays mono, and polyphonic audio inputs are summed into it.

RESAMPLE is the time-stretch reader: Pitch and V/Oct change pitch only, and Speed and tempo-fit change timing only. The playhead stays on that Speed clock.

Product manual: [docs/XFX-Sampler-manual.md](docs/XFX-Sampler-manual.md).

Headless checks, including the Chain checks:

```
RACK_DIR=/path/to/Rack-SDK sh tests/run_harness.sh
```

## Changelog

### 2.0.6

Reverb damping keeps the Zita half-time shelf. Settings up through 15 kHz match 2.0.5. Above that, on a 44.1 or 48 kHz clock, the shelf stops at 15 kHz so the top octave does not ring for the full mid decay; at 96 and 192 kHz a 22 kHz setting is left at 22 kHz. Chorus limits how fast the delay read can move, and the chorus read is a 6-point Lagrange interpolator. The phaser's chorus mode crossfades a jumped read over 3 ms instead of slewing it. Phaser allpasses keep their state in a one-pole integrator, so a square LFO can move the cutoff without stepping the output.

### 2.0.5

Chorus spread no longer feeds the anti-phase highpass into both channels when Spread is at 0, so a mono sum keeps its level above 500 Hz. The chorus delay read is a 4-point Hermite interpolator. Delay feedback, and the sample written back into the chorus, use a soft knee that is linear through ±8 V and bends toward ±10 V, so a loop above 100% feedback no longer climbs to the old 15 V ceiling. The beat clock advances by the host sample time while ENABLE is off, including above 48 kHz. Initialize snaps the ENABLE crossfade to on with the switch.

### 2.0.4

Phaser and distortion no longer produce NaN at sample rates below 44.1 kHz. Cutoffs in the compressor, EQ, chorus, phaser, distortion, delay, and reverb are limited to 46% of the sample rate, so a 24 kHz project no longer pushes a filter past Nyquist. Knob smoothers, the chorus silence window, and the delay reverse crossfade follow the sample rate instead of a fixed 44.1 kHz sample count. A host rate below 1 Hz is treated as 48 kHz.

The 2.0.3 checks that replaced a non-finite sample with silence, and muted the phaser when its input or feedback was non-finite, are removed. Those checks hid this sample-rate bug. Filter, allpass, and LFO memory is still initialized to zero and cleared on reset, and tempo and LFO divisions stay clamped away from zero.

### 2.0.3

A non-finite sample in the phaser, the distortion, or any other effect is replaced with silence and that effect's state is cleared, so NaN cannot latch. Allpass, LFO, and filter memory now starts at zero, and divisions by tempo or LFO rate are clamped away from zero.

### 2.0.2

Added ENABLE switch to bypass the whole effect chain with a click-free crossfade.

### 2.0.1

Chorus spread now acts on the wet signal only, so Mix still sets the dry level, and the width law keeps the level steady from mono to full stereo. Phaser spread at 0% uses one sweep and identical left and right wet signals. A fixed highpass, about 8 Hz, removes DC from the chorus, phaser, delay, and distortion. Extreme chorus modulation is slew-limited so the delay read does not alias, the reverb tank output has a gentle 10 kHz lowpass, and Rack bypass copies a left-only input to both outputs.

### Beta 3

Patching a cable into SYNC switches Chorus Rate, Phaser Rate, Delay Left Time, Delay Right Time, Delay Mod Rate, and Reverb Mod Rate from free units (Hz or ms) to note divisions (`1/8 div`). Unplug the cable and those controls go back to free time. There is no separate menu for this.

- Chorus rate now follows that clock, the same way the phaser rate does.
- Each chain slot shows a hover tip: click to bypass, drag to reorder.

### Beta 4

Feedback now goes to 110% for self-oscillation, with a soft saturator in the loop, and equal ping-pong feedback times on both channels. A patch saved at 60% still loads at 60%. Fixed a Windows build error with GCC 16.

### Beta 5

Distortion no longer crashes when it is enabled after every effect was bypassed, the chain strip hit targets match the drawn slots, and tooltips use full effect names.

### Beta 6

A chain change that arrives during a crossfade waits for that fade to finish, polyphonic inputs are summed, and the phaser smooths Spread and the hard LFO shapes.

### Beta 7

The plugin is Blamsoft XFX and the module is XFX Chain, formerly XFX Orbit (beta). Synced rates keep their phase when the clock position wraps.

### Beta 8

Delay Tone is a 2-pole filter, and the high-pass end sits lower, so the extremes still speak in the screaming-feedback range.

### Library review

The module slug is `Chain`. The display name stays XFX Chain, and the plugin slug stays `Blamsoft-XFX`. Deleting the module frees the effect buffers.

## Building

This is a [VCV Rack](https://vcvrack.com) plugin. It is built with the Rack plugin Makefile framework: set `RACK_DIR` to the Rack SDK (it defaults to `../..`, i.e. this folder is placed two levels below the Rack SDK, such as in `plugins/`) and run `make`. `make dist` packages the plugin.

A headless audio check lives in `tests/harness.cpp` and is built by `tests/run_harness.sh` against the Rack SDK. `LEAK_ONLY=1` creates, processes, saves, loads, and destroys the module. AddressSanitizer and valgrind run that path.

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Blamsoft, Inc.

## Third-party code

Panel lettering is outlined from these fonts in the panel SVGs. The chain display uses Segment14, as in the other XFX modules.

- **Barlow** (`res/fonts/Barlow-ExtraBold.ttf`, [OFL](res/fonts/OFL-barlow.txt)) — Copyright 2017 The Barlow Project Authors, SIL Open Font License 1.1.
- **Lexend Exa** (`res/fonts/LexendExa-ExtraBold.ttf`, [OFL](res/fonts/OFL-lexendexa.txt)) — Copyright 2018 The Lexend Project Authors, with Reserved Font Name “RevReading Lexend”, SIL Open Font License 1.1.
- **Segment14** (`res/Segment14.ttf`) — Copyright (c) 2009 Paul Flo Williams (paul@frixxon.co.uk), with Reserved Font Name Segment14, SIL Open Font License 1.1. The license text is embedded in the font file.

These components keep their own licenses.

- **dr_wav** (`src/dr_wav.h`) — WAV reader and writer by David Reid, public domain. Used by XFX Sampler for load and save.
