# XFX Sampler

XFX Sampler is a 24 HP sampler in the Blamsoft XFX plugin. The module slug is Sampler. It plays one-shot and gated notes from a keyboard, and it can still loop. One shared recorder fills two stereo buffers, A and B. Up to 16 voices play the active buffer.

The panel is 360 by 380 pixels. PLAY, LOOP, and GRAIN are the three tabs, top to bottom. The function strip is REC, PLAY, ODUB, LOAD, CROP, REV, and SWAP. A function fires on mouse press. LOAD opens a WAV into the active buffer, and dropping a WAV on the module does the same. CROP trims leading and trailing silence below the crop threshold (default −60 dBFS) and keeps a 5 ms fade. If Start or Length is off its default, CROP keeps that window instead. The cell flashes when pressed. Right-click sets the threshold. Record, overdub, load, crop, swap, and clear are undone with Rack's Edit menu.

The PLAY tab is MODE, START, LENGTH, ROOT, and PITCH, then ATTACK, RELEASE, SPEED, and GLIDE. ENGINE sits on the GRAIN tab. Slices, Slice, Direction, Multiply, and Divide are on the right-click Playback menu. Insert stays a CV target. A new module opens on PLAY, in One-shot. CV 1, CV 2, and CV 3 default to Speed, Start, and Length. This alpha does not load cables or play mode from an older Sampler patch.

A and B, above the display, select the two buffers. The highlighted tab follows the active buffer, and clicking the other one arms SWAP, which crossfades at the next loop wrap. If SWAP is already lit, clicking A or B switches to that buffer immediately with a 15 ms crossfade and turns SWAP off. Clicking the buffer that is already playing just cancels the pending swap. On the upper jack row, V/OCT, GATE, and VEL come first, then CV 1, CV 2, and CV 3. VEL is a polyphonic 0 to 10 V velocity input, sampled when the gate goes high. The trim beside VEL sets how much that voltage changes the note's volume. At 0 the velocity is ignored. At 100 percent it scales fully. The default is 100 percent. With VEL unpatched, notes play at full volume. On the audio row, IN I and IN II stay at the left, then the LISTEN rocker, then SYNC, REC, and EOC, then OUT I and OUT II. LISTEN is off by default. Its tooltip is Listen. When it is on, the input passes through to the output in every play mode, with a 15 ms crossfade. A cable in only one of IN I or IN II is copied to both sides, the same way a one-sided input already was. REC stays between SYNC and EOC.

## Polyphony

Playback follows XFX Wave and XFX F-35.

- XFX Wave sets the channel count from its pitch input, uses one voice when that input is empty, and turns pitch volts into a note with `60 + 12 * volts`.
- XFX F-35 allocates one state block per channel, up to 16, and reads a per-channel CV when that channel exists, otherwise channel 0.
- Sampler playback uses the wider of V/OCT and the GATE jack, at least 1 channel, and at most 16. Each channel is one voice, created when the module is created. Outputs use `setChannels` for the same count. A cable that drops while a release tail is still sounding keeps those channels until the tail ends.
- The right-click item "Sum outputs to mono" adds the voices into one stereo pair. XFX Wave and XFX F-35 do not have this switch. It is here because a sampler patch often wants a single output.
- The recorder is shared. Polyphonic cables on IN I and IN II are summed. They are not one loop per channel.

0 V on V/OCT is MIDI note 60. Playback ratio is `2^((note - ROOT + PITCH) / 12)`. ROOT defaults to C4, which is note 60, so 0 V is unity before the Pitch knob. 1 V is one octave up. With V/OCT unplugged, every voice is 0 V, so the ratio is 1 and the buffer plays at the pitch it was recorded when Speed is 1×. In OFF, Speed is varispeed: pitch and time change together. In RESAMPLE, Speed sets time only. A matching key zone's root and tracking replace ROOT.

## Key zones

Zones are edited from the right-click menu, under "Key zones", and they are stored in the patch. Each zone has a key range, a velocity range, a root note, and a pitch-tracking flag. A voice sounds only when its note and its velocity fall inside a zone. Pitch tracking plays that voice relative to the zone's root. Tracking off holds the root.

Velocity is 0 to 10 V on the VEL jack, one channel per voice, sampled when that voice's gate goes high. The trim beside the jack sets the amount. With the jack unpatched, every note is full volume. A CV input can still be assigned to Velocity. If no velocity source is connected, every voice is treated as 10 V, so a zone's full velocity range matches.

An optional second velocity layer can lower the gain inside a narrower velocity range. It is off unless its low end is at or below its high end.

With no zones, every voice plays the whole loop. That is the default.

## Buffers

Audio is stored in pages of 16384 stereo frames. The page table addresses 120 seconds at the host rate, and it stops at 11,520,000 frames, which is 120 seconds at 96 kHz. The module keeps two buffers, A and B.

A worker thread keeps spare pages ready. The audio thread never allocates. If the spare pool is empty, recording stops and the module reports NO MEMORY. Writing a page that a history snapshot still holds copies that page first. The snapshot is copied into the Rack action off the audio thread.

SWAP arms a switch to the other buffer. It happens at the next loop start, and the two buffers crossfade with an equal-power curve for the Fade time. Fade is `50` to the power of the knob, from 1 ms to 50 ms.

The screen draws the active buffer and a playhead. It is the loop overview, not a decorative waveform.

## Looper

MODE selects One-shot, One-shot gated, Loop, and Loop gated. A new module opens on One-shot. The display shows those as ONE-SHOT, ONE-SHOT GATE, LOOP, and LOOP GATE.

One-shot plays the whole note, or the Start to Length region, once from the trigger. Gate low is ignored. One-shot gated plays that same region once, and a falling gate starts the RELEASE envelope instead of waiting for the end. Loop keeps cycling until the next trigger, stop, or a mode change, and gate low does not stop it. The GATE jack toggles PLAY on a rising edge, and every voice shares one loop clock. Loop gated cycles while the gate is high and starts RELEASE when the gate goes low. If the region ends while the gate is still high, it loops back to Start unless "Gate stops at end" is on, in which case the release envelope runs instead. With nothing plugged into GATE, the PLAY cell is a manual key for voice 1 at ROOT.

ATTACK runs from 1 ms to 2 s, and RELEASE runs from 2 ms to 5 s. Both minimums stay on when the knobs are at zero, so a note does not click. One-shot, and One-shot gated while the gate stays high, fade across the last Release of the sample. A retrigger fades the previous tail over 32 samples. VEL is velocity amount, `1 - VEL × (1 - velocity / 10)`. With no velocity cable every voice is 10 V, so VEL does nothing. The sample is always the wet signal. LISTEN, not the play mode, decides whether the input is added. In Loop, MIX still scales how much of the loop is heard. The listened input is added to the first output channel, or to the summed pair when outputs are summed.

REC captures into the active buffer. While that buffer is already playing, REC writes the other buffer instead, and the screen shows A READY or B READY until SWAP. A second press, or a REC gate, closes the recording. With Quantize set to Beat or Bar, the start, the overdub, and the end wait for the clock. Bars are counted from the loop start. The REC gate is a Schmitt trigger, low at 0.1 V and high at 2 V. In Loop the GATE jack is the same kind of trigger and toggles PLAY. In One-shot, One-shot gated, and Loop gated, each channel of that jack is a key, high at 1 V.

Overdub mixes the input with the existing audio: new = old × Feedback + input. Feedback is 0 to 100 percent. Releasing ODUB stores the buffer in Rack's undo history.

Multiply, Divide, and Insert stay in the module. Multiply and Divide are on the Playback menu. Divide is also a CV target. Insert is a CV target. Multiply keeps layering whole cycles onto the end of the loop. Divide keeps the half of the loop that contains the playhead. Insert records a section and splices it in at the playhead when the Insert control is released. Reverse flips the play direction.

Rack's Edit > Undo and Redo restore a user edit: the end of a recording or overdub, a file load, a crop, a swap, insert, multiply, divide, or Initialize. Opening a patch and undoing a module delete restore the audio from the module JSON and do not add another undo step. The patch stores which buffer is active, the Reverse latch, Fit length, Fit mode, and each buffer's length in beats. Multiply and Insert load off, the same as Record and Overdub, so reopening a patch does not keep recording. Record and overdub store only the frames they overwrote. Crop and divide store the discarded head and tail. Multiply and insert store only the frames they added. Load stores the previous buffer and the loaded audio, so redo does not need the file. Swap stores the buffer index. Clear stores each buffer that was wiped. A module keeps at most 256 MB of this audio. A newer edit that would pass that drops the audio from the oldest actions and renames them "(not undoable)". The action finds the module by id.

Record mode selects Overdub, Replace, or Dynamic. Overdub is the ODUB cell above. Replace punches new audio into the current loop without clearing it. Dynamic waits until the input crosses Threshold, writes a 20 ms pre-roll, and stops after 400 ms of silence.

SYNC follows a clock the way XFX Chain does: a rising edge through 1 V, with a period from about 15 ms to 2 seconds. Quantize Off closes a recording immediately. Beat and Bar hold the recording until the next clock, and Bar also waits for the Bars count.

Patching SYNC is the tempo-fit switch. There is no separate on/off control. With SYNC unpatched, playback is unchanged. With SYNC patched, Loop and Loop gated, including the PLAY transport, lock to the clock so the loop keeps its length in beats when the tempo changes. One-shot and One-shot gated keep ordinary pitch tracking. Each buffer stores its length in beats. A take recorded with SYNC patched stores the clocks inside the take, and a trailing partial of at least half a clock rounds up. A loaded buffer, or a take recorded with SYNC unpatched, uses Fit length. Fit length and Fit mode are on the right-click menu. Fit length is Off, Auto, or 1, 2, 4, 8, 16, 32, or 64 beats. Off does not fit that buffer. The chosen count is the length of the Start-to-End region, including a slice when Slices is above one, not the whole buffer and not a beat count stored from a recording. Keep pitch holds the musical pitch and plays that region through the RESAMPLE reader, so the sound itself lasts that many clocks. A mono gate toggles Loop. Held high from the moment Loop starts, or a later rise, starts that fitted loop at Start. Low does not stop it. Loop gated is the level: high cycles, low releases. The PLAY cell does the same when GATE is unpatched. Play, record, overdub, swap, multiply, and insert load off, so a saved Play latch does not keep the reader moving. The clock phase keeps counting while the voice is idle, and it is not the read position. Auto chooses the power of two nearest that region's length at the current tempo, measured on a log scale, and a tie keeps the longer count. Multiply, divide, insert, and crop scale the stored count with the new length. Fit mode defaults to Varispeed, which multiplies the playback rate so pitch follows the tempo on OFF and GRANULAR. RESAMPLE fit changes timing only. The rate is the Start-to-End length, divided by the beat count times the samples in one beat, then multiplied by Speed. One beat is the clock gap plus the edge sample. The tempo is the average of the last four clocks. A clock that goes missing for about 2 seconds holds the last tempo instead of dropping the fit. A tempo change slews over about 20 ms, and a steady clock uses the averaged period exactly. On each downbeat of the loop, while Speed and pitch are near unity, a playhead that has drifted is eased back across the next beat. The fitted rate stops at 1/64× and 8×. The patch stores Fit length, Fit mode, and both beat counts, and restoring a module does not rewrite the audio.

EOC sends a 10 V pulse, 5 ms long, on each voice. The jack tooltip is End of cycle (loop wrap / one-shot end). Loop fires it when the loop wraps. One-shot, One-shot gated, and Loop gated fire it at the end of the region. Phasor is a CV target: 0 to 10 V places the playhead in the window. Start and Length choose that window. Speed near 1× snaps to 1×. Speed is clamped to ±8×. In OFF it is varispeed, so pitch and time change together. In RESAMPLE it sets time only. The Pitch knob is in semitones.

The screen shows the mode, the engine, the bank, the root note, the waveform, and Start and End. The playhead is the sample the engine is reading, as a fraction of the whole buffer, including Start, Length, slices, and direction. RESAMPLE follows the Speed clock, and GRANULAR follows the scan position. After SWAP the line is on the buffer that is now playing.

## Engines

The Engine slide switch is OFF, RESAMPLE, or GRANULAR. OFF is varispeed: Speed changes pitch and time together. RESAMPLE changes pitch without changing length, and Speed and tempo-fit set the loop period, the one-shot length, the playhead, and EOC. The Pitch knob, a CV on Pitch, and V/Oct, including the interval from ROOT to the played note, do not move that timing, including while the pitch is gliding, and including when tempo-fit is holding the loop on the clock. GRANULAR plays grains. The printed caption stays ENGINE.

OFF is a linear read, or cubic from the right-click menu. RESAMPLE is an overlap-add of 1024-sample frames with a hop of 512, so time and pitch can move separately. GRANULAR runs 16 grains per voice. Grain size runs from 5 ms to 500 ms. Grain density is how often a new grain starts, in grains per second, and it also follows the grain size. Start position is where in the buffer a grain begins. Position spray is a random offset, up to the shown percent of the buffer on either side of that start. Scan speed is how fast a grain moves, in multiples of the pitch, and a negative value plays backwards. A scan value within ±0.02 still plays at 1x. Grain window shape runs from a smooth Hann window at 0 percent to a sharp rectangle at 100 percent. Random detune is the peak random pitch of a grain, in cents. Stereo spread at 0 percent keeps every grain centered, and at 100 percent pans each grain at random. The grain starts come from an xorshift generator seeded per voice, not from Rack's random source. Blur is applied after the engine. It mixes the dry engine with a 512-point FFT smear that uses a Hann window and 50 percent overlap. At 0 percent, Blur is a straight copy of the engine output.

On this machine, BLUR costs about 0.3 µs per sample for one voice and about 3.1 µs per sample for 16 voices. Grain costs about 0.4 µs and 5.0 µs for the same counts.

## CV, WAV, and sample rate

Each of the three CV inputs can target any knob, any function cell, or Divide, Phasor, and Velocity. The trim is −100 to +100 percent. A bipolar Speed, Pitch, or Scan control uses its full span. Other continuous knobs move by the raw volts, scaled by the trim. Assignments are stored in the patch.

Load WAV into A, Load WAV into B, Save A as WAV, and Save B as WAV are on the right-click menu. Files are 32-bit float. A mono file is copied to both channels, and extra channels keep the first two. If the file rate differs from the host, the buffer is resampled with an 8-point windowed sinc before the 120 second cap. The same resampler runs when the host sample rate changes, so pitch stays put. The patch also stores each buffer in the module JSON as 16-bit stereo plus a peak, so deleting the module and undoing that delete restores the audio, and saving and reopening the patch does too. Loading a file stores that edit in Rack's undo history.

## What this build does not do yet

Tempo-fit playback is in this build. It is not deferred. The original single-voice budget of a few microseconds per frame was for one OFF voice. Sixteen voices of RESAMPLE, GRANULAR, and Blur are in this build and covered by the headless checks. A 2048-point WSOLA, 32 grains on every voice, and a 2048-point BLUR STFT are not. Click-to-set start and MIDI mapping are not in this branch.
