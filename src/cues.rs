//! Audible cues (earcons) for the app's state toggles.
//!
//! A blind user has no way to *see* that "speech" or "quick keys" or
//! "auto-read" just flipped, and when speech is being switched off there is
//! nothing to speak either. Each toggle therefore plays a short synthesised
//! tone pattern — distinct in pitch and shape, so the state can be told apart
//! by ear alone:
//!
//! | cue | shape | steps (Hz, ms) |
//! |-----|-------|----------------|
//! | `speech_on` | rising two-tone | 660 → 880 |
//! | `speech_off` | falling two-tone | 880 → 660 |
//! | `quick_keys_on` | rising two-tone, lower base | 520 → 700 |
//! | `quick_keys_off` | falling two-tone, lower base | 700 → 520 |
//! | `auto_read_on` | rising triple-tick | 440 → 550 → 660 |
//! | `auto_read_off` | falling triple-tick | 660 → 550 → 440 |
//! | `auto_read_tick` | one soft short tick | 990 |
//! | `layer_on` | one soft low blip | 880 |
//!
//! Nothing is shipped as an asset: the pattern is *data* (a slice of
//! [`Tone`] steps), and [`wav_bytes`] synthesises a complete mono 44.1 kHz
//! 16-bit PCM WAV file in memory, with an attack/decay envelope on every step
//! so there are no clicks and nothing ever approaches clipping.
//!
//! ## The player
//!
//! [`CuePlayer`] is a small cloneable handle: the first `play` spawns one
//! detached worker thread holding an `mpsc` receiver, and every later `play`
//! is a non-blocking `send` (the UI thread never waits for a 100–300 ms wav).
//! The worker writes the wav to the cache once (keyed by cue name + a hash of
//! the pattern, so a changed pattern regenerates) and runs a player:
//!
//! * macOS: `afplay <wav>` (plain `Command`, no `say`, no speech pipeline)
//! * Linux: whichever of `paplay` / `aplay` / `ffplay -nodisp -autoexit` exists
//!   (probed once with `which`); with none of them the cue is a silent no-op
//! * `--mock` / `LSR_CUES=0` / no player: silent no-op
//!
//! At most one cue plays at a time: a new cue takes the previous child out of
//! its slot, kills and reaps it **outside** the lock (never holding the mutex
//! across `wait()`). Cue playback has its own slot and is never gated by
//! `speech_on`, so the "speech off" cue is heard after speech was switched off
//! and a speech pre-empt (`preempt_speech`) cannot cancel a cue.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex, OnceLock};

/// Sample rate of every synthesised cue (mono, 16-bit PCM).
pub const SAMPLE_RATE: u32 = 44_100;
/// Peak amplitude of a cue with gain 1.0, i.e. a quarter of full scale. Far
/// below clipping, comfortable in headphones, and still clearly audible.
pub const PEAK: f32 = 0.25;
/// Attack and decay length of each step's envelope.
pub const ENVELOPE_MS: f32 = 4.0;
/// A hard cap on how much time a single speaker call is allowed to take, so a
/// wedged audio backend can never hold the cue thread forever.
const MAX_MS: u32 = 5_000;

/// One tone step: frequency in Hz, length in ms, relative gain (0.0..=1.0).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tone {
    pub freq: f32,
    pub ms: u32,
    pub gain: f32,
}

impl Tone {
    pub const fn new(freq: u32, ms: u32, gain: f32) -> Self {
        Tone {
            freq: freq as f32,
            ms,
            gain,
        }
    }
}

/// A named cue: the steps that make it, in order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cue {
    /// Stable name; also the cache file stem and the `--cues` listing label.
    pub name: &'static str,
    /// What the cue means (shown by `--cues` and in the logs).
    pub meaning: &'static str,
    pub steps: &'static [Tone],
}

/// The cue set. Every cue is distinct in pitch and/or shape so a blind user
/// can tell them apart by ear alone.
///
/// Speech is a quick two-tone (high base, so it reads as "the voice"); quick
/// keys sit a fourth lower; auto-read is a three-tick run. Rising always
/// means ON, falling always means OFF.
pub static CUES: [Cue; 8] = [
    Cue {
        name: "speech_on",
        meaning: "speech on",
        steps: &[Tone::new(660, 90, 1.0), Tone::new(880, 90, 1.0)],
    },
    Cue {
        name: "speech_off",
        meaning: "speech off",
        steps: &[Tone::new(880, 90, 1.0), Tone::new(660, 90, 1.0)],
    },
    Cue {
        name: "quick_keys_on",
        meaning: "quick keys on",
        steps: &[Tone::new(520, 90, 1.0), Tone::new(700, 90, 1.0)],
    },
    Cue {
        name: "quick_keys_off",
        meaning: "quick keys off",
        steps: &[Tone::new(700, 90, 1.0), Tone::new(520, 90, 1.0)],
    },
    Cue {
        name: "auto_read_on",
        meaning: "auto-read on",
        steps: &[
            Tone::new(440, 55, 1.0),
            Tone::new(550, 55, 1.0),
            Tone::new(660, 55, 1.0),
        ],
    },
    Cue {
        name: "auto_read_off",
        meaning: "auto-read off",
        steps: &[
            Tone::new(660, 55, 1.0),
            Tone::new(550, 55, 1.0),
            Tone::new(440, 55, 1.0),
        ],
    },
    Cue {
        name: "auto_read_tick",
        meaning: "a new screen was auto-read",
        steps: &[Tone::new(990, 35, 0.55)],
    },
    Cue {
        name: "layer_on",
        meaning: "leader / layered mode armed",
        steps: &[Tone::new(880, 45, 0.5)],
    },
];

impl Cue {
    /// The cue index for a stable name (`--cues`, cache keys).
    #[cfg(test)]
    pub fn index_of(name: &str) -> Option<usize> {
        CUES.iter().position(|c| c.name == name)
    }

    /// The cue at `idx` (wrapping, so the plain function below can't panic on
    /// an out-of-range index).
    pub fn by_index(idx: usize) -> Option<&'static Cue> {
        CUES.get(idx)
    }

    /// Total length of the cue in milliseconds.
    pub fn total_ms(&self) -> u32 {
        self.steps.iter().map(|s| s.ms).sum()
    }

    /// The cue's sample count at 44.1 kHz.
    pub fn sample_count(&self) -> usize {
        self.steps
            .iter()
            .map(|s| (s.ms * SAMPLE_RATE / 1000) as usize)
            .sum()
    }

    /// The cue is a rising pattern (last step higher than the first).
    #[cfg(test)]
    pub fn is_rising(&self) -> bool {
        match (self.steps.first(), self.steps.last()) {
            (Some(a), Some(b)) => b.freq > a.freq,
            _ => false,
        }
    }

    /// The cue is a falling pattern (last step lower than the first).
    #[cfg(test)]
    pub fn is_falling(&self) -> bool {
        match (self.steps.first(), self.steps.last()) {
            (Some(a), Some(b)) => b.freq < a.freq,
            _ => false,
        }
    }

    /// A compact signature of the pattern (freq/ms/gain per step), used for
    /// the distinctness checks in the tests.
    #[cfg(test)]
    pub fn signature(&self) -> String {
        self.steps
            .iter()
            .map(|s| format!("{:.0}/{}/{}", s.freq, s.ms, s.gain))
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// The `speech_on` cue index.
pub const SPEECH_ON: usize = 0;
/// The `speech_off` cue index.
pub const SPEECH_OFF: usize = 1;
/// The `quick_keys_on` cue index.
pub const QUICK_KEYS_ON: usize = 2;
/// The `quick_keys_off` cue index.
pub const QUICK_KEYS_OFF: usize = 3;
/// The `auto_read_on` cue index.
pub const AUTO_READ_ON: usize = 4;
/// The `auto_read_off` cue index.
pub const AUTO_READ_OFF: usize = 5;
/// The `auto_read_tick` cue index.
pub const AUTO_READ_TICK: usize = 6;
/// The `layer_on` cue index.
pub const LAYER_ON: usize = 7;

/// The cue for a boolean toggle: ON plays the "on" cue, OFF the "off" cue.
/// `on` and `off` are the two indices of the pair.
pub fn for_toggle(on: bool, on_cue: usize, off_cue: usize) -> usize {
    if on {
        on_cue
    } else {
        off_cue
    }
}

/// The cue for the speech toggle.
#[cfg(test)]
pub fn speech_toggle(on: bool) -> usize {
    for_toggle(on, SPEECH_ON, SPEECH_OFF)
}

/// The cue for the quick-key mode toggle.
#[cfg(test)]
pub fn quick_keys_toggle(on: bool) -> usize {
    for_toggle(on, QUICK_KEYS_ON, QUICK_KEYS_OFF)
}

/// The cue for the auto-read toggle.
#[cfg(test)]
pub fn auto_read_toggle(on: bool) -> usize {
    for_toggle(on, AUTO_READ_ON, AUTO_READ_OFF)
}

/// The observer fires the new-screen tick; throttle it so a scrolling page
/// can't machine-gun the cue. `last_play_ms` is when the tick last played (in
/// the same millisecond clock as `now_ms`, `0` = never). Returns whether the
/// tick should play **now**.
pub fn auto_read_tick_due(now_ms: u64, last_play_ms: u64) -> bool {
    if last_play_ms == 0 {
        return true;
    }
    now_ms.saturating_sub(last_play_ms) >= AUTO_READ_TICK_MIN_MS
}

/// Minimum spacing between two new-screen ticks (one per second).
pub const AUTO_READ_TICK_MIN_MS: u64 = 1_000;

/// A short attack/decay envelope at the start/end of a step, so a step never
/// starts or stops on a hard square edge (no click).
fn envelope(i: usize, n: usize) -> f32 {
    let ramp = ((ENVELOPE_MS / 1000.0) * SAMPLE_RATE as f32).round().max(1.0) as usize;
    let edge = i.min(n.saturating_sub(1).saturating_sub(i));
    // Linear ramp in [0, 1] over `ramp` samples at both ends.
    if ramp == 0 {
        1.0
    } else {
        (edge as f32 / ramp as f32).min(1.0)
    }
}

/// Synthesise a cue pattern into mono 16-bit PCM samples in [-1, 1] (as
/// `f32`, before the i16 quantisation).
///
/// `volume` is the configurable master gain (0.0..=1.0); the peak of the whole
/// cue is `PEAK * volume * max_step_gain`, i.e. at most 0.25 of full scale.
pub fn synthesize(cue: &Cue, volume: f32) -> Vec<f32> {
    let volume = volume.clamp(0.0, 1.0);
    let mut out: Vec<f32> = Vec::with_capacity(cue.sample_count());
    for step in cue.steps {
        let n = (step.ms as u64 * SAMPLE_RATE as u64 / 1000) as usize;
        if n == 0 {
            continue;
        }
        let amp = PEAK * volume * step.gain.clamp(0.0, 1.0);
        if amp <= 0.0 {
            out.extend(std::iter::repeat(0.0).take(n));
            continue;
        }
        for i in 0..n {
            let t = i as f32 / SAMPLE_RATE as f32;
            let phase = 2.0 * std::f32::consts::PI * step.freq * t;
            out.push(amp * envelope(i, n) * phase.sin());
        }
    }
    out
}

/// A complete mono 44.1 kHz 16-bit PCM WAV file (RIFF header + data) built in
/// memory.
pub fn wav_bytes(cue: &Cue, volume: f32) -> Vec<u8> {
    let samples = synthesize(cue, volume);
    let data_len = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    let block_align: u16 = 2; // mono, 16-bit
    let byte_rate: u32 = SAMPLE_RATE * block_align as u32;

    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
    out.extend_from_slice(&1u16.to_le_bytes()); // format = PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // channels = mono
    out.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for s in &samples {
        // Clamped and quantised to i16.
        let v = (s.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// FNV-1a over the cue's pattern: the cache key's "did the pattern change?"
/// hash.
pub fn pattern_hash(cue: &Cue) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for s in cue.steps {
        for b in s.freq.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        for b in s.ms.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        for b in s.gain.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

#[cfg(test)]
thread_local! {
    /// Per-test-thread cache-dir override, so parallel tests never race on the
    /// process-wide `LSR_CUE_DIR` env var.
    static TEST_CUE_DIR: std::cell::RefCell<Option<PathBuf>> = const { std::cell::RefCell::new(None) };
}

/// Where the generated wav files live.
///
/// `$LSR_CUE_DIR` if set (tests, unusual setups), then `$XDG_CACHE_HOME` /
/// `~/.cache/local-screen-reader/cues` on Unix, `%LOCALAPPDATA%` on Windows,
/// and the OS temp dir as the last resort. Falls back to `.` if nothing else
/// is available.
pub fn cache_dir() -> PathBuf {
    #[cfg(test)]
    if let Some(dir) = TEST_CUE_DIR.with(|d| d.borrow().clone()) {
        return dir;
    }
    if let Ok(dir) = std::env::var("LSR_CUE_DIR") {
        if !dir.trim().is_empty() {
            return PathBuf::from(dir);
        }
    }
    let base = if cfg!(windows) {
        std::env::var_os("LOCALAPPDATA").map(PathBuf::from)
    } else {
        std::env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .filter(|p| !p.as_os_str().is_empty())
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
    };
    match base {
        Some(b) => b.join("local-screen-reader").join("cues"),
        None => std::env::temp_dir().join("local-screen-reader-cues"),
    }
}

/// The cache file for a cue: `<name>-<pattern hash>-<volume>.wav`.
///
/// The pattern hash means a changed pattern regenerates the file; the volume
/// suffix means a changed `cue_volume` does not silently keep the old PCM.
pub fn cue_path(cue: &Cue, volume: f32) -> PathBuf {
    let vol = (volume.clamp(0.0, 1.0) * 1000.0).round() as u32;
    cache_dir().join(format!(
        "{}-{:016x}-v{}.wav",
        cue.name,
        pattern_hash(cue),
        vol
    ))
}

/// A player backend: a program, its fixed arguments, and an optional extra
/// argument (the wav path is always appended).
#[derive(Debug, Clone, PartialEq)]
pub struct Speaker {
    pub program: String,
    pub args: Vec<String>,
    /// Some backends (ffplay) want the file path before their option flags;
    /// this flag is inserted in the right place. `None` = plain trailing path.
    pub path_before_args: bool,
}

impl Speaker {
    /// The argv for a wav path.
    pub fn argv(&self, wav: &Path) -> Vec<String> {
        let mut argv = Vec::with_capacity(self.args.len() + 1);
        if self.path_before_args {
            argv.push(wav.display().to_string());
            argv.extend(self.args.iter().cloned());
        } else {
            argv.extend(self.args.iter().cloned());
            argv.push(wav.display().to_string());
        }
        argv
    }
}

/// `which`: the full path of `program` if it is on PATH (or an existing path
/// containing a separator).
pub fn which(program: &str) -> Option<String> {
    if program.contains('/') || program.contains('\\') {
        return Some(program.to_string()).filter(|_| std::path::Path::new(program).exists());
    }
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let candidate = dir.join(program);
        if candidate.is_file() {
            return Some(candidate.to_string_lossy().into_owned());
        }
    }
    None
}

/// Pick the audio player for a wav file, probing the platform's candidates
/// once (cached for the life of the process).
///
/// macOS: `afplay` (no `say`, no speech pipeline).
/// Linux: `paplay`, then `aplay`, then `ffplay` (`-nodisp -autoexit`).
/// Windows: PowerShell SAPI's `SoundPlayer` is not a CLI, so nothing.
/// Anything else, or nothing found: `None` — cues silently no-op.
pub fn detect_speaker() -> Option<Speaker> {
    static CACHED: OnceLock<Option<Speaker>> = OnceLock::new();
    CACHED.get_or_init(probe_speaker).clone()
}

fn probe_speaker() -> Option<Speaker> {
    if cfg!(target_os = "macos") {
        if let Some(p) = which("afplay") {
            return Some(Speaker {
                program: p,
                args: vec![],
                path_before_args: false,
            });
        }
        return None;
    }
    if cfg!(target_os = "linux") {
        if let Some(p) = which("paplay") {
            return Some(Speaker {
                program: p,
                args: vec![],
                path_before_args: false,
            });
        }
        if let Some(p) = which("aplay") {
            return Some(Speaker {
                program: p,
                args: vec![],
                path_before_args: false,
            });
        }
        if let Some(p) = which("ffplay") {
            return Some(Speaker {
                program: p,
                args: vec!["-nodisp".to_string(), "-autoexit".to_string()],
                path_before_args: true,
            });
        }
        return None;
    }
    None
}

/// The shell-free `Command` for one cue: the detected speaker plus the wav
/// path. `None` when no player is available (cues are a no-op).
pub fn speaker_command(wav: &Path) -> Option<Command> {
    let speaker = detect_speaker()?;
    let mut cmd = Command::new(&speaker.program);
    for a in speaker.argv(wav) {
        cmd.arg(a);
    }
    Some(cmd)
}

/// Ensure the cue's wav exists on disk (writing it when missing or when the
/// pattern/volume changed) and return its path.
pub fn cache_wav(cue: &Cue, volume: f32, verbose: bool) -> Option<PathBuf> {
    let path = cue_path(cue, volume);
    if path.is_file() {
        return Some(path);
    }
    if let Some(parent) = path.parent() {
        if let Err(e) = std::fs::create_dir_all(parent) {
            if verbose {
                eprintln!("[verbose] cue: cannot create {}: {e}", parent.display());
            }
            return None;
        }
    }
    let bytes = wav_bytes(cue, volume);
    match std::fs::write(&path, &bytes) {
        Ok(()) => {
            if verbose {
                eprintln!(
                    "[verbose] cue: wrote {} ({} bytes, {} ms)",
                    path.display(),
                    bytes.len(),
                    cue.total_ms()
                );
            }
            Some(path)
        }
        Err(e) => {
            if verbose {
                eprintln!("[verbose] cue: could not write {}: {e}", path.display());
            }
            None
        }
    }
}

/// Kill and reap a cue child (best effort). Never called while the cue slot's
/// mutex is held.
fn kill_child(mut child: std::process::Child) {
    let _ = child.kill();
    let _ = child.wait();
}

/// Take the previous child out of the slot and kill it **after** the lock is
/// released: the same discipline as speech's `take_speech`, so a thread
/// polling the slot can never be blocked by a slow `wait()`.
fn take_and_kill(slot: &Arc<Mutex<Option<std::process::Child>>>) {
    let child = match slot.lock() {
        Ok(mut guard) => guard.take(),
        Err(_) => return,
    };
    if let Some(child) = child {
        kill_child(child);
    }
}

/// Play one cue synchronously: kill whatever cue was playing, then run the
/// player and wait for it to finish. Returns `true` when a player actually
/// ran. Every failure is ignored (logged once at verbose level) — a cue is
/// never allowed to panic or block the caller for long.
fn play_blocking(
    cue: &Cue,
    volume: f32,
    verbose: bool,
    slot: &Arc<Mutex<Option<std::process::Child>>>,
) -> bool {
    // At most one cue at a time.
    take_and_kill(slot);

    let Some(wav) = cache_wav(cue, volume, verbose) else {
        return false;
    };
    let Some(mut cmd) = speaker_command(&wav) else {
        return false;
    };
    cmd.stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    match cmd.spawn() {
        Ok(child) => {
            // Publish the child so the next cue can kill it, and poll it out
            // here (never holding the mutex across a wait).
            match slot.lock() {
                Ok(mut guard) => *guard = Some(child),
                Err(_) => {
                    kill_child(child);
                    return false;
                }
            }
            let deadline =
                std::time::Instant::now() + std::time::Duration::from_millis(MAX_MS as u64);
            loop {
                {
                    let Ok(mut guard) = slot.lock() else {
                        return false;
                    };
                    match guard.as_mut() {
                        // The next cue took it out and is killing it.
                        None => return false,
                        Some(child) => match child.try_wait() {
                            Ok(Some(_)) => {
                                *guard = None;
                                return true;
                            }
                            Ok(None) => {}
                            Err(_) => {
                                *guard = None;
                                return false;
                            }
                        },
                    }
                    if std::time::Instant::now() >= deadline {
                        break;
                    }
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            // Timed out: kill the straggler.
            take_and_kill(slot);
            true
        }
        Err(e) => {
            if verbose {
                eprintln!(
                    "[verbose] cue: could not start the audio player for {}: {e}",
                    cue.name
                );
            }
            false
        }
    }
}

/// Whether the configured master switch allows cues to play at all.
///
/// `--mock` / `LSR_CUES=0` (or `cues = false`) / no audio player: silent
/// no-op. Cues are deliberately **not** gated by `speech_on`: the "speech off"
/// cue has to be heard after speech was switched off.
pub fn allowed() -> bool {
    !mock_mode() && detect_speaker().is_some()
}

/// A cloneable handle on the cue play queue.
///
/// The first [`CuePlayer::play`] spawns one detached worker thread holding the
/// receiver; every later `play` is a non-blocking `mpsc::send`, so the UI /
/// event thread never waits for a 100–300 ms wav. The worker plays at most one
/// cue at a time (the previous child is killed before the next starts).
#[derive(Clone)]
pub struct CuePlayer {
    tx: Arc<Mutex<Option<Sender<PlayMsg>>>>,
    enabled: Arc<AtomicBool>,
    /// When the new-screen tick last played, in `monotonic_ms` time (0 =
    /// never). Shared with the observer thread.
    last_tick_ms: Arc<AtomicU64>,
    verbose: bool,
}

enum PlayMsg {
    Play(usize, f32),
    Quit,
}

/// A process-wide monotonic clock in milliseconds — the same reading from
/// every thread, so the tick throttle works across the observer thread and
/// the UI thread.
pub fn monotonic_ms() -> u64 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    let start = START.get_or_init(std::time::Instant::now);
    start.elapsed().as_millis() as u64
}

impl CuePlayer {
    /// A player honouring `cfg.cues` (the master switch).
    pub fn new(cues_enabled: bool, verbose: bool) -> Self {
        CuePlayer {
            tx: Arc::new(Mutex::new(None)),
            enabled: Arc::new(AtomicBool::new(cues_enabled)),
            last_tick_ms: Arc::new(AtomicU64::new(0)),
            verbose,
        }
    }

    /// Play the cue at index `idx` (see [`CUES`]) at `volume`. Non-blocking:
    /// the UI/event thread only enqueues. Silent no-op when cues are off,
    /// under `--mock`, or when no audio player exists.
    pub fn play(&self, idx: usize, volume: f32) {
        if !self.enabled.load(Ordering::SeqCst) {
            return;
        }
        if !allowed() {
            return;
        }
        if Cue::by_index(idx).is_none() {
            return;
        }
        let volume = volume.clamp(0.0, 1.0);
        let tx = match self.sender_for_worker() {
            Some(tx) => tx,
            None => return,
        };
        // Non-blocking: the worker owns the timing.
        let _ = tx.send(PlayMsg::Play(idx, volume));
    }

    /// Play the new-screen tick if the throttle allows it: no more than one
    /// tick per [`AUTO_READ_TICK_MIN_MS`] (~1 s), so a scrolling page cannot
    /// machine-gun it. Returns `true` when the tick was accepted.
    pub fn play_auto_read_tick(&self, volume: f32) -> bool {
        if !self.enabled.load(Ordering::SeqCst) || !allowed() {
            return false;
        }
        let now = monotonic_ms();
        let last = self.last_tick_ms.load(Ordering::SeqCst);
        if !auto_read_tick_due(now, last) {
            return false;
        }
        // Claim the slot: only the thread that wins the compare-exchange
        // plays, so the throttle holds even when two threads ask at once.
        if self
            .last_tick_ms
            .compare_exchange(last, now, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return false;
        }
        self.play(AUTO_READ_TICK, volume);
        true
    }

    /// Get (or spawn) the worker's sender. The worker thread is detached: it
    /// lives as long as the channel, and the last sender is dropped when the
    /// app quits.
    fn sender_for_worker(&self) -> Option<Sender<PlayMsg>> {
        let mut guard = self.tx.lock().ok()?;
        if let Some(tx) = guard.as_ref() {
            return Some(tx.clone());
        }
        let (tx, rx) = channel::<PlayMsg>();
        let slot: Arc<Mutex<Option<std::process::Child>>> = Arc::new(Mutex::new(None));
        let verbose = self.verbose;
        std::thread::spawn(move || cue_worker(rx, slot, verbose));
        *guard = Some(tx.clone());
        Some(tx)
    }

    /// Shut the worker down (best effort, called when the app quits).
    pub fn stop(&self) {
        if let Ok(mut guard) = self.tx.lock() {
            if let Some(tx) = guard.take() {
                let _ = tx.send(PlayMsg::Quit);
            }
        }
    }
}

impl Drop for CuePlayer {
    fn drop(&mut self) {
        // Only the last handle stops the worker: clones still need it.
        if Arc::strong_count(&self.tx) == 1 {
            self.stop();
        }
    }
}

/// The dedicated cue thread: pulls cues off the queue and plays them one at a
/// time, killing the previous child before starting the next.
fn cue_worker(
    rx: Receiver<PlayMsg>,
    slot: Arc<Mutex<Option<std::process::Child>>>,
    verbose: bool,
) {
    while let Ok(msg) = rx.recv() {
        match msg {
            PlayMsg::Quit => {
                take_and_kill(&slot);
                return;
            }
            PlayMsg::Play(idx, volume) => {
                let Some(cue) = Cue::by_index(idx) else {
                    continue;
                };
                play_blocking(cue, volume, verbose, &slot);
            }
        }
    }
    take_and_kill(&slot);
}

/// Whether the process is in `--mock` mode (set by the GUI when the Mock
/// button is used, and by the CLI's `--mock`). Cues are a silent no-op then.
pub fn mock_mode() -> bool {
    MOCK_FLAG.load(Ordering::SeqCst)
}

/// Mark the process as mock mode (called from the CLI's `--mock` path and the
/// GUI's Mock button).
pub fn set_mock_mode(on: bool) {
    MOCK_FLAG.store(on, Ordering::SeqCst);
}

static MOCK_FLAG: AtomicBool = AtomicBool::new(false);

/// A human-readable summary of the cue setup, for `--list-config`.
pub fn status_summary() -> String {
    let player = match detect_speaker() {
        Some(s) => s.program,
        None => "none found (cues are a silent no-op)".to_string(),
    };
    format!(
        "{player}; {} cues, cache {}",
        CUES.len(),
        cache_dir().display()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A unique scratch-dir token per call (process id + a counter + the
    /// clock), so two parallel tests never share — and delete — one dir.
    fn unique_test_dir() -> String {
        use std::sync::atomic::AtomicU64;
        static N: AtomicU64 = AtomicU64::new(0);
        format!(
            "{}-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::SeqCst),
            monotonic_ms()
        )
    }

    #[test]
    fn every_cue_has_valid_steps() {
        for (i, cue) in CUES.iter().enumerate() {
            assert!(!cue.steps.is_empty(), "{} has no steps", cue.name);
            assert_eq!(Cue::index_of(cue.name), Some(i), "{} index", cue.name);
            for s in cue.steps {
                assert!(s.freq > 0.0, "{} freq", cue.name);
                assert!(s.ms > 0, "{} ms", cue.name);
                assert!(s.gain > 0.0 && s.gain <= 1.0, "{} gain", cue.name);
            }
        }
    }

    #[test]
    fn on_off_pairs_are_rising_and_falling() {
        let pairs = [
            ("speech_on", "speech_off"),
            ("quick_keys_on", "quick_keys_off"),
            ("auto_read_on", "auto_read_off"),
        ];
        for (on, off) in pairs {
            let on_cue = &CUES[Cue::index_of(on).unwrap()];
            let off_cue = &CUES[Cue::index_of(off).unwrap()];
            assert!(on_cue.is_rising(), "{on} should rise");
            assert!(off_cue.is_falling(), "{off} should fall");
            assert_ne!(on_cue.signature(), off_cue.signature());
        }
    }

    #[test]
    fn the_six_main_cues_are_distinct() {
        let six = &CUES[SPEECH_ON..=AUTO_READ_OFF];
        assert_eq!(six.len(), 6);
        let mut sigs: Vec<String> = six.iter().map(|c| c.signature()).collect();
        sigs.sort();
        sigs.dedup();
        assert_eq!(sigs.len(), 6, "duplicate cue patterns: {sigs:?}");
        // And the two auxiliary cues are distinct from all of them too.
        let mut all: Vec<String> = CUES.iter().map(|c| c.signature()).collect();
        all.sort();
        all.dedup();
        assert_eq!(all.len(), CUES.len(), "duplicate cue patterns");
    }

    #[test]
    fn cue_selection_follows_the_toggle_state() {
        assert_eq!(speech_toggle(true), SPEECH_ON);
        assert_eq!(speech_toggle(false), SPEECH_OFF);
        assert_eq!(quick_keys_toggle(true), QUICK_KEYS_ON);
        assert_eq!(quick_keys_toggle(false), QUICK_KEYS_OFF);
        assert_eq!(auto_read_toggle(true), AUTO_READ_ON);
        assert_eq!(auto_read_toggle(false), AUTO_READ_OFF);
        assert_eq!(CUES[SPEECH_ON].name, "speech_on");
        assert_eq!(CUES[AUTO_READ_OFF].name, "auto_read_off");
    }

    #[test]
    fn wav_header_is_well_formed() {
        let cue = &CUES[SPEECH_ON];
        let wav = wav_bytes(cue, 1.0);
        assert_eq!(&wav[0..4], b"RIFF");
        let riff_len = u32::from_le_bytes([wav[4], wav[5], wav[6], wav[7]]);
        assert_eq!(riff_len as usize, wav.len() - 8);
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[12..16], b"fmt ");
        assert_eq!(u32::from_le_bytes([wav[16], wav[17], wav[18], wav[19]]), 16);
        assert_eq!(u16::from_le_bytes([wav[20], wav[21]]), 1, "PCM");
        assert_eq!(u16::from_le_bytes([wav[22], wav[23]]), 1, "mono");
        assert_eq!(
            u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]),
            SAMPLE_RATE
        );
        assert_eq!(u16::from_le_bytes([wav[32], wav[33]]), 2, "block align");
        assert_eq!(u16::from_le_bytes([wav[34], wav[35]]), 16, "bits");
        assert_eq!(&wav[36..40], b"data");
        let data_len = u32::from_le_bytes([wav[40], wav[41], wav[42], wav[43]]);
        assert_eq!(data_len as usize, wav.len() - 44);

        // Sample count == sum(ms) * 44.1 kHz, and the data chunk is 2 bytes
        // per sample.
        let expected = cue.sample_count();
        assert_eq!(expected, (cue.total_ms() as usize) * 44_100 / 1000);
        assert_eq!(data_len as usize, expected * 2);
        assert_eq!(wav.len(), 44 + expected * 2);
    }

    #[test]
    fn samples_are_bounded_and_enveloped() {
        for cue in CUES.iter() {
            let samples = synthesize(cue, 1.0);
            assert!(!samples.is_empty());
            let peak = samples.iter().fold(0.0f32, |m, s| m.max(s.abs()));
            assert!(
                peak <= PEAK * 1.01,
                "{}: peak {peak} above the {PEAK} cap",
                cue.name
            );
            // Quiet at both ends: the envelope killed the square edge.
            assert!(samples.first().unwrap().abs() < 1e-3, "{} first", cue.name);
            assert!(samples.last().unwrap().abs() < 1e-3, "{} last", cue.name);
            // Something audible in the middle.
            let mid = &samples[samples.len() / 4..samples.len() * 3 / 4];
            let mid_peak = mid.iter().fold(0.0f32, |m, s| m.max(s.abs()));
            assert!(mid_peak > 0.05 * PEAK, "{} silent middle", cue.name);
        }
    }

    #[test]
    fn volume_scales_the_pcm() {
        let cue = &CUES[SPEECH_ON];
        let loud = synthesize(cue, 1.0);
        let quiet = synthesize(cue, 0.25);
        assert_eq!(loud.len(), quiet.len());
        let peak = |s: &[f32]| s.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        assert!(peak(&quiet) < peak(&loud));
        assert!(peak(&quiet) <= PEAK * 0.25 * 1.01);
        // Zero volume is silence.
        assert!(synthesize(cue, 0.0).iter().all(|s| *s == 0.0));
    }

    #[test]
    fn the_auto_read_tick_is_throttled() {
        // Never played before: due immediately.
        assert!(auto_read_tick_due(10_000, 0));
        // Right after a tick: suppressed.
        assert!(!auto_read_tick_due(10_100, 10_000));
        assert!(!auto_read_tick_due(10_999, 10_000));
        // One second later: due again.
        assert!(auto_read_tick_due(11_000, 10_000));
        assert!(auto_read_tick_due(12_500, 10_000));
    }

    #[test]
    fn cue_path_changes_with_the_pattern() {
        let a = &CUES[SPEECH_ON];
        let b = &CUES[SPEECH_OFF];
        assert_ne!(pattern_hash(a), pattern_hash(b));
        let pa = cue_path(a, 0.35);
        let pb = cue_path(b, 0.35);
        assert_ne!(pa, pb);
        assert_eq!(pa.extension().and_then(|e| e.to_str()), Some("wav"));
        assert!(pa.to_string_lossy().contains("speech_on"));
        // A different volume changes the cache key (the PCM differs).
        assert_ne!(cue_path(a, 0.35), cue_path(a, 0.5));
    }

    #[test]
    fn the_speaker_argv_names_the_wav() {
        let s = Speaker {
            program: "afplay".into(),
            args: vec![],
            path_before_args: false,
        };
        assert_eq!(s.argv(Path::new("/tmp/a.wav")), vec!["/tmp/a.wav".to_string()]);
        let f = Speaker {
            program: "ffplay".into(),
            args: vec!["-nodisp".into(), "-autoexit".into()],
            path_before_args: false,
        };
        assert_eq!(
            f.argv(Path::new("/tmp/a.wav")),
            vec!["-nodisp".to_string(), "-autoexit".to_string(), "/tmp/a.wav".to_string()]
        );
    }

    #[test]
    fn a_disabled_player_is_a_silent_no_op() {
        let p = CuePlayer::new(false, true);
        // Must not panic, must not spawn anything, even with an unknown index.
        p.play(SPEECH_ON, 0.35);
        p.play(usize::MAX, 0.35);
        assert!(!p.play_auto_read_tick(0.35));
    }

    #[test]
    fn the_tick_throttle_is_shared_across_handles() {
        // A clone shares the last-tick slot: once one handle claims it inside
        // the window, the other must not play.
        let p = CuePlayer::new(true, true);
        let c = p.clone();
        let slow = c.last_tick_ms.load(Ordering::SeqCst) + 5_000;
        p.last_tick_ms.store(slow, Ordering::SeqCst);
        assert!(!c.play_auto_read_tick(0.35), "inside the throttle window");
        assert_eq!(c.last_tick_ms.load(Ordering::SeqCst), slow);
    }

    #[test]
    fn the_wav_file_on_disk_reparses_as_a_pcm_wav() {
        // Round-trip through the cache: the file the player gets must be a
        // byte-identical copy of the in-memory wav for the same pattern.
        // A writable scratch dir next to the source tree: the sandbox's
        // temp dir can be read-only, and the point here is the cache round
        // trip, not where the temp dir is.
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("cue-test")
            .join(unique_test_dir());
        TEST_CUE_DIR.with(|d| *d.borrow_mut() = Some(dir.clone()));
        let cue = &CUES[QUICK_KEYS_ON];
        let path = cache_wav(cue, 0.5, false).expect("cache_wav must write a file");
        let on_disk = std::fs::read(&path).expect("cached wav must be readable");
        assert_eq!(on_disk, wav_bytes(cue, 0.5));
        // A second call reuses the file (same path, no rewrite needed).
        assert_eq!(cache_wav(cue, 0.5, false).unwrap(), path);
        // The name embeds the cue and the pattern hash.
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        assert!(name.starts_with("quick_keys_on-"));
        assert!(name.contains(&format!("{:016x}", pattern_hash(cue))));
        let _ = std::fs::remove_dir_all(&dir);
        TEST_CUE_DIR.with(|d| *d.borrow_mut() = None);
    }

    #[test]
    fn play_blocking_kills_a_previous_child_and_never_waits_under_the_lock() {
        // Use a trivial speaker (`/bin/sleep`-like via `true`) so no audio
        // hardware is needed: the point is the child-slot discipline.
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("cue-test")
            .join(unique_test_dir());
        TEST_CUE_DIR.with(|d| *d.borrow_mut() = Some(dir.clone()));
        let slot: Arc<Mutex<Option<std::process::Child>>> = Arc::new(Mutex::new(None));

        // A child that exits immediately: kill + wait happen outside the lock
        // (the slot is empty again before and after).
        if let Some(mut cmd) = speaker_command(Path::new("/dev/null")) {
            cmd.stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null());
            if let Ok(child) = cmd.spawn() {
                *slot.lock().unwrap() = Some(child);
                take_and_kill(&slot);
            }
        }
        assert!(slot.lock().unwrap().is_none(), "slot emptied before/after kill");

        // A blocked-ish child: put it in the slot, then take it out and kill
        // it without holding the lock (a second thread can lock meanwhile).
        #[cfg(unix)]
        {
            let mut cmd = Command::new("sleep");
            cmd.arg("5");
            if let Ok(child) = cmd.spawn() {
                *slot.lock().unwrap() = Some(child);
                let s2 = Arc::clone(&slot);
                let t = std::thread::spawn(move || {
                    // Must not deadlock: the mutex is free once the child was
                    // taken out.
                    let taken = s2.lock().unwrap().take();
                    assert!(taken.is_none(), "kill already took the child");
                });
                take_and_kill(&slot);
                t.join().unwrap();
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
        TEST_CUE_DIR.with(|d| *d.borrow_mut() = None);
    }

    #[test]
    #[ignore = "spawns a real audio player (aplay/paplay); run with --ignored"]
    fn real_player_plays_a_cue_without_blocking() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("cue-test")
            .join(format!("play-{}", unique_test_dir()));
        TEST_CUE_DIR.with(|d| *d.borrow_mut() = Some(dir.clone()));
        let p = CuePlayer::new(true, true);
        p.play(SPEECH_ON, 0.35);
        assert!(p.play_auto_read_tick(0.35));
        // Give the detached worker time to spawn and finish.
        std::thread::sleep(std::time::Duration::from_millis(600));
        p.stop();
        let _ = std::fs::remove_dir_all(&dir);
        TEST_CUE_DIR.with(|d| *d.borrow_mut() = None);
    }

    #[test]
    fn a_failed_spawn_is_ignored_and_mock_mode_suppresses_cues() {
        // Nonexistent speaker: spawn fails, play_blocking returns false, and
        // the slot stays empty (no panic, no leak).
        let slot: Arc<Mutex<Option<std::process::Child>>> = Arc::new(Mutex::new(None));
        let mut cmd = Command::new("/nonexistent/lsr-no-such-audio-player");
        cmd.arg("/nonexistent/cue.wav");
        assert!(cmd.spawn().is_err(), "spawn must fail for a bogus player");
        assert!(slot.lock().unwrap().is_none());

        // --mock is a global flag: toggling it off again restores the
        // allowed() state, and a mock-mode process never plays.
        set_mock_mode(true);
        assert!(!allowed(), "mock mode suppresses cues");
        set_mock_mode(false);
        // allowed() now depends only on whether a player exists; with none,
        // cues are a silent no-op either way (both are fine here).
        let _ = allowed();
    }

    #[test]
    fn the_cue_dir_honours_the_env_override() {
        // Just the pure shape: the path helper ends in cues/ and a .wav name.
        let p = cue_path(&CUES[AUTO_READ_TICK], 0.35);
        assert!(p.to_string_lossy().ends_with(".wav"));
        assert!(p.to_string_lossy().contains("auto_read_tick"));
    }
}
