"""
🎧 Audio Forwarder v8 PRO
Multi-account • Button UI • Clear & Loud voice engine

Setup:
    pip install -U kurigram py-tgcalls numpy scipy tgcrypto
    (coloured buttons need a recent Kurigram / Pyrofork build)

Env vars:
    API_ID, API_HASH, BOT_TOKEN, OWNER_ID      (required)
    STRING_SESSION                             (optional: main account)
    RECORD_GROUP                               (optional: default source chat id)
"""
import asyncio
import html
import json
import logging
import math
import os
import re
import time
import warnings
from typing import Dict, List, Optional

import numpy as np

warnings.filterwarnings("ignore")

try:
    from scipy.signal import lfilter, sosfilt
    SCIPY_OK = True
except ImportError:  # the engine still runs, just without EQ / damping filters
    SCIPY_OK = False

# ==================== CONFIG ====================
API_ID = int(os.getenv("API_ID", "0") or 0)
API_HASH = os.getenv("API_HASH", "")
BOT_TOKEN = os.getenv("BOT_TOKEN", "")
OWNER_ID = int(os.getenv("OWNER_ID", "0") or 0)
MAIN_SESSION = os.getenv("STRING_SESSION", "")
DEFAULT_SOURCE = int(os.getenv("RECORD_GROUP", "0") or 0)

# NOTE: in py-tgcalls 2.x AudioParameters(bitrate=...) is the SAMPLE RATE (48000),
# not kbps. The old value 512000 was wrong and made voice unclear.
SAMPLE_RATE = int(os.getenv("SAMPLE_RATE", "48000"))
CHANNELS = int(os.getenv("CHANNELS", "2"))

# MongoDB (optional). If MONGO_URI is set, accounts + settings live in MongoDB instead of files.
MONGO_URI = os.getenv("MONGO_URI", "")
MONGO_DB = os.getenv("MONGO_DB", "audio_forwarder")
ENCRYPT_KEY = os.getenv("ENCRYPT_KEY", "")     # optional secret: encrypts saved login sessions

# Persistent folder: on Railway attach a Volume and set DATA_DIR=/data
DATA_DIR = os.getenv("DATA_DIR") or os.getenv("RAILWAY_VOLUME_MOUNT_PATH") or "."
os.makedirs(DATA_DIR, exist_ok=True)
STATE_FILE = os.path.join(DATA_DIR, "state_v8.json")
ACCOUNTS_FILE = os.path.join(DATA_DIR, "accounts_v8.json")

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("audiofwd")
logging.getLogger("pyrogram").setLevel(logging.WARNING)
logging.getLogger("pytgcalls").setLevel(logging.WARNING)
logging.getLogger("ntgcalls").setLevel(logging.WARNING)

# ==================== AUDIO SETTINGS ====================
AUDIO_VER = 3           # bump when defaults change so old saved settings don't override them

DEFAULT_AUDIO = {
    "volume": 170,      # % loudness on top of Auto Loudness (100 = unchanged)
    "agc": 4,           # Auto Loudness 0 off .. 5 loudest: lifts quiet voices to one strong level
    "clarity": 5,       # dB presence boost + mud cut + rumble filter (0 = off)
    "denoise": 1,       # 0 off, 1 light, 2 medium, 3 strong noise gate
    "compress": 3,      # 0 off .. 5 strongest (evens out loudness)
    "bass": 0,          # dB
    "treble": 2,        # dB
    "limiter": True,    # clean peak limiter (no crackle at high volume)
    "echo": 0,          # 0-100 (0 = off)
    "echo_delay": 120,  # ms
    "reverb": 0,        # 0-100
    "overdrive": 0,     # 0-100
    "width": 0,         # -100..100 stereo width
}

# name -> (min, max, step, unit, label)
AUDIO_LIMITS = {
    "volume": (0, 600, 10, "%", "🔊 Loudness"),
    "agc": (0, 5, 1, "", "🤖 Auto Loudness"),
    "clarity": (0, 10, 1, " dB", "🎙 Clarity"),
    "denoise": (0, 3, 1, "", "🧹 Denoise"),
    "compress": (0, 5, 1, "", "📈 Compressor"),
    "bass": (0, 15, 1, " dB", "🎸 Bass"),
    "treble": (0, 15, 1, " dB", "✨ Treble"),
    "echo": (0, 100, 5, "%", "🔁 Echo"),
    "echo_delay": (20, 2000, 20, " ms", "⏱ Echo delay"),
    "reverb": (0, 100, 5, "%", "🏛 Reverb"),
    "overdrive": (0, 100, 5, "%", "🔥 Overdrive"),
    "width": (-100, 100, 10, "", "↔️ Stereo width"),
}

PRESETS = {
    "clear": ("🎙 Clear Voice", {"volume": 170, "agc": 4, "clarity": 5, "denoise": 2, "compress": 3,
                                  "bass": 0, "treble": 2, "echo": 0, "reverb": 0, "overdrive": 0, "width": 0}),
    "loud": ("🔊 Loud", {"volume": 250, "agc": 5, "clarity": 6, "denoise": 1, "compress": 4,
                          "bass": 3, "treble": 3, "echo": 0, "reverb": 0, "overdrive": 0, "width": 0}),
    "extreme": ("🔥 Extreme", {"volume": 380, "agc": 5, "clarity": 6, "denoise": 1, "compress": 5,
                                "bass": 5, "treble": 4, "echo": 0, "reverb": 0, "overdrive": 10, "width": 0}),
    "bass": ("🎸 Bass Boost", {"volume": 190, "agc": 4, "clarity": 3, "denoise": 1, "compress": 3,
                                "bass": 10, "treble": 1, "echo": 0, "reverb": 0, "overdrive": 0, "width": 0}),
    "hall": ("🏛 Echo Hall", {"volume": 175, "agc": 4, "clarity": 4, "denoise": 1, "compress": 3,
                               "bass": 1, "treble": 1, "echo": 25, "echo_delay": 180, "reverb": 35,
                               "overdrive": 0, "width": 40}),
    "flat": ("♻️ Flat / Reset", dict(DEFAULT_AUDIO, volume=100, agc=0, clarity=0, denoise=0, compress=0,
                                      bass=0, treble=0)),
}

audio_config: Dict = dict(DEFAULT_AUDIO)


def clamp_setting(name: str, value):
    lo, hi, _, _, _ = AUDIO_LIMITS[name]
    return max(lo, min(hi, value))


# ==================== DSP HELPERS ====================
def _db(x: float) -> float:
    return 20.0 * math.log10(max(x, 1e-9))


def biquad_sos(kind: str, f0: float, gain_db: float = 0.0, q: float = 0.707, sr: int = SAMPLE_RATE):
    """RBJ audio-EQ-cookbook biquad -> one SOS row [b0 b1 b2 1 a1 a2]."""
    f0 = min(max(f0, 10.0), sr * 0.45)
    a_lin = 10 ** (gain_db / 40.0)
    w0 = 2 * math.pi * f0 / sr
    cs, sn = math.cos(w0), math.sin(w0)
    alpha = sn / (2 * q)
    if kind == "peak":
        b0, b1, b2 = 1 + alpha * a_lin, -2 * cs, 1 - alpha * a_lin
        a0, a1, a2 = 1 + alpha / a_lin, -2 * cs, 1 - alpha / a_lin
    elif kind == "lowshelf":
        s = 2 * math.sqrt(a_lin) * alpha
        b0 = a_lin * ((a_lin + 1) - (a_lin - 1) * cs + s)
        b1 = 2 * a_lin * ((a_lin - 1) - (a_lin + 1) * cs)
        b2 = a_lin * ((a_lin + 1) - (a_lin - 1) * cs - s)
        a0 = (a_lin + 1) + (a_lin - 1) * cs + s
        a1 = -2 * ((a_lin - 1) + (a_lin + 1) * cs)
        a2 = (a_lin + 1) + (a_lin - 1) * cs - s
    elif kind == "highshelf":
        s = 2 * math.sqrt(a_lin) * alpha
        b0 = a_lin * ((a_lin + 1) + (a_lin - 1) * cs + s)
        b1 = -2 * a_lin * ((a_lin - 1) + (a_lin + 1) * cs)
        b2 = a_lin * ((a_lin + 1) + (a_lin - 1) * cs - s)
        a0 = (a_lin + 1) - (a_lin - 1) * cs + s
        a1 = 2 * ((a_lin - 1) - (a_lin + 1) * cs)
        a2 = (a_lin + 1) - (a_lin - 1) * cs - s
    elif kind == "highpass":
        b0, b1, b2 = (1 + cs) / 2, -(1 + cs), (1 + cs) / 2
        a0, a1, a2 = 1 + alpha, -2 * cs, 1 - alpha
    else:
        raise ValueError(kind)
    return [b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]


def ramp(prev: float, new: float, n: int) -> np.ndarray:
    """Smooth gain change across a frame -> no clicks."""
    if abs(new - prev) < 1e-4:
        return np.full((n, 1), new, dtype=np.float32)
    return np.linspace(prev, new, n, dtype=np.float32).reshape(-1, 1)


class RingDelay:
    """Vectorised feedback delay line (echo / reverb comb)."""

    def __init__(self, n_samples: int, ch: int, damp: float = 0.0):
        self.n = max(1, int(n_samples))
        self.buf = np.zeros((self.n, ch), dtype=np.float32)
        self.i = 0
        self.damp = damp
        self.zi = np.zeros((1, ch), dtype=np.float32)

    def process(self, x: np.ndarray, feedback: float) -> np.ndarray:
        out = np.empty_like(x)
        pos, total = 0, len(x)
        while pos < total:
            m = min(total - pos, self.n - self.i)
            d = self.buf[self.i:self.i + m]
            if self.damp > 0 and SCIPY_OK:
                d, self.zi = lfilter([1 - self.damp], [1, -self.damp], d, axis=0, zi=self.zi)
            y = x[pos:pos + m] + d * feedback
            np.clip(y, -40000, 40000, out=y)
            self.buf[self.i:self.i + m] = y
            out[pos:pos + m] = y
            self.i = (self.i + m) % self.n
            pos += m
        return out


class AudioProcessor:
    """
    Stateful pipeline - one instance per account stream.
    Order: mix -> EQ/clarity -> denoise -> auto-loudness -> compress -> volume -> drive -> echo/reverb -> width -> limiter
    """

    COMB_MS = (29.7, 37.1, 41.1, 43.7)

    def __init__(self, cfg: Dict):
        self.cfg = cfg
        self.ch = CHANNELS
        self._reset_state()

    def _reset_state(self):
        self._eq_sig = None
        self._sos = None
        self._zi = None
        self.gate_gain = 1.0
        self.comp_gain = 1.0
        self.agc_p = None
        self.agc_db = 0.0
        self.lim_gain = 1.0
        self.vol_prev = None
        self.echo_line: Optional[RingDelay] = None
        self.echo_len = 0
        self.combs: List[RingDelay] = []

    # ---------- helpers ----------
    def _eq(self, x: np.ndarray, c: Dict) -> np.ndarray:
        if not SCIPY_OK:
            return x
        sig = (c["clarity"], c["bass"], c["treble"], x.shape[1])
        if sig != self._eq_sig:
            rows = []
            if c["clarity"] > 0 or c["denoise"] > 0:
                rows.append(biquad_sos("highpass", 85, q=0.707))
            if c["clarity"] > 0:
                rows.append(biquad_sos("peak", 260, -min(c["clarity"] * 0.5, 4), q=1.0))   # mud cut
                rows.append(biquad_sos("peak", 3200, c["clarity"], q=0.9))                 # presence
                rows.append(biquad_sos("highshelf", 7500, c["clarity"] * 0.4, q=0.7))      # air
            if c["bass"] > 0:
                rows.append(biquad_sos("lowshelf", 110, c["bass"], q=0.7))
            if c["treble"] > 0:
                rows.append(biquad_sos("highshelf", 4500, c["treble"], q=0.7))
            self._sos = np.array(rows, dtype=np.float64) if rows else None
            self._zi = np.zeros((len(rows), 2, x.shape[1])) if rows else None
            self._eq_sig = sig
        if self._sos is None:
            return x
        y, self._zi = sosfilt(self._sos, x.astype(np.float64), axis=0, zi=self._zi)
        return y.astype(np.float32)

    def _gate(self, x: np.ndarray, level: int) -> np.ndarray:
        thr = (None, -58.0, -50.0, -42.0)[level]
        if thr is None:
            self.gate_gain = 1.0
            return x
        rms = float(np.sqrt(np.mean(np.square(x)))) / 32768.0
        target = 1.0 if _db(rms) > thr else 0.12
        prev = self.gate_gain
        new = prev + (target - prev) * (0.7 if target > prev else 0.12)   # open fast, close slow
        self.gate_gain = new
        return x * ramp(prev, new, len(x))

    def _agc(self, x: np.ndarray, level: int) -> np.ndarray:
        """Auto Loudness: lifts quiet voices (and tames loud ones) to one steady strong level.
        Never boosts silence/noise - the gain is held while nobody is speaking."""
        if level <= 0:
            self.agc_db = 0.0
            self.agc_p = None
            return x
        target = (None, -22.0, -20.0, -18.0, -16.0, -14.0)[level]
        p = float(np.mean(np.square(x)))
        self.agc_p = p if self.agc_p is None else 0.6 * self.agc_p + 0.4 * p
        rms_db = 10.0 * math.log10(max(self.agc_p, 1e-9)) - 90.31      # dBFS (20*log10(32768))
        prev_db = self.agc_db
        if rms_db > -52.0:                                              # speech present
            desired = max(-9.0, min(30.0, target - rms_db))
            self.agc_db += (desired - prev_db) * (0.5 if desired < prev_db else 0.07)   # fast down, slow up
        return x * ramp(10 ** (prev_db / 20.0), 10 ** (self.agc_db / 20.0), len(x))

    def _compress(self, x: np.ndarray, strength: int) -> np.ndarray:
        if strength <= 0:
            self.comp_gain = 1.0
            return x
        ratio = (1, 2.0, 3.0, 4.0, 6.0, 10.0)[strength]
        thr_db = -30.0 + strength * 1.5
        makeup_db = 2.0 * strength
        rms = float(np.sqrt(np.mean(np.square(x)))) / 32768.0
        lvl = _db(rms)
        red = (thr_db - lvl) * (1 - 1 / ratio) if lvl > thr_db else 0.0
        target = 10 ** ((red + makeup_db) / 20.0)
        prev = self.comp_gain
        new = prev + (target - prev) * (0.6 if target < prev else 0.08)   # fast attack, slow release
        self.comp_gain = new
        return x * ramp(prev, new, len(x))

    def _volume(self, x: np.ndarray, vol: int) -> np.ndarray:
        g = vol / 100.0
        prev = g if self.vol_prev is None else self.vol_prev
        self.vol_prev = g
        return x * ramp(prev, g, len(x))

    @staticmethod
    def _drive(x: np.ndarray, amount: int) -> np.ndarray:
        if amount <= 0:
            return x
        drive = 1.0 + amount / 12.0
        wet = np.tanh(x / 32768.0 * drive) / math.tanh(drive) * 32768.0
        mix = min(1.0, amount / 60.0)
        return x * (1 - mix) + wet * mix

    def _echo(self, x: np.ndarray, level: int, delay_ms: int) -> np.ndarray:
        if level <= 0:
            self.echo_line = None
            return x
        n = int(SAMPLE_RATE * delay_ms / 1000)
        if self.echo_line is None or self.echo_len != n or self.echo_line.buf.shape[1] != x.shape[1]:
            self.echo_line = RingDelay(n, x.shape[1])
            self.echo_len = n
        return self.echo_line.process(x, min(0.85, level / 100.0 * 0.85))

    def _reverb(self, x: np.ndarray, level: int) -> np.ndarray:
        if level <= 0:
            self.combs = []
            return x
        if not self.combs or self.combs[0].buf.shape[1] != x.shape[1]:
            self.combs = [RingDelay(SAMPLE_RATE * ms / 1000, x.shape[1], damp=0.35) for ms in self.COMB_MS]
        fb = 0.70 + 0.20 * level / 100.0
        wet = sum(c.process(x, fb) - x for c in self.combs) / len(self.combs)
        return x + wet * min(0.9, 0.25 + level / 130.0)

    @staticmethod
    def _width(x: np.ndarray, width: int) -> np.ndarray:
        if width == 0 or x.shape[1] != 2:
            return x
        mid = (x[:, 0] + x[:, 1]) * 0.5
        side = (x[:, 0] - x[:, 1]) * 0.5 * max(0.0, 1.0 + width / 100.0)
        return np.stack([mid + side, mid - side], axis=1)

    def _limit(self, x: np.ndarray, enabled: bool) -> np.ndarray:
        ceiling = 30500.0
        if enabled:
            peak = float(np.max(np.abs(x))) if len(x) else 0.0
            target = min(1.0, ceiling / peak) if peak > 0 else 1.0
            prev = self.lim_gain
            new = target if target < prev else prev + (target - prev) * 0.08
            self.lim_gain = new
            x = x * ramp(prev, new, len(x))
        # soft knee catches any left-over overshoot - rounded, never harsh crackle
        knee = 26000.0
        a = np.abs(x)
        over = a > knee
        if np.any(over):
            span = 32760.0 - knee
            x = np.where(over, np.sign(x) * (knee + span * np.tanh((a - knee) / span)), x)
        return x

    # ---------- public ----------
    def process(self, mixed: np.ndarray, ch: int) -> np.ndarray:
        """mixed: float32 interleaved samples (int16 scale). Returns int16 interleaved bytes-ready array."""
        if ch != self.ch:
            self.ch = ch
            self._reset_state()
        c = self.cfg
        n = (len(mixed) // ch) * ch
        x = mixed[:n].reshape(-1, ch).astype(np.float32)
        if len(x) == 0:
            return mixed.astype(np.int16)

        x = self._eq(x, c)
        x = self._gate(x, int(c["denoise"]))
        x = self._agc(x, int(c["agc"]))
        x = self._compress(x, int(c["compress"]))
        x = self._volume(x, c["volume"])
        x = self._drive(x, c["overdrive"])
        x = self._echo(x, c["echo"], c["echo_delay"])
        x = self._reverb(x, c["reverb"])
        x = self._width(x, c["width"])
        x = self._limit(x, bool(c["limiter"]))
        return np.clip(x, -32768, 32767).astype(np.int16).reshape(-1)


def mix_frames(frames) -> Optional[np.ndarray]:
    """Sum every speaker (real mixing - no more /N volume drop)."""
    acc = None
    for f in frames:
        try:
            s = np.frombuffer(f.frame, dtype=np.int16).astype(np.float32)
        except Exception:
            continue
        if acc is None:
            acc = s
        elif len(s) == len(acc):
            acc += s
    return acc

# ==================== TELEGRAM LIBS ====================
from pyrogram import Client, filters
from pyrogram.enums import ParseMode
from pyrogram.errors import (
    ApiIdInvalid,
    BadRequest,
    FloodWait,
    InviteRequestSent,
    MessageNotModified,
    PasswordHashInvalid,
    PhoneCodeEmpty,
    PhoneCodeExpired,
    PhoneCodeInvalid,
    PhoneNumberBanned,
    PhoneNumberInvalid,
    SessionPasswordNeeded,
    UserAlreadyParticipant,
)
from pyrogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message, User

from pytgcalls import PyTgCalls, idle
from pytgcalls import filters as pytg_filters
from pytgcalls.exceptions import NoActiveGroupCall
from pytgcalls.types import Device, Direction, ExternalMedia, MediaStream, RecordStream, StreamFrames
from pytgcalls.types.raw import AudioParameters

AUDIO_PARAMETERS = AudioParameters(bitrate=SAMPLE_RATE, channels=CHANNELS)

bot_app = Client("bot_v8", api_id=API_ID, api_hash=API_HASH, bot_token=BOT_TOKEN,
                 parse_mode=ParseMode.HTML, workdir=DATA_DIR, in_memory=bool(MONGO_URI))

BOT_START = time.time()
approved_users: set = set()
default_source: int = DEFAULT_SOURCE
panel_video: Dict = {"file_id": None, "kind": "video", "spoiler": False}   # banner shown on every panel


# ==================== PERSISTENCE (MongoDB or files) ====================
import base64
import hashlib

_fernet = None
if ENCRYPT_KEY:
    try:
        from cryptography.fernet import Fernet
        _fernet = Fernet(base64.urlsafe_b64encode(hashlib.sha256(ENCRYPT_KEY.encode()).digest()))
    except Exception as e:
        logger.error(f"ENCRYPT_KEY set but 'cryptography' is not installed: {e}")


def enc_session(s: Optional[str]) -> Optional[str]:
    if not s or _fernet is None or s.startswith("enc:"):
        return s
    return "enc:" + _fernet.encrypt(s.encode()).decode()


def dec_session(s: Optional[str]) -> Optional[str]:
    if not s or not s.startswith("enc:"):
        return s
    if _fernet is None:
        raise RuntimeError("Saved sessions are encrypted - set the same ENCRYPT_KEY as before")
    return _fernet.decrypt(s[4:].encode()).decode()


_mongo_col = None
_mongo_cache: Dict[str, dict] = {}
_pending_writes: Dict[str, dict] = {}
_flusher: Optional[asyncio.Task] = None
FILES = {"state": STATE_FILE, "accounts": ACCOUNTS_FILE}


async def mongo_init():
    """Connect + preload everything. Raises on failure (never silently falls back to files)."""
    global _mongo_col
    if not MONGO_URI:
        return
    from motor.motor_asyncio import AsyncIOMotorClient
    client = AsyncIOMotorClient(MONGO_URI, serverSelectionTimeoutMS=10000)
    await client.admin.command("ping")
    _mongo_col = client[MONGO_DB]["store"]
    async for d in _mongo_col.find({}):
        _mongo_cache[d["_id"]] = d["data"]
    logger.info(f"MongoDB connected ({MONGO_DB}) - {len(_mongo_cache)} document(s) loaded")


def _read(name: str) -> Optional[dict]:
    if _mongo_col is not None and name in _mongo_cache:
        return _mongo_cache[name]
    try:                                   # file (also used to migrate old file data into Mongo)
        with open(FILES[name]) as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def _write_file(path: str, data: dict):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    try:
        os.chmod(tmp, 0o600)           # sessions are secrets
    except OSError:
        pass
    os.replace(tmp, path)


async def _flush_loop():
    while _pending_writes:
        name = next(iter(_pending_writes))
        data = _pending_writes.pop(name)
        try:
            await _mongo_col.replace_one({"_id": name}, {"_id": name, "data": data}, upsert=True)
        except Exception as e:
            logger.error(f"MongoDB write failed ({name}): {e} - retrying")
            _pending_writes.setdefault(name, data)
            await asyncio.sleep(3)


async def flush_now():
    """Wait until every pending write is stored (used before restart / shutdown)."""
    global _flusher
    if _mongo_col is None:
        return
    if _flusher is None or _flusher.done():
        _flusher = asyncio.ensure_future(_flush_loop())
    try:
        await asyncio.wait_for(_flusher, timeout=15)
    except Exception:
        pass


def _persist(name: str, data: dict):
    global _flusher
    if _mongo_col is None:
        _write_file(FILES[name], data)
        return
    _mongo_cache[name] = data
    _pending_writes[name] = data
    if _flusher is None or _flusher.done():
        _flusher = asyncio.ensure_future(_flush_loop())


def save_state():
    try:
        _persist("state", {
            "approved": sorted(approved_users),
            "default_source": default_source,
            "audio": dict(audio_config),
            "audio_ver": AUDIO_VER,
            "video": dict(panel_video),
        })
    except Exception as e:
        logger.error(f"save_state: {e}")


def load_state():
    global default_source
    try:
        d = _read("state")
        if not d:
            return
        approved_users.update(int(x) for x in d.get("approved", []))
        default_source = int(d.get("default_source") or default_source or 0)
        if d.get("audio_ver") == AUDIO_VER:          # older saved audio settings are dropped on purpose
            for k, v in (d.get("audio") or {}).items():
                if k in audio_config:
                    audio_config[k] = v
        if isinstance(d.get("video"), dict):
            panel_video.update(d["video"])
    except Exception as e:
        logger.error(f"load_state: {e}")


# ==================== ACCOUNT ====================
ACCOUNTS: Dict[str, "Account"] = {}


class Account:
    """One userbot account. Works exactly like the original main account:
    joins the source voice chat, records it, and forwards the processed audio to every target."""

    def __init__(self, d: dict):
        self.id = str(d["id"])
        self.owner_id = int(d["owner_id"])
        self.name = d.get("name") or self.id
        self.phone = d.get("phone", "")
        self.session = dec_session(d.get("session"))   # None -> uses STRING_SESSION env (main account)
        self.source = int(d.get("source") or default_source or 0)
        self.targets: List[int] = [int(x) for x in d.get("targets", [])]
        self.muted = bool(d.get("muted", False))
        self.auto = bool(d.get("auto", False))      # resume live after bot restart
        self.app: Optional[Client] = None
        self.calls: Optional[PyTgCalls] = None
        self.online = False
        self.live = False
        self.error: Optional[str] = None
        self.joined: set = set()
        self.proc = AudioProcessor(audio_config)
        self.lock = asyncio.Lock()
        self.busy = asyncio.Lock()

    # ----- persistence -----
    def to_dict(self) -> dict:
        return {
            "id": self.id, "owner_id": self.owner_id, "name": self.name, "phone": self.phone,
            "session": enc_session(self.session), "source": self.source, "targets": self.targets,
            "muted": self.muted, "auto": self.auto,
        }

    @property
    def label(self) -> str:
        return self.name if len(self.name) <= 18 else self.name[:17] + "…"

    @property
    def state_icon(self) -> str:
        return "🟢" if self.live else ("🟡" if self.online else "🔴")

    # ----- connection -----
    async def connect(self):
        if self.online:
            return True, None
        session = self.session or MAIN_SESSION
        if not session:
            return False, "Session missing"
        try:
            self.app = Client(f"acc_{self.id}", api_id=API_ID, api_hash=API_HASH,
                              session_string=session, in_memory=True)
            await self.app.start()
            self.calls = PyTgCalls(self.app)
            self._register()
            await self.calls.start()
            me = await self.app.get_me()
            self.name = " ".join(x for x in (me.first_name, me.last_name) if x) or self.name
            self.online = True
            self.error = None
            return True, None
        except Exception as e:
            self.error = str(e)
            logger.error(f"[{self.id}] connect failed: {e}")
            await self._teardown()
            return False, str(e)

    async def _teardown(self):
        for obj, meth in ((self.calls, "stop"), (self.app, "stop")):
            if obj is not None:
                try:
                    await getattr(obj, meth)()
                except Exception:
                    pass
        self.app = None
        self.calls = None
        self.online = False
        self.live = False
        self.joined.clear()

    async def disconnect(self):
        await self.stop_stream()
        await self._teardown()

    # ----- audio handler -----
    def _register(self):
        acc = self

        @self.calls.on_update(pytg_filters.stream_frame(Direction.INCOMING, Device.MICROPHONE))
        async def _frames(_, update: StreamFrames):
            await acc._on_frames(update)

    async def _on_frames(self, update):
        if self.muted or not self.live or update.chat_id != self.source or not self.joined:
            return
        if not update.frames:
            return
        async with self.lock:
            try:
                mixed = mix_frames(update.frames)
                if mixed is None:
                    return
                data = self.proc.process(mixed, CHANNELS).tobytes()
                for chat_id in list(self.joined):
                    try:
                        await self.calls.send_frame(chat_id, Device.MICROPHONE, data)
                    except Exception as e:
                        msg = str(e).lower()
                        if "not found" in msg or "invalid" in msg:
                            self.joined.discard(chat_id)
                            logger.warning(f"[{self.id}] dropped {chat_id}: {e}")
            except Exception as e:
                logger.error(f"[{self.id}] frame error: {e}")

    # ----- chats -----
    async def cache_chat(self, chat_id: int) -> bool:
        try:
            await self.app.get_chat(chat_id)
            return True
        except Exception:
            pass
        try:
            async for d in self.app.get_dialogs(limit=200):
                if d.chat.id == chat_id:
                    return True
        except Exception:
            pass
        return False

    async def _play(self, chat_id: int):
        if not await self.cache_chat(chat_id):
            return False, "Chat not found - this account must be a member of that group"
        try:
            await self.calls.play(chat_id, MediaStream(ExternalMedia.AUDIO, AUDIO_PARAMETERS))
            return True, None
        except NoActiveGroupCall:
            return False, "No active voice chat in that group"
        except Exception as e:
            if "already" in str(e).lower():
                return True, None
            return False, str(e)

    async def _leave(self, chat_id: int):
        try:
            await self.calls.leave_call(chat_id)
        except Exception:
            pass

    async def resolve_chat(self, raw: str):
        """numeric id / @username / t.me link / invite link -> (chat_id, title)"""
        raw = raw.strip()
        try:
            if re.fullmatch(r"-?\d+", raw):
                cid = int(raw)
                await self.cache_chat(cid)
                try:
                    chat = await self.app.get_chat(cid)
                    return chat.id, (chat.title or str(cid))
                except Exception:
                    return cid, str(cid)
            if re.search(r"(t\.me/\+|joinchat/)", raw):
                link = raw if raw.startswith("http") else "https://" + raw.lstrip("/")
                try:
                    chat = await self.app.join_chat(link)
                except UserAlreadyParticipant:
                    chat = await self.app.get_chat(link)
                return chat.id, (chat.title or str(chat.id))
            username = re.sub(r"^(https?://)?(t\.me/)?@?", "", raw).split("/")[0]
            chat = await self.app.get_chat(username)
            return chat.id, (chat.title or str(chat.id))
        except InviteRequestSent:
            raise ValueError("Join request sent - ask an admin to approve, then try again")
        except FloodWait as e:
            raise ValueError(f"Telegram flood wait: retry after {e.value}s")
        except Exception as e:
            raise ValueError(f"Chat not found ({e})")

    # ----- stream control -----
    async def go_live(self):
        """Join source + record, then join every target. Returns (ok, error, failed_targets)."""
        async with self.busy:
            ok, err = await self.connect()
            if not ok:
                return False, err, []
            if not self.source:
                return False, "Source chat is not set", []
            ok, err = await self._play(self.source)
            if not ok:
                return False, f"Source: {err}", []
            try:
                await self.calls.record(self.source, RecordStream(True, AUDIO_PARAMETERS))
            except Exception as e:
                if "already" not in str(e).lower():
                    return False, f"Record: {e}", []
            self.live = True
            self.auto = True
            failed = []
            for t in list(self.targets):
                ok, err = await self._join_target(t)
                if not ok:
                    failed.append((t, err))
            save_accounts()
            return True, None, failed

    async def _join_target(self, chat_id: int):
        if chat_id == self.source:
            return False, "Target cannot be the source chat"
        ok, err = await self._play(chat_id)
        if ok:
            self.joined.add(chat_id)
        return ok, err

    async def add_target(self, chat_id: int):
        if chat_id == self.source:
            return False, "Target cannot be the source chat"
        if chat_id not in self.targets:
            self.targets.append(chat_id)
            save_accounts()
        if self.live:
            return await self._join_target(chat_id)
        return True, None

    async def remove_target(self, chat_id: int):
        if chat_id in self.targets:
            self.targets.remove(chat_id)
        if chat_id in self.joined:
            self.joined.discard(chat_id)
            if self.calls:
                await self._leave(chat_id)
        save_accounts()

    async def stop_stream(self):
        self.live = False
        self.auto = False
        if self.calls:
            for chat_id in list(self.joined):
                await self._leave(chat_id)
            if self.source:
                await self._leave(self.source)
        self.joined.clear()
        save_accounts()


def save_accounts():
    try:
        _persist("accounts", {"accounts": [a.to_dict() for a in ACCOUNTS.values()]})
    except Exception as e:
        logger.error(f"save_accounts: {e}")


def load_accounts():
    d = _read("accounts") or {}
    for item in d.get("accounts", []):
        try:
            ACCOUNTS[str(item["id"])] = Account(item)
        except Exception as e:
            # never continue with a partial list: the next save would overwrite the stored accounts
            raise RuntimeError(f"Cannot load saved account {item.get('id')} ({type(e).__name__}). "
                               "Wrong or missing ENCRYPT_KEY?") from e
    if MAIN_SESSION and "main" not in ACCOUNTS:
        ACCOUNTS["main"] = Account({"id": "main", "owner_id": OWNER_ID, "name": "Main account",
                                    "session": None, "source": default_source})


def visible_accounts(uid: int) -> List[Account]:
    return [a for a in ACCOUNTS.values() if uid == OWNER_ID or a.owner_id == uid]


def get_account(uid: int, acc_id: str) -> Optional[Account]:
    a = ACCOUNTS.get(acc_id)
    if a and (uid == OWNER_ID or a.owner_id == uid):
        return a
    return None


# ==================== OTP LOGIN (add account from the bot) ====================
LOGIN: Dict[int, dict] = {}


async def login_cancel(uid: int):
    flow = LOGIN.pop(uid, None)
    if flow and flow.get("client"):
        try:
            await flow["client"].disconnect()
        except Exception:
            pass


async def login_start(uid: int, phone_raw: str):
    """Step 1: send the login code. Returns (ok, message)."""
    await login_cancel(uid)
    phone = re.sub(r"[^\d+]", "", phone_raw)
    if not phone.startswith("+"):
        phone = "+" + phone
    if len(re.sub(r"\D", "", phone)) < 8:
        return False, "That does not look like a phone number. Use the format +919876543210"
    client = Client(f"login_{uid}", api_id=API_ID, api_hash=API_HASH, in_memory=True)
    try:
        await client.connect()
        sent = await client.send_code(phone)
    except PhoneNumberInvalid:
        await client.disconnect()
        return False, "Invalid phone number."
    except PhoneNumberBanned:
        await client.disconnect()
        return False, "This number is banned by Telegram."
    except ApiIdInvalid:
        await client.disconnect()
        return False, "API_ID / API_HASH are invalid."
    except FloodWait as e:
        await client.disconnect()
        return False, f"Too many attempts. Wait {e.value}s and retry."
    except Exception as e:
        try:
            await client.disconnect()
        except Exception:
            pass
        return False, f"Could not send code: {e}"
    LOGIN[uid] = {"client": client, "phone": phone, "hash": sent.phone_code_hash, "ts": time.time()}
    return True, phone


async def _login_finish(uid: int, user) -> "Account":
    flow = LOGIN[uid]
    client = flow["client"]
    session = await client.export_session_string()
    await client.disconnect()
    LOGIN.pop(uid, None)
    acc_id = str(user.id)
    name = " ".join(x for x in (user.first_name, user.last_name) if x) or acc_id
    old = ACCOUNTS.get(acc_id)
    if old:
        await old.disconnect()
    acc = Account({"id": acc_id, "owner_id": uid, "name": name, "phone": flow["phone"],
                   "session": session, "source": default_source,
                   "targets": old.targets if old else []})
    ACCOUNTS[acc_id] = acc
    save_accounts()
    return acc


async def login_code(uid: int, code_raw: str):
    """Step 2. Returns ('ok', Account) | ('password', None) | ('error', msg) | ('retry', msg)."""
    flow = LOGIN.get(uid)
    if not flow:
        return "error", "Login session expired. Start again."
    code = re.sub(r"\D", "", code_raw)
    try:
        user = await flow["client"].sign_in(flow["phone"], flow["hash"], code)
    except SessionPasswordNeeded:
        flow["need_password"] = True
        return "password", None
    except (PhoneCodeInvalid, PhoneCodeEmpty):
        return "retry", "Wrong code. Send it again."
    except PhoneCodeExpired:
        await login_cancel(uid)
        return "error", "Code expired. Start again and request a new code."
    except FloodWait as e:
        return "error", f"Too many attempts. Wait {e.value}s."
    except Exception as e:
        await login_cancel(uid)
        return "error", f"Login failed: {e}"
    if not isinstance(user, User):   # TermsOfService => number not registered
        await login_cancel(uid)
        return "error", "This number is not registered on Telegram."
    return "ok", await _login_finish(uid, user)


async def login_password(uid: int, password: str):
    flow = LOGIN.get(uid)
    if not flow:
        return "error", "Login session expired. Start again."
    try:
        user = await flow["client"].check_password(password)
    except PasswordHashInvalid:
        return "retry", "Wrong 2-step password. Try again."
    except FloodWait as e:
        return "error", f"Too many attempts. Wait {e.value}s."
    except Exception as e:
        await login_cancel(uid)
        return "error", f"Login failed: {e}"
    return "ok", await _login_finish(uid, user)

# ==================== UI HELPERS ====================
esc = html.escape

# Coloured buttons (Bot API 9.4+): needs a Pyrogram fork that supports `style=`.
# If the installed library is older, buttons still work - just without colour.
try:
    from pyrogram.enums import ButtonStyle as _BS
    InlineKeyboardButton("t", callback_data="t", style=_BS.PRIMARY)
    STYLES = {"g": _BS.SUCCESS, "r": _BS.DANGER, "b": _BS.PRIMARY}
except Exception:
    STYLES = {}
    logger.warning("Installed Pyrogram has no button `style` support - buttons will be uncoloured. "
                   "Install the latest Kurigram/Pyrofork for green/red/blue buttons.")


def B(text: str, data: str = "noop", color: Optional[str] = None, url: Optional[str] = None):
    kw = {"style": STYLES[color]} if (color and STYLES) else {}
    if url:
        return InlineKeyboardButton(text, url=url, **kw)
    return InlineKeyboardButton(text, callback_data=data, **kw)


def K(*rows) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([list(r) for r in rows if r])


def bar(v, lo, hi, n=10) -> str:
    if hi <= lo:
        return "▱" * n
    f = max(0, min(n, round((v - lo) / (hi - lo) * n)))
    return "▰" * f + "▱" * (n - f)


def uptime() -> str:
    s = int(time.time() - BOT_START)
    d, h, m, sec = s // 86400, s % 86400 // 3600, s % 3600 // 60, s % 60
    return (f"{d}d " if d else "") + (f"{h}h " if h or d else "") + f"{m}m {sec}s"


LINE = "▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬"


def allowed(uid: int) -> bool:
    return uid == OWNER_ID or uid in approved_users


def plain_len(text: str) -> int:
    return len(html.unescape(re.sub(r"<[^>]+>", "", text)))


def note_html(note: Optional[str]) -> str:
    return f"{note}\n{LINE}\n" if note else ""


# ==================== SCREENS ====================
def screen_home(uid: int, note: Optional[str] = None):
    accs = visible_accounts(uid)
    c = audio_config
    live, online = sum(a.live for a in accs), sum(a.online for a in accs)
    dot = "🟢" if live else ("🟡" if online else "🔴")
    text = (
        "🎧 <b>AUDIO FORWARDER PRO</b>\n" + LINE + "\n" + note_html(note) +
        f"{dot} <b>{live}</b> live  ·  <b>{online}</b> online  ·  <b>{len(accs)}</b> accounts\n"
        f"📡 Source   <code>{default_source or 'not set'}</code>\n\n"
        f"🔊 <b>Sound</b>   Volume {c['volume']}%  ·  Auto-Loud {c['agc']}/5\n"
        f"{bar(c['volume'], 0, 600, 14)}\n"
        f"🎙 Clarity {c['clarity']} dB  ·  🧹 Denoise {c['denoise']}  ·  📈 Comp {c['compress']}\n"
        f"⏱ Uptime   {uptime()}\n" + LINE + "\n"
        "<i>Voice is already tuned loud + clear.</i>"
    )
    rows = [
        [B("▶️ Start All", "go:start", "g"), B("⏹ Stop All", "go:stop", "r")],
        [B("👥 Accounts", "ac:list", "b"), B("🎚 Audio Studio", "au:p:voice", "b")],
        [B("🎯 Presets", "pr:menu", "b"), B("📡 Set Source", "src:all", "b")],
        [B("📊 Status", "st", "b"), B("❓ Help", "help", "b")],
    ]
    if uid == OWNER_ID:
        rows.append([B("👮 Users", "us:list", "b"), B("🎬 Panel Video", "vd:menu", "b")])
        rows.append([B("🔄 Restart Bot", "rs", "r")])
    return text, K(*rows)


def screen_video(note: Optional[str] = None):
    has = bool(panel_video.get("file_id"))
    sp = bool(panel_video.get("spoiler"))
    text = (
        "🎬 <b>PANEL VIDEO</b>\n" + LINE + "\n" + note_html(note) +
        f"📹 Video   {'✅ set' if has else '❌ not set'}\n"
        f"🙈 Hide (spoiler)   <b>{'ON' if sp else 'OFF'}</b>\n\n"
        "The video plays at the top of every panel.\n"
        "With <b>Hide</b> ON it stays blurred until someone taps it.\n" + LINE + "\n"
        "Tap <b>Set video</b>, then send a video or GIF here."
    )
    rows = [[B("📤 Change video" if has else "📤 Set video", "vd:set", "g")]]
    if has:
        rows.append([B(f"🙈 Hide: {'ON' if sp else 'OFF'}", "vd:spoiler", "g" if sp else "b"),
                     B("🗑 Remove", "vd:del", "r")])
    rows.append([B("🏠 Home", "home", "b")])
    return text, K(*rows)


def screen_accounts(uid: int, note: Optional[str] = None):
    accs = visible_accounts(uid)
    body = ("No accounts yet.\nTap <b>➕ Add Account</b> and log in with a phone number - "
            "it will work exactly like your main account." if not accs
            else f"{len(accs)} account(s) - tap one to manage it.\n🟢 live · 🟡 ready · 🔴 offline")
    text = "👥 <b>ACCOUNTS</b>\n" + LINE + "\n" + note_html(note) + body
    rows = []
    for a in accs:
        col = "g" if a.live else ("b" if a.online else "r")
        rows.append([B(f"{a.state_icon} {a.label}" + (f" · {a.phone}" if a.phone else ""), f"ac:v:{a.id}", col)])
    rows.append([B("➕ Add Account", "ac:add", "g")])
    if accs:
        rows.append([B("▶️ Start All", "go:start", "g"), B("⏹ Stop All", "go:stop", "r")])
        rows.append([B("🎯 Add target to ALL", "tg:all", "b")])
    rows.append([B("🏠 Home", "home", "b")])
    return text, K(*rows)


def screen_account(a: Account, note: Optional[str] = None):
    status = "🟢 LIVE" if a.live else ("🟡 Ready" if a.online else "🔴 Offline")
    tl = ""
    for t in a.targets[:10]:
        tl += f"  {'✅' if t in a.joined else '⚪'} <code>{t}</code>\n"
    if len(a.targets) > 10:
        tl += f"  … +{len(a.targets) - 10} more\n"
    if not a.targets:
        tl = "  none yet - tap ➕ Add Target\n"
    err = f"\n⚠️ <i>{esc(a.error[:120])}</i>" if a.error and not a.online else ""
    text = (
        f"👤 <b>{esc(a.name)}</b>\n" + LINE + "\n" + note_html(note) +
        f"📱 <b>Phone</b>   {esc(a.phone) or '—'}\n"
        f"📶 <b>Status</b>   {status}   {'🔇 Muted' if a.muted else '🔊 Audio on'}\n"
        f"📡 <b>Source</b>   <code>{a.source or 'not set'}</code>\n"
        f"🎯 <b>Targets</b>   {len(a.joined)}/{len(a.targets)} connected\n{tl}{err}"
    )
    rows = []
    if a.live:
        rows.append([B("⏹ Stop", f"ac:stop:{a.id}", "r"), B("🔄 Rejoin", f"ac:rej:{a.id}", "b")])
    else:
        rows.append([B("▶️ Go Live", f"ac:live:{a.id}", "g")])
    rows.append([B("➕ Add Target", f"ac:tg:{a.id}", "g"), B("📡 Set Source", f"ac:src:{a.id}", "b")])
    rows.append([B("🔊 Unmute" if a.muted else "🔇 Mute", f"ac:mute:{a.id}", "g" if a.muted else "r")])
    trow = [B(f"🗑 {t}", f"ac:rt:{a.id}:{t}", "r") for t in a.targets[:8]]
    for i in range(0, len(trow), 2):
        rows.append(trow[i:i + 2])
    last = [B("⬅️ Back", "ac:list", "b")]
    if a.id != "main":
        last.insert(0, B("🗑 Remove Account", f"ac:del:{a.id}", "r"))
    rows.append(last)
    return text, K(*rows)


AUDIO_PAGES = {
    "voice": ("🎙 Voice", ["volume", "agc", "clarity", "denoise", "compress"]),
    "tone": ("🎼 Tone", ["bass", "treble", "width"]),
    "fx": ("🌀 Effects", ["echo", "echo_delay", "reverb", "overdrive"]),
}


def screen_audio(page: str, note: Optional[str] = None):
    title, params = AUDIO_PAGES[page]
    lines = []
    rows = []
    for p in params:
        lo, hi, step, unit, label = AUDIO_LIMITS[p]
        v = audio_config[p]
        lines.append(f"{label}   <b>{v}{unit}</b>\n{bar(v, lo, hi, 14)}")
        rows.append([B("➖", f"au:-:{p}", "r"), B(f"{label} · {v}{unit}", f"au:v:{p}"), B("➕", f"au:+:{p}", "g")])
    if page == "voice":
        on = bool(audio_config["limiter"])
        lines.append(f"🛡 Limiter   <b>{'ON' if on else 'OFF'}</b>  (keeps loud audio clean)")
        rows.append([B(f"🛡 Limiter: {'ON' if on else 'OFF'}", "au:t:limiter", "g" if on else "r")])
    text = (f"🎚 <b>AUDIO STUDIO · {title}</b>\n" + LINE + "\n" + note_html(note) + "\n\n".join(lines) +
            "\n" + LINE + "\n<i>➖ ➕ adjust · tap the middle button to type an exact value.\n"
            "Changes apply live to every account.</i>")
    tabs = [B(t, f"au:p:{k}", "g" if k == page else "b") for k, (t, _) in AUDIO_PAGES.items()]
    rows.append(tabs)
    rows.append([B("🎯 Presets", "pr:menu", "b"), B("🏠 Home", "home", "b")])
    return text, K(*rows)


def screen_presets(note: Optional[str] = None):
    text = ("🎯 <b>PRESETS</b>\n" + LINE + "\n" + note_html(note) +
            "🎙 <b>Clear Voice</b> - cleanest speech\n🔊 <b>Loud</b> - strong and clear\n"
            "🔥 <b>Extreme</b> - maximum loudness, still limited\n🎸 <b>Bass Boost</b> · 🏛 <b>Echo Hall</b>\n"
            "♻️ <b>Flat</b> - no processing\n" + LINE + "\nThe default is already loud + clear.\nTap one to apply it to all accounts instantly.")
    cols = {"clear": "g", "loud": "b", "extreme": "r", "bass": "b", "hall": "b", "flat": "r"}
    btns = [B(PRESETS[k][0], f"pr:{k}", cols[k]) for k in PRESETS]
    rows = [btns[i:i + 2] for i in range(0, len(btns), 2)]
    rows.append([B("🎚 Audio Studio", "au:p:voice", "b"), B("🏠 Home", "home", "b")])
    return text, K(*rows)


def screen_status(uid: int):
    accs = visible_accounts(uid)
    lines = []
    for a in accs[:10]:
        lines.append(f"{a.state_icon} <b>{esc(a.label)}</b>  src <code>{a.source or '-'}</code>  "
                     f"→ {len(a.joined)}/{len(a.targets)}{'  🔇' if a.muted else ''}")
    if len(accs) > 10:
        lines.append(f"… +{len(accs) - 10} more")
    text = ("📊 <b>STATUS</b>\n" + LINE + "\n" + ("\n".join(lines) if lines else "No accounts.") + "\n" + LINE + "\n"
            f"⏱ Uptime   {uptime()}\n🎛 DSP engine   {'✅ full (scipy)' if SCIPY_OK else '⚠️ basic - pip install scipy'}\n"
            f"🔊 Sample rate   {SAMPLE_RATE} Hz · {CHANNELS} ch")
    return text, K([B("🔄 Refresh", "st", "g"), B("🏠 Home", "home", "b")])


def screen_help():
    text = (
        "❓ <b>HOW IT WORKS</b>\n" + LINE + "\n"
        "1️⃣ <b>Accounts → ➕ Add Account</b>\n   Send the phone number (+91…), then the login code <b>with spaces</b> "
        "(1 2 3 4 5) and the 2-step password if asked.\n\n"
        "2️⃣ <b>Set the 📡 Source</b> - the group whose voice chat you capture.\n\n"
        "3️⃣ Open an account → <b>➕ Add Target</b> (group id, @username or invite link).\n\n"
        "4️⃣ Tap <b>▶️ Go Live</b>. Each account records the source and forwards the audio to its targets.\n\n"
        "💡 Every account must be a member of its groups and the voice chats must be running.\n"
        "🎙 Best clarity: <b>Presets → Clear Voice</b>. Maximum volume: <b>Presets → Extreme</b>."
    )
    return text, K([B("👥 Accounts", "ac:list", "b"), B("🏠 Home", "home", "b")])


async def screen_users(client):
    lines = []
    rows = []
    for u in sorted(approved_users)[:10]:
        try:
            usr = await client.get_users(u)
            name = esc(usr.first_name or "User") + (f" (@{usr.username})" if usr.username else "")
        except Exception:
            name = "User"
        lines.append(f"• {name}  <code>{u}</code>")
        rows.append([B(f"❌ Remove {u}", f"us:rm:{u}", "r")])
    text = ("👮 <b>APPROVED USERS</b>\n" + LINE + "\n" + ("\n".join(lines) if lines else "No approved users yet.") +
            "\n" + LINE + "\nApproved users can add their own accounts and use the bot.")
    rows.append([B("➕ Approve user", "us:add", "g")])
    rows.append([B("🏠 Home", "home", "b")])
    return text, K(*rows)


# ==================== PENDING TEXT INPUT ====================
PENDING: Dict[int, dict] = {}


MEDIA_MSGS: set = set()          # (chat_id, message_id) of panels that carry the video


async def send_panel(client, chat_id: int, screen):
    """Send a fresh panel - with the video banner if one is set."""
    text, kb = screen
    fid = panel_video.get("file_id")
    if fid and plain_len(text) <= 1000:
        send = client.send_animation if panel_video.get("kind") == "animation" else client.send_video
        try:
            try:
                msg = await send(chat_id, fid, caption=text, reply_markup=kb,
                                 has_spoiler=bool(panel_video.get("spoiler")))
            except TypeError:                      # library without has_spoiler
                msg = await send(chat_id, fid, caption=text, reply_markup=kb)
            if len(MEDIA_MSGS) > 2000:
                MEDIA_MSGS.clear()
            MEDIA_MSGS.add((chat_id, msg.id))
            return msg
        except Exception as e:
            logger.warning(f"panel video could not be sent, using text panel: {e}")
    return await client.send_message(chat_id, text, reply_markup=kb, disable_web_page_preview=True)


async def replace_panel(client, cb, screen):
    """Spoiler / video changes need a new message: send it, then remove the old one."""
    await send_panel(client, cb.message.chat.id, screen)
    try:
        await client.delete_messages(cb.message.chat.id, cb.message.id)
    except Exception:
        pass
    MEDIA_MSGS.discard((cb.message.chat.id, cb.message.id))


async def edit_ui(client, chat_id: int, mid: int, screen):
    text, kb = screen
    key = (chat_id, mid)
    order = ("caption", "text") if key in MEDIA_MSGS else ("text", "caption")
    for mode in order:
        try:
            if mode == "text":
                await client.edit_message_text(chat_id, mid, text, reply_markup=kb, disable_web_page_preview=True)
            else:
                await client.edit_message_caption(chat_id, mid, text, reply_markup=kb)
                MEDIA_MSGS.add(key)
            return
        except MessageNotModified:
            return
        except Exception as e:
            if "TOO_LONG" in str(e).upper() or "TOO LONG" in str(e).upper():
                try:                              # video caption is limited: fall back to a text panel
                    await client.delete_messages(chat_id, mid)
                except Exception:
                    pass
                MEDIA_MSGS.discard(key)
                break
            logger.debug(f"edit_ui {mode} failed: {e}")
    try:
        await client.send_message(chat_id, text, reply_markup=kb, disable_web_page_preview=True)
    except Exception:
        pass


async def ask(client, cb: CallbackQuery, kind: str, prompt: str, back: str, **extra):
    uid = cb.from_user.id
    PENDING[uid] = {"kind": kind, "chat": cb.message.chat.id, "mid": cb.message.id,
                    "back": back, "ts": time.time(), **extra}
    await edit_ui(client, cb.message.chat.id, cb.message.id,
                  (prompt + "\n\n<i>Send /cancel or tap Cancel to abort.</i>", K([B("✖️ Cancel", "cx", "r")])))


_ANSWERED: set = set()


async def ans(cb: CallbackQuery, text: Optional[str] = None, alert: bool = False):
    if cb.id in _ANSWERED:
        return
    if len(_ANSWERED) > 500:
        _ANSWERED.clear()
    _ANSWERED.add(cb.id)
    try:
        await cb.answer(text or "", show_alert=alert)
    except Exception:
        pass


# ==================== FILTERS ====================
async def _auth(_, __, m):
    return bool(m.from_user) and allowed(m.from_user.id)

auth = filters.create(_auth)


async def _has_pending(_, __, m):
    return bool(m.from_user and m.text and m.from_user.id in PENDING and not m.text.startswith("/"))

has_pending = filters.create(_has_pending)


# ==================== COMMANDS ====================
@bot_app.on_message(filters.command(["start", "menu", "panel"]) & filters.private)
async def cmd_start(client, m: Message):
    uid = m.from_user.id
    if not allowed(uid):
        await m.reply(f"⛔ <b>Private bot</b>\nYour ID: <code>{uid}</code>\nSend this ID to the owner to get access.")
        return
    await send_panel(client, m.chat.id, screen_home(uid))


@bot_app.on_message(filters.command("cancel") & filters.private & auth)
async def cmd_cancel(client, m: Message):
    uid = m.from_user.id
    PENDING.pop(uid, None)
    await login_cancel(uid)
    await send_panel(client, m.chat.id, screen_home(uid, "✖️ Cancelled"))


@bot_app.on_message(filters.command("approve") & filters.user(OWNER_ID))
async def cmd_approve(client, m: Message):
    uid = None
    if m.reply_to_message and m.reply_to_message.from_user:
        uid = m.reply_to_message.from_user.id
    elif len(m.command) > 1 and m.command[1].lstrip("-").isdigit():
        uid = int(m.command[1])
    if uid is None:
        await m.reply("Usage: reply to a user with /approve, or <code>/approve user_id</code>")
        return
    approved_users.add(uid)
    save_state()
    await m.reply(f"✅ Approved <code>{uid}</code>")


@bot_app.on_message(filters.command("disapprove") & filters.user(OWNER_ID))
async def cmd_disapprove(client, m: Message):
    uid = None
    if m.reply_to_message and m.reply_to_message.from_user:
        uid = m.reply_to_message.from_user.id
    elif len(m.command) > 1 and m.command[1].lstrip("-").isdigit():
        uid = int(m.command[1])
    if uid is None:
        await m.reply("Usage: reply to a user with /disapprove, or <code>/disapprove user_id</code>")
        return
    approved_users.discard(uid)
    save_state()
    await m.reply(f"🚫 Removed <code>{uid}</code>")


# ==================== CALLBACK ROUTER ====================
async def summarize(results, verb: str) -> str:
    ok = sum(1 for r in results if r[1])
    lines = [f"{verb}: <b>{ok}/{len(results)}</b> accounts"]
    for a, good, err in results:
        if err:
            lines.append(f"⚠️ {esc(a.label)}: {esc(str(err)[:90])}")
    return "\n".join(lines[:6])


@bot_app.on_callback_query()
async def on_callback(client, cb: CallbackQuery):
    uid = cb.from_user.id
    if not allowed(uid):
        await ans(cb, "⛔ Not allowed", True)
        return
    try:
        await route(client, cb, cb.data or "home")
    except Exception as e:
        logger.exception("callback error")
        await ans(cb, f"Error: {str(e)[:150]}", True)
    await ans(cb)


async def route(client, cb: CallbackQuery, data: str):
    uid = cb.from_user.id
    msg = cb.message
    parts = data.split(":")
    head = parts[0]

    async def show(screen):
        await edit_ui(client, msg.chat.id, msg.id, screen)

    if head == "noop":
        return
    if head == "home":
        return await show(screen_home(uid))
    if head == "help":
        return await show(screen_help())
    if head == "st":
        return await show(screen_status(uid))

    # ---- cancel an input prompt ----
    if head == "cx":
        p = PENDING.pop(uid, None)
        await login_cancel(uid)
        await ans(cb, "Cancelled")
        return await route(client, cb, (p or {}).get("back", "home"))

    # ---- accounts ----
    if head == "ac":
        sub = parts[1]
        if sub == "list":
            return await show(screen_accounts(uid))
        if sub == "add":
            if not API_ID or not API_HASH:
                return await ans(cb, "API_ID / API_HASH missing in env", True)
            return await ask(client, cb, "login_phone",
                             "📱 <b>ADD ACCOUNT</b>\n" + LINE + "\nSend the phone number with country code.\n"
                             "Example: <code>+919876543210</code>", "ac:list")
        a = get_account(uid, parts[2]) if len(parts) > 2 else None
        if a is None:
            return await ans(cb, "Account not found", True)
        if sub == "v":
            return await show(screen_account(a))
        if sub == "live" or sub == "rej":
            await ans(cb, "⏳ Connecting…")
            await show((f"⏳ <b>{esc(a.name)}</b>\nJoining source and targets…", K()))
            if sub == "rej":
                await a.stop_stream()
            ok, err, failed = await a.go_live()
            note = "✅ <b>Live!</b> Audio is flowing." if ok else f"❌ {esc(str(err))}"
            if ok and failed:
                note += "\n⚠️ " + "\n⚠️ ".join(f"<code>{t}</code>: {esc(e[:80])}" for t, e in failed[:4])
            return await show(screen_account(a, note))
        if sub == "stop":
            await ans(cb, "⏹ Stopping…")
            await a.stop_stream()
            return await show(screen_account(a, "⏹ Stopped."))
        if sub == "mute":
            a.muted = not a.muted
            save_accounts()
            await ans(cb, "🔇 Muted" if a.muted else "🔊 Unmuted")
            return await show(screen_account(a))
        if sub == "tg":
            return await ask(client, cb, "add_target",
                             f"🎯 <b>ADD TARGET</b> · {esc(a.label)}\n" + LINE +
                             "\nSend the group <b>chat id</b>, <b>@username</b> or an <b>invite link</b>.\n"
                             "Example: <code>-1001234567890</code>", f"ac:v:{a.id}", acc=a.id)
        if sub == "src":
            return await ask(client, cb, "set_source",
                             f"📡 <b>SET SOURCE</b> · {esc(a.label)}\n" + LINE +
                             "\nSend the group <b>chat id</b>, <b>@username</b> or an <b>invite link</b> "
                             "whose voice chat will be captured.", f"ac:v:{a.id}", acc=a.id)
        if sub == "rt":
            await a.remove_target(int(parts[3]))
            await ans(cb, "🗑 Target removed")
            return await show(screen_account(a))
        if sub == "del":
            return await show((f"🗑 <b>Remove {esc(a.name)}?</b>\n" + LINE +
                               "\nThe saved login session will be deleted from this bot.",
                               K([B("🗑 Yes, remove", f"ac:dely:{a.id}", "r"), B("⬅️ No", f"ac:v:{a.id}", "b")])))
        if sub == "dely":
            await a.disconnect()
            ACCOUNTS.pop(a.id, None)
            save_accounts()
            await ans(cb, "Account removed")
            return await show(screen_accounts(uid, "🗑 Account removed."))

    # ---- start / stop all ----
    if head == "go":
        accs = visible_accounts(uid)
        if not accs:
            return await ans(cb, "No accounts yet", True)
        if parts[1] == "start":
            await ans(cb, "⏳ Starting all…")
            await show((f"⏳ Starting {len(accs)} account(s)…", K()))
            res = await asyncio.gather(*(a.go_live() for a in accs))
            results = [(a, r[0], r[1] or (f"{len(r[2])} target(s) failed to join" if r[2] else None)) for a, r in zip(accs, res)]
            return await show(screen_home(uid, await summarize(results, "▶️ Live")))
        await ans(cb, "⏹ Stopping all…")
        await asyncio.gather(*(a.stop_stream() for a in accs))
        return await show(screen_home(uid, "⏹ All accounts stopped."))

    # ---- targets / source for ALL ----
    if head == "tg" and parts[1] == "all":
        return await ask(client, cb, "target_all",
                         "🎯 <b>ADD TARGET TO ALL ACCOUNTS</b>\n" + LINE +
                         "\nSend the group <b>chat id</b>, <b>@username</b> or <b>invite link</b>.", "ac:list")
    if head == "src" and parts[1] == "all":
        return await ask(client, cb, "source_all",
                         "📡 <b>SET SOURCE FOR ALL ACCOUNTS</b>\n" + LINE +
                         "\nSend the group <b>chat id</b>, <b>@username</b> or <b>invite link</b> whose voice chat "
                         "will be captured. New accounts will use it by default too.", "home")

    # ---- audio studio ----
    if head == "au":
        sub = parts[1]
        if sub == "p":
            return await show(screen_audio(parts[2]))
        param = parts[2]
        page = next((k for k, (_, ps) in AUDIO_PAGES.items() if param in ps), "voice")
        if sub == "t":
            audio_config["limiter"] = not audio_config["limiter"]
            save_state()
            return await show(screen_audio("voice"))
        if param not in AUDIO_LIMITS:
            return
        if sub in ("+", "-"):
            lo, hi, step, _, _ = AUDIO_LIMITS[param]
            v = audio_config[param] + (step if sub == "+" else -step)
            audio_config[param] = clamp_setting(param, v)
            save_state()
            return await show(screen_audio(page))
        if sub == "v":
            lo, hi, _, unit, label = AUDIO_LIMITS[param]
            return await ask(client, cb, "audio_val",
                             f"{label}\n" + LINE + f"\nSend a number between <b>{lo}</b> and <b>{hi}</b>{unit}.",
                             f"au:p:{page}", param=param)

    # ---- presets ----
    if head == "pr":
        if parts[1] == "menu":
            return await show(screen_presets())
        if parts[1] in PRESETS:
            label, values = PRESETS[parts[1]]
            audio_config.update(DEFAULT_AUDIO)      # in-place: every processor sees it instantly
            audio_config.update(values)
            save_state()
            await ans(cb, f"{label} applied")
            return await show(screen_presets(f"✅ <b>{label}</b> applied to all accounts."))

    # ---- users (owner) ----
    if head == "us" and uid == OWNER_ID:
        sub = parts[1]
        if sub == "list":
            return await show(await screen_users(client))
        if sub == "rm":
            approved_users.discard(int(parts[2]))
            save_state()
            return await show(await screen_users(client))
        if sub == "add":
            return await ask(client, cb, "approve_user",
                             "👮 <b>APPROVE USER</b>\n" + LINE + "\nSend the user's numeric Telegram ID.\n"
                             "(They can get it by sending /start to this bot.)", "us:list")

    # ---- panel video (owner) ----
    if head == "vd" and uid == OWNER_ID:
        sub = parts[1]
        if sub == "menu":
            return await show(screen_video())
        if sub == "set":
            return await ask(client, cb, "set_video",
                             "🎬 <b>SET PANEL VIDEO</b>\n" + LINE + "\nSend a <b>video</b> or <b>GIF</b> now.\n"
                             "It will play at the top of every panel.", "vd:menu")
        if sub == "spoiler":
            panel_video["spoiler"] = not panel_video.get("spoiler")
            save_state()
            await ans(cb, "🙈 Hide ON" if panel_video["spoiler"] else "Hide OFF")
            return await replace_panel(client, cb, screen_video())
        if sub == "del":
            panel_video.update(file_id=None, spoiler=False)
            save_state()
            await ans(cb, "🗑 Video removed")
            return await replace_panel(client, cb, screen_video("🗑 Video removed."))

    # ---- restart (owner) ----
    if head == "rs" and uid == OWNER_ID:
        if len(parts) == 1:
            return await show(("🔄 <b>Restart the bot?</b>\nAll accounts reconnect automatically afterwards.",
                               K([B("✅ Yes, restart", "rs:y", "r"), B("⬅️ No", "home", "b")])))
        await ans(cb, "🔄 Restarting…")
        await show(("🔄 <b>Restarting…</b>\nBack in a few seconds.", K()))
        await restart_process()


# ==================== TEXT INPUT HANDLER ====================
async def ensure_online(a: Account):
    ok, err = await a.connect()
    return ok, err


@bot_app.on_message(filters.private & filters.text & has_pending & auth)
async def on_text(client, m: Message):
    global default_source
    uid = m.from_user.id
    p = PENDING.get(uid)
    if not p:
        return
    kind, chat, mid = p["kind"], p["chat"], p["mid"]
    txt = m.text.strip()

    if kind in ("login_phone", "login_code", "login_pass"):
        try:
            await m.delete()            # never leave codes / passwords in the chat
        except Exception:
            pass

    async def ui(screen):
        await edit_ui(client, chat, mid, screen)

    cancel_kb = K([B("✖️ Cancel", "cx", "r")])

    # ---------- login ----------
    if kind == "login_phone":
        await ui(("📨 Sending the login code…", K()))
        ok, res = await login_start(uid, txt)
        if not ok:
            return await ui((f"❌ {esc(res)}\n\nSend the phone number again, e.g. <code>+919876543210</code>", cancel_kb))
        p.update(kind="login_code", ts=time.time())
        return await ui((
            "🔐 <b>VERIFICATION CODE</b>\n" + LINE + f"\nA code was sent to <b>{esc(res)}</b> in your Telegram app.\n\n"
            "Send it <b>with spaces</b>, like <code>1 2 3 4 5</code>.\n"
            "<i>If you send it as plain digits Telegram may block the login for safety.</i>", cancel_kb))

    if kind == "login_code":
        status, res = await login_code(uid, txt)
        if status == "retry":
            return await ui((f"❌ {esc(res)}", cancel_kb))
        if status == "password":
            p.update(kind="login_pass")
            return await ui(("🔒 <b>2-STEP PASSWORD</b>\n" + LINE +
                             "\nThis account has two-step verification. Send the password.", cancel_kb))
        if status == "error":
            PENDING.pop(uid, None)
            return await ui(screen_accounts(uid, f"❌ {esc(res)}"))
        PENDING.pop(uid, None)
        return await finish_login(ui, uid, res)

    if kind == "login_pass":
        status, res = await login_password(uid, txt)
        if status == "retry":
            return await ui((f"❌ {esc(res)}", cancel_kb))
        if status == "error":
            PENDING.pop(uid, None)
            return await ui(screen_accounts(uid, f"❌ {esc(res)}"))
        PENDING.pop(uid, None)
        return await finish_login(ui, uid, res)

    # ---------- targets / source ----------
    if kind in ("add_target", "set_source"):
        a = get_account(uid, p["acc"])
        if a is None:
            PENDING.pop(uid, None)
            return await ui(screen_accounts(uid, "Account not found"))
        await ui(("⏳ Working…", K()))
        ok, err = await ensure_online(a)
        if not ok:
            PENDING.pop(uid, None)
            return await ui(screen_account(a, f"❌ Could not connect: {esc(str(err)[:150])}"))
        try:
            cid, title = await a.resolve_chat(txt)
        except ValueError as e:
            return await ui((f"❌ {esc(str(e))}\n\nTry again or cancel.", cancel_kb))
        PENDING.pop(uid, None)
        if kind == "add_target":
            ok, err = await a.add_target(cid)
            note = (f"✅ Target added: <b>{esc(title)}</b> <code>{cid}</code>" if ok
                    else f"⚠️ Saved <b>{esc(title)}</b> but could not join now: {esc(str(err)[:120])}")
            return await ui(screen_account(a, note))
        was_live = a.live
        if was_live:
            await a.stop_stream()
        a.source = cid
        save_accounts()
        note = f"✅ Source set: <b>{esc(title)}</b> <code>{cid}</code>"
        if was_live:
            ok, err, _ = await a.go_live()
            note += "\n▶️ Restarted live." if ok else f"\n⚠️ {esc(str(err)[:120])}"
        return await ui(screen_account(a, note))

    if kind in ("target_all", "source_all"):
        PENDING.pop(uid, None)
        accs = visible_accounts(uid)
        await ui((f"⏳ Applying to {len(accs)} account(s)…", K()))
        results = []
        for a in accs:
            try:
                if re.fullmatch(r"-?\d+", txt):
                    cid = int(txt)
                else:
                    ok, err = await ensure_online(a)
                    if not ok:
                        raise ValueError(err)
                    cid, _ = await a.resolve_chat(txt)
                if kind == "target_all":
                    ok, err = await a.add_target(cid)
                    results.append((a, True, None if ok else f"saved, not joined yet: {str(err)[:50]}"))
                else:
                    was_live = a.live
                    if was_live:
                        await a.stop_stream()
                    a.source = cid
                    if was_live:
                        await a.go_live()
                    results.append((a, True, None))
                if kind == "source_all":
                    default_source = cid
            except Exception as e:
                results.append((a, False, str(e)))
        save_accounts()
        save_state()
        verb = "🎯 Target added" if kind == "target_all" else "📡 Source set"
        return await ui(screen_home(uid, await summarize(results, verb)))

    if kind == "set_video":
        return await ui(("❌ Please send a <b>video</b> or <b>GIF</b> file, not text.", cancel_kb))

    # ---------- users / audio ----------
    if kind == "approve_user":
        PENDING.pop(uid, None)
        if not txt.lstrip("-").isdigit():
            return await ui(await screen_users(client))
        approved_users.add(int(txt))
        save_state()
        return await ui(await screen_users(client))

    if kind == "audio_val":
        param = p["param"]
        try:
            v = float(txt.replace(",", "."))
        except ValueError:
            return await ui((f"❌ Send a number.", cancel_kb))
        v = int(round(v))
        audio_config[param] = clamp_setting(param, v)
        save_state()
        PENDING.pop(uid, None)
        page = next((k for k, (_, ps) in AUDIO_PAGES.items() if param in ps), "voice")
        return await ui(screen_audio(page, f"✅ {AUDIO_LIMITS[param][4]} set to <b>{audio_config[param]}</b>"))


@bot_app.on_message(filters.private & (filters.video | filters.animation) & auth)
async def on_media(client, m: Message):
    uid = m.from_user.id
    p = PENDING.get(uid)
    if not p or p.get("kind") != "set_video" or uid != OWNER_ID:
        return
    media = m.video or m.animation
    if media is None:
        return
    panel_video.update(file_id=media.file_id, kind="video" if m.video else "animation")
    save_state()
    PENDING.pop(uid, None)
    await send_panel(client, m.chat.id, screen_video("✅ Video saved - it now shows on every panel."))
    try:
        await client.delete_messages(p["chat"], p["mid"])        # remove the old prompt
    except Exception:
        pass
    MEDIA_MSGS.discard((p["chat"], p["mid"]))


async def finish_login(ui, uid: int, acc: Account):
    await ui((f"✅ <b>Logged in as {esc(acc.name)}</b>\nConnecting the account…", K()))
    ok, err = await acc.connect()
    note = (f"✅ <b>{esc(acc.name)}</b> added and online.\n"
            "Next: ➕ Add Target, then ▶️ Go Live." if ok
            else f"⚠️ Added, but could not connect yet: {esc(str(err)[:120])}")
    await ui(screen_account(acc, note))


# ==================== HOUSEKEEPING ====================
async def cleanup_loop():
    while True:
        await asyncio.sleep(120)
        now = time.time()
        for uid, p in list(PENDING.items()):
            if now - p.get("ts", now) > 600:
                PENDING.pop(uid, None)
        for uid, f in list(LOGIN.items()):
            if now - f.get("ts", now) > 600:
                await login_cancel(uid)


async def restart_process():
    import sys
    save_state()
    save_accounts()
    for a in list(ACCOUNTS.values()):
        try:
            await a._teardown()          # leaves calls; keeps the `auto` flag so it resumes after restart
        except Exception:
            pass
    await flush_now()
    os.execv(sys.executable, [sys.executable] + sys.argv)


# ==================== MAIN ====================
async def resume_accounts():
    for a in list(ACCOUNTS.values()):
        if a.auto:
            ok, err, failed = await a.go_live()
            logger.info(f"[{a.id}] resume: {'ok' if ok else err}")


async def main():
    if not (API_ID and API_HASH and BOT_TOKEN and OWNER_ID):
        print("❌ Set API_ID, API_HASH, BOT_TOKEN and OWNER_ID environment variables.")
        return
    try:
        await mongo_init()
    except Exception as e:
        print(f"❌ MongoDB connection failed: {e}\n   Check MONGO_URI and the Atlas Network Access (IP allow-list).")
        return
    try:
        load_state()
        load_accounts()
    except RuntimeError as e:
        print(f"❌ {e}\n   Nothing was changed. Fix the variable and start again.")
        return
    await bot_app.start()
    me = await bot_app.get_me()
    print(f"🎧 Audio Forwarder v8 PRO online as @{me.username}")
    print(f"💾 Storage: {'MongoDB' if MONGO_URI else 'local files'}")
    print(f"✅ {len(ACCOUNTS)} account(s) loaded · DSP {'full' if SCIPY_OK else 'basic (install scipy)'}")
    print("💡 Open the bot and send /start")
    asyncio.create_task(cleanup_loop())
    asyncio.create_task(resume_accounts())
    try:
        await idle()
    finally:
        print("🛑 Shutting down…")
        for a in list(ACCOUNTS.values()):
            try:
                await a._teardown()       # keeps `auto` so live accounts resume on next start
            except Exception:
                pass
        for uid in list(LOGIN):
            await login_cancel(uid)
        await flush_now()
        try:
            await bot_app.stop()
        except Exception:
            pass
        print("✅ Cleanup completed")


if __name__ == "__main__":
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    try:
        loop.run_until_complete(main())
    except KeyboardInterrupt:
        pass
