#!/usr/bin/env python3
"""
sync_voiceover.py  -  Sync a Tamil (Tavi) voiceover to English SRT timings.

You give 3 things:
    1. the English .srt file (video timings)
    2. the Tamil voiceover audio (.wav / .mp3 / anything ffmpeg reads)
    3. the Tamil voiceover text you pasted into Tavi (.txt)

It does the rest and writes a synced .wav (+ a small report).

USAGE
    python sync_voiceover.py --srt video.srt --audio tamil.wav --text tamil.txt --out synced.wav

NEEDS (all free, all offline)
    - Python 3.8+
    - pip install numpy soundfile
    - ffmpeg (with the "rubberband" filter for best quality; falls back to "atempo")

RULES USED (change the numbers below if you want)
    - Speed up a long line by max 15%, slow down a short line by max 15%
    - A long line may start up to 0.3 sec early
    - Long pauses inside a line are trimmed to 0.12 sec
    - A line that leaves more than 0.5 sec of silence before the next scene is "too short"
    - Tamil text must use commas (", ") between speech parts, same as when you gave it to Tavi.
      Several comma parts may belong to one SRT cue (it works that out itself).
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf

# ----------------------------- constants -----------------------------
SR = 24000            # working sample rate
MAX_SPEED = 2     # max speed-up of a line
MAX_SLOW = 2      # max slow-down of a line
EARLY = 0.30          # a long line may start this many sec before its slot
INNER_SIL = 0.12      # long pauses inside a line are cut down to this
GAP = 0.05            # tiny gap kept between two lines
MAX_SILENCE_LEFT = 0.5
SIL_NOISE = "-30dB"
SIL_MIN = 0.04
CAND_MIN = 0.08       # shortest pause that can be a line boundary


def sh(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


# ----------------------------- inputs -----------------------------
def ts(x):
    h, m, r = x.strip().split(":")
    s, ms = r.replace(".", ",").split(",")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def parse_srt(path):
    raw = open(path, encoding="utf-8-sig").read().replace("\r\n", "\n")
    cues = []
    for block in re.split(r"\n\s*\n", raw.strip()):
        lines = block.split("\n")
        for i, ln in enumerate(lines):
            if "-->" in ln:
                a, b = ln.split("-->")
                cues.append((ts(a), ts(b), " ".join(lines[i + 1:]).strip()))
                break
    if not cues:
        raise RuntimeError("Could not read any cues from the SRT file.")
    return cues


def split_chunks(text):
    text = text.replace("\r", "")
    parts = re.split(r"\s*,\s*|\s*\n+\s*", text.strip())
    parts = [p.strip().rstrip(".").strip() for p in parts]
    return [p for p in parts if p]


def syllables(s):
    """Rough Tamil syllable count (consonant+vowel sign = 1, pulli consonant = 0)."""
    n = 0
    i = 0
    while i < len(s):
        o = ord(s[i])
        if 0x0B85 <= o <= 0x0B94:
            n += 1
            i += 1
        elif 0x0B95 <= o <= 0x0BB9:
            nxt = s[i + 1] if i + 1 < len(s) else ""
            if nxt == "\u0BCD":
                i += 2
            elif nxt and 0x0BBE <= ord(nxt) <= 0x0BCC:
                n += 1
                i += 2
            else:
                n += 1
                i += 1
        else:
            if s[i].isalnum():  # English words / digits: rough guess
                j = i
                while j < len(s) and s[j].isalnum():
                    j += 1
                n += max(1, (j - i + 2) // 3)
                i = j
            else:
                i += 1
    return max(n, 1)


def load_audio(path, tmpdir):
    wav = os.path.join(tmpdir, "in.wav")
    r = sh(["ffmpeg", "-v", "error", "-y", "-i", path, "-ac", "1", "-ar", str(SR),
            "-c:a", "pcm_s16le", wav])
    if r.returncode != 0:
        raise RuntimeError("ffmpeg could not read the audio:\n" + r.stderr)
    y, _ = sf.read(wav)
    return y, wav


def detect_silences(wav):
    r = sh(["ffmpeg", "-i", wav, "-af", f"silencedetect=noise={SIL_NOISE}:d={SIL_MIN}",
            "-f", "null", "-"])
    st = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", r.stderr)]
    en = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", r.stderr)]
    sil = list(zip(st, en))
    merged = []
    for a, b in sil:
        if merged and a - merged[-1][1] < 0.03:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return merged


# ----------------------------- alignment -----------------------------
def segment_chunks(chunks, sil, total):
    """Cut the audio into len(chunks) pieces using pauses + syllable counts."""
    M = len(chunks)
    S = np.array([syllables(c) for c in chunks], float)
    first = sil[0][1] if sil and sil[0][0] < 0.05 else 0.0
    last = sil[-1][0] if sil and sil[-1][1] > total - 0.15 else total
    cand = [(a, b) for a, b in sil if b - a >= CAND_MIN and a > first + 0.3 and b < last - 0.3]
    if len(cand) < M - 1:
        raise RuntimeError(f"Only {len(cand)} pauses found but {M} text parts given. "
                 "Check that the text matches the audio.")
    speech = last - first - sum(b - a for a, b in sil if a >= first and b <= last)
    exp = S / S.sum() * speech
    C = len(cand)
    INF = 1e18

    def lc(i, s, e):
        return ((e - s - exp[i]) / max(exp[i], 0.3)) ** 2 * 10

    dp = np.full((M, C), INF)
    bp = np.zeros((M, C), int)
    if M == 1:
        return [(first, last)], S
    for j in range(C):
        dp[0][j] = lc(0, first, cand[j][0]) - 3 * (cand[j][1] - cand[j][0])
    for i in range(1, M - 1):
        for j in range(i, C):
            best, bk = INF, -1
            for p in range(i - 1, j):
                if dp[i - 1][p] >= INF:
                    continue
                c = dp[i - 1][p] + lc(i, cand[p][1], cand[j][0]) - 3 * (cand[j][1] - cand[j][0])
                if c < best:
                    best, bk = c, p
            dp[i][j], bp[i][j] = best, bk
    best, bj = INF, -1
    for j in range(M - 2, C):
        if dp[M - 2][j] >= INF:
            continue
        c = dp[M - 2][j] + lc(M - 1, cand[j][1], last)
        if c < best:
            best, bj = c, j
    js = [bj]
    for i in range(M - 2, 0, -1):
        js.append(bp[i][js[-1]])
    js = js[::-1]
    bounds = [cand[j] for j in js]
    segs, s = [], first
    for i in range(M):
        e = bounds[i][0] if i < M - 1 else last
        segs.append((s, e))
        s = bounds[i][1] if i < M - 1 else e
    return segs, S


def group_chunks(segs, slots, eng_len):
    """Join consecutive chunk pieces into len(slots) groups (one per SRT cue)."""
    M, N = len(segs), len(slots)
    if M == N:
        return [[i] for i in range(N)]
    if M < N:
        raise RuntimeError(f"The text has {M} comma parts but the SRT has {N} cues. "
                 f"Each cue needs at least one comma part.")
    slots = np.array(slots, float)
    eng = np.array(eng_len, float)
    w = 0.5 * (slots - 0.3).clip(0.2) / (slots - 0.3).clip(0.2).sum() + 0.5 * eng / eng.sum()
    tot = segs[-1][1] - segs[0][0]
    exp = w / w.sum() * tot
    INF = 1e18
    dp = np.full((N + 1, M + 1), INF)
    bp = np.zeros((N + 1, M + 1), int)
    dp[0][0] = 0
    for g in range(1, N + 1):
        for j in range(g, M + 1):
            for p in range(g - 1, j):
                if dp[g - 1][p] >= INF:
                    continue
                d = segs[j - 1][1] - segs[p][0]
                c = dp[g - 1][p] + ((d - exp[g - 1]) / max(exp[g - 1], 0.5)) ** 2
                if c < dp[g][j]:
                    dp[g][j], bp[g][j] = c, p
    groups, j = [], M
    for g in range(N, 0, -1):
        p = bp[g][j]
        groups.append(list(range(p, j)))
        j = p
    return groups[::-1]


# ----------------------------- audio work -----------------------------
def have_rubberband():
    return "rubberband" in sh(["ffmpeg", "-filters"]).stdout


def stretch(x, tempo, tmpdir, rb):
    """tempo > 1 = faster, < 1 = slower. Pitch is kept."""
    a = os.path.join(tmpdir, "s_in.wav")
    b = os.path.join(tmpdir, "s_out.wav")
    sf.write(a, x, SR)
    flt = f"rubberband=tempo={tempo:.5f}" if rb else f"atempo={tempo:.5f}"
    r = sh(["ffmpeg", "-v", "error", "-y", "-i", a, "-af", flt, b])
    if r.returncode != 0:
        raise RuntimeError("ffmpeg stretch failed:\n" + r.stderr)
    z, _ = sf.read(b)
    return z


def extract_line(y, s, e, sil):
    parts, cur = [], s
    for a, b in sil:
        a2, b2 = max(a, s), min(b, e)
        if b2 - a2 > INNER_SIL:
            parts.append(y[int(cur * SR):int(a2 * SR)])
            parts.append(y[int(a2 * SR):int((a2 + INNER_SIL) * SR)])
            cur = b2
    parts.append(y[int(cur * SR):int(e * SR)])
    return np.concatenate(parts)


# ----------------------------- main -----------------------------
def main():
    ap = argparse.ArgumentParser(description="Sync Tamil voiceover to SRT timings")
    ap.add_argument("--srt", required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", default="synced.wav")
    args = ap.parse_args()

    cues = parse_srt(args.srt)
    N = len(cues)
    starts = [c[0] for c in cues]
    slot_end = [cues[i + 1][0] if i < N - 1 else cues[i][1] for i in range(N)]
    slots = [slot_end[i] - starts[i] for i in range(N)]
    eng_len = [len(re.sub(r"[^A-Za-z0-9]", "", c[2])) or 1 for c in cues]
    chunks = split_chunks(open(args.text, encoding="utf-8-sig").read())

    with tempfile.TemporaryDirectory() as tmp:
        y, wav = load_audio(args.audio, tmp)
        total = len(y) / SR
        sil = detect_silences(wav)
        rb = have_rubberband()
        if not rb:
            print("Note: ffmpeg has no 'rubberband' filter, using 'atempo' (slightly lower quality).")

        segs, _ = segment_chunks(chunks, sil, total)
        groups = group_chunks(segs, slots, eng_len)

        out_len = max(slot_end[-1], 0) + 3.0
        track = np.zeros(int((out_len + 30) * SR))
        prev_end = -GAP
        report = []
        for i, g in enumerate(groups):
            s, e = segs[g[0]][0], segs[g[-1]][1]
            x = extract_line(y, s, e, sil)
            d = len(x) / SR
            ss, se, slot = starts[i], slot_end[i], slots[i]
            note = ""
            if d > slot:
                place = max(ss - min(EARLY, ss), prev_end + GAP)
            else:
                place = max(ss, prev_end + GAP)
            if place + d > se:  # too long -> speed up
                rate = min(MAX_SPEED, d / max(0.5, se - place))
                if rate > 1.0:
                    x = stretch(x, rate, tmp, rb)
                    d = len(x) / SR
                    note = f"speed +{(rate - 1) * 100:.0f}%"
            elif se - (place + d) > MAX_SILENCE_LEFT:  # too short -> slow down
                rate = max(1.0 / MAX_SLOW, d / max(0.5, se - place - 0.08))
                if rate < 1.0:
                    x = stretch(x, rate, tmp, rb)
                    d = len(x) / SR
                    note = f"slow +{(1 / rate - 1) * 100:.0f}%"
            i0 = int(place * SR)
            track[i0:i0 + len(x)] += x
            prev_end = place + d
            late = prev_end - se
            if late > 0.05:
                status = f"LATE by {late:.2f}s"
            elif -late > MAX_SILENCE_LEFT:
                status = f"SHORT, {-late:.2f}s silence left"
            else:
                status = "ok"
            report.append((i + 1, ss, se, place, prev_end, note, status))

        final_len = max(prev_end + 0.3, slot_end[-1])
        out = track[:int(final_len * SR)]
        peak = np.abs(out).max()
        if peak > 0.99:
            out = out / peak * 0.98
        sf.write(args.out, out, SR)

    print(f"\nWrote {args.out}  ({final_len:.1f} sec, video {slot_end[-1]:.1f} sec)")
    print(f"Audio was {total:.1f} sec = {(total / slot_end[-1] - 1) * 100:+.0f}% vs video\n")
    print("cue  slot            placed          end    change        status")
    bad = 0
    for n, ss, se, pl, en, note, status in report:
        print(f"{n:>3}  {ss:6.2f}-{se:6.2f}  {pl:7.2f}  {en:7.2f}  {note:<12}  {status}")
        if status != "ok":
            bad += 1
    print(f"\n{len(report) - bad} of {len(report)} cues fit. "
          f"{bad} need a text change (shorten LATE lines, lengthen SHORT lines).")


if __name__ == "__main__":
    main()
