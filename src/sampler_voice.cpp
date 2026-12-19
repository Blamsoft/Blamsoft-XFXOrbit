#include "sampler_voice.h"
#include "types.h"
#include "simd.h"
#include <math.h>
#include <string.h>

static const float kPi = 3.14159265358979323846f;

#ifdef SAMPLER_SELF_TEST
static int gAlignFullSearch = 0;
#endif

// Hann, overlap-add, and FFT twiddles. The twiddles are the same running
// product the radix loop used to form, stored once.
struct SamplerTrig {
	float hann[kBlurSize];
	float ola1024[1024];
	float ola2048[2048];
	float reNeg[9][256];
	float imNeg[9][256];
	float rePos[9][256];
	float imPos[9][256];
	SamplerTrig() {
		for (int i = 0; i < kBlurSize; i++)
			hann[i] = 0.5f - 0.5f * cosf(2.f * kPi * (float)i / (float)(kBlurSize - 1));
		for (int i = 0; i < 1024; i++)
			ola1024[i] = 0.5f - 0.5f * cosf(2.f * kPi * (float)i / 1024.f);
		for (int i = 0; i < 2048; i++)
			ola2048[i] = 0.5f - 0.5f * cosf(2.f * kPi * (float)i / 2048.f);
		for (int sign = -1; sign <= 1; sign += 2) {
			int stage = 0;
			for (int len = 2; len <= kBlurSize; len <<= 1, stage++) {
				float ang = (float)sign * 2.f * kPi / (float)len;
				float wRe = cosf(ang);
				float wIm = sinf(ang);
				float curRe = 1.f;
				float curIm = 0.f;
				int half = len >> 1;
				float* re = sign < 0 ? reNeg[stage] : rePos[stage];
				float* im = sign < 0 ? imNeg[stage] : imPos[stage];
				for (int k = 0; k < half; k++) {
					re[k] = curRe;
					im[k] = curIm;
					float nextRe = curRe * wRe - curIm * wIm;
					curIm = curRe * wIm + curIm * wRe;
					curRe = nextRe;
				}
			}
		}
	}
};

static const SamplerTrig kTrig;

static uint32_t xorshift32(uint32_t& state) {
	uint32_t x = state;
	x ^= x << 13;
	x ^= x >> 17;
	x ^= x << 5;
	if (x == 0)
		x = 0xA341316Cu;
	state = x;
	return x;
}

static float unitRand(uint32_t& state) {
	return (xorshift32(state) & 0xffff) / 65535.f;
}

static inline void readAt(SamplerStore& store, int buffer, int origin, int length, int index, float& l, float& r) {
	while (index < 0)
		index += length;
	while (index >= length)
		index -= length;
	store.read(buffer, origin + index, l, r);
}

static inline void readWrapped(SamplerStore& store, int buffer, int origin, int length, double pos, int interp, float& l, float& r);

static void readAbs(SamplerStore& store, int buffer, double frame, float& l, float& r) {
	int total = store.length(buffer);
	if (total < 1 || frame < -0.5 || frame >= (double)total - 0.5) {
		l = 0.f;
		r = 0.f;
		return;
	}
	int i0 = (int)frame;
	if (i0 < 0)
		i0 = 0;
	if (i0 >= total)
		i0 = total - 1;
	int i1 = i0 + 1;
	if (i1 >= total)
		i1 = total - 1;
	float frac = (float)(frame - (double)i0);
	if (frac < 0.f)
		frac = 0.f;
	if (frac > 1.f)
		frac = 1.f;
	float l0, r0, l1, r1;
	store.read(buffer, i0, l0, r0);
	store.read(buffer, i1, l1, r1);
	l = l0 + (l1 - l0) * frac;
	r = r0 + (r1 - r0) * frac;
}

static void mixLaw(float a, float b, float t, int law, float& o) {
	if (t < 0.f)
		t = 0.f;
	if (t > 1.f)
		t = 1.f;
	if (law == 0) {
		o = a * (1.f - t) + b * t;
		return;
	}
	float w0 = sqrtf(1.f - t);
	float w1 = sqrtf(t);
	o = a * w0 + b * w1;
	float cap = fabsf(a);
	float bb = fabsf(b);
	if (bb > cap)
		cap = bb;
	if (o > cap)
		o = cap;
	if (o < -cap)
		o = -cap;
}

// Whole-buffer loops have no audio outside the window. Slip the read
// position across the last n samples so the playhead arrives at the phase
// that continues into the loop start. The slip eases in and out (zero
// derivative at both ends), so value and slope match on the way in and on
// the way out. n is long enough that the momentary rate stays within about
// 8 percent of 1, which keeps the step under 1.1x and the level flat.
static void selectInLoopSeam(SamplerVoice& voice, SamplerStore& store, int buffer, int origin, int length, int wantN, float sampleRate) {
	(void)wantN;
	(void)sampleRate;
	float nat = 1e-5f;
	int scan = length - 1;
	if (scan > 1024)
		scan = 1024;
	for (int i = 0; i < scan; i++) {
		float l0, r0, l1, r1;
		readAt(store, buffer, origin, length, i, l0, r0);
		readAt(store, buffer, origin, length, i + 1, l1, r1);
		float d = fabsf(l1 - l0);
		if (d > nat)
			nat = d;
	}
	float s0, r0, s1, r1;
	readAt(store, buffer, origin, length, 0, s0, r0);
	readAt(store, buffer, origin, length, 1, s1, r1);
	float pred = 2.f * s0 - s1;
	float slope = s1 - s0;
	// A whole-loop scan is about half a millisecond on a long take. The
	// seam only needs a match near the join, so the window stays fixed.
	int from = 1;
	if (length > 1025)
		from = length - 1024;
	float minErr = 1e9f;
	for (int i = from; i < length; i++) {
		float a, ar, b, br;
		readAt(store, buffer, origin, length, i - 1, a, ar);
		readAt(store, buffer, origin, length, i, b, br);
		float err = fabsf(b - pred) + fabsf((b - a) - slope);
		if (err < minErr)
			minErr = err;
	}
	// Only nearly-best phase matches. A looser gate lets a sample two
	// steps away win just because it is closer to the loop end.
	float limit = minErr + 0.5f * nat;
	int bestI = length - 1;
	int bestAbs = length;
	for (int i = from; i < length; i++) {
		float a, ar, b, br;
		readAt(store, buffer, origin, length, i - 1, a, ar);
		readAt(store, buffer, origin, length, i, b, br);
		float err = fabsf(b - pred) + fabsf((b - a) - slope);
		if (err > limit)
			continue;
		int slip = i - (length - 1);
		if (slip > length / 2)
			slip -= length;
		if (slip < -length / 2)
			slip += length;
		int ad = slip < 0 ? -slip : slip;
		if (ad < bestAbs) {
			bestAbs = ad;
			bestI = i;
		}
	}
	float bestP = (float)bestI;
	float bestE = 1e9f;
	for (int k = -16; k <= 16; k++) {
		float p = (float)bestI + (float)k / 16.f;
		double x = (double)p;
		double len = (double)length;
		while (x < 0.0)
			x += len;
		while (x >= len)
			x -= len;
		int i0 = (int)x;
		float frac = (float)(x - (double)i0);
		int i1 = i0 + 1;
		if (i1 >= length)
			i1 = 0;
		int im = i0 - 1;
		if (im < 0)
			im = length - 1;
		float a, ar, b, br, c, cr;
		readAt(store, buffer, origin, length, im, a, ar);
		readAt(store, buffer, origin, length, i0, b, br);
		readAt(store, buffer, origin, length, i1, c, cr);
		float y0 = a + (b - a) * frac;
		float y1 = b + (c - b) * frac;
		float err = fabsf(y1 - pred) + fabsf((y1 - y0) - slope);
		if (err < bestE) {
			bestE = err;
			bestP = (float)x;
		}
	}
	float slip = bestP - (float)(length - 1);
	if (slip > (float)(length / 2))
		slip -= (float)length;
	if (slip < (float)(-length / 2))
		slip += (float)length;
	float ad = fabsf(slip);
	int n = (int)(1.5f * ad / 0.08f + 8.5f);
	if (n < 16)
		n = 16;
	int cap = length / 2;
	if (cap > 8192)
		cap = 8192;
	if (n > cap)
		n = cap;
	if (n > length - 2)
		n = length - 2;
	if (n < 2)
		n = 2;
	voice.loopFadeN = n;
	voice.loopSlip = slip;
	voice.loopLaw = 0;
	voice.loopSeam = 3;
}

// 1 pre-roll, 2 post-roll, 3 in-loop crossfade, 4 leave the join alone.
static void prepareLoopSeam(SamplerVoice& voice, SamplerStore& store, int buffer, int origin, int length, int wantN, float sampleRate) {
	if (voice.loopSeam != 0 || length < 4)
		return;
	float a, b, c, d, ar, br, cr, dr;
	readAt(store, buffer, origin, length, length - 2, a, ar);
	readAt(store, buffer, origin, length, length - 1, b, br);
	readAt(store, buffer, origin, length, 0, c, cr);
	readAt(store, buffer, origin, length, 1, d, dr);
	float jump = fabsf(c - b);
	float step = fabsf(b - a);
	float step2 = fabsf(d - c);
	if (step2 > step)
		step = step2;
	if (!(jump > step * 2.f + 1e-4f)) {
		voice.loopSeam = 4;
		voice.loopFadeN = 0;
		return;
	}
	int total = store.length(buffer);
	int pre = origin;
	if (pre < 0)
		pre = 0;
	int post = total - (origin + length);
	if (post < 0)
		post = 0;
	int n = wantN;
	if (n > length / 2)
		n = length / 2;
	if (pre > 0) {
		if (n > pre)
			n = pre;
		if (n >= 2) {
			voice.loopFadeN = n;
			voice.loopSeam = 1;
		}
	}
	if (voice.loopSeam == 0 && post > 0) {
		n = wantN;
		if (n > length / 2)
			n = length / 2;
		if (n > post)
			n = post;
		if (n >= 2) {
			voice.loopFadeN = n;
			voice.loopSeam = 2;
		}
	}
	if (voice.loopSeam == 0) {
		selectInLoopSeam(voice, store, buffer, origin, length, wantN, sampleRate);
		return;
	}
	n = voice.loopFadeN;
	double dot = 0.0;
	double ea = 0.0;
	double eb = 0.0;
	int stride = n > 64 ? n / 64 : 1;
	if (stride < 1)
		stride = 1;
	for (int i = 0; i < n; i += stride) {
		float al, ar2, bl, br2;
		if (voice.loopSeam == 1) {
			store.read(buffer, origin + length - n + i, al, ar2);
			store.read(buffer, origin - n + i, bl, br2);
		}
		else {
			store.read(buffer, origin + i, al, ar2);
			store.read(buffer, origin + length + i, bl, br2);
		}
		dot += (double)al * bl + (double)ar2 * br2;
		ea += (double)al * al + (double)ar2 * ar2;
		eb += (double)bl * bl + (double)br2 * br2;
	}
	float corr = (float)(dot / sqrt(ea * eb + 1e-20));
	voice.loopLaw = corr > 0.25f ? 0 : 1;
}

static void readLoop(SamplerVoice& voice, SamplerStore& store, int buffer, int origin, int length, double pos, int interp, int forward, float& l, float& r) {
	if (length < 1) {
		l = 0.f;
		r = 0.f;
		return;
	}
	double len = (double)length;
	double local = pos;
	while (local >= len)
		local -= len;
	while (local < 0.0)
		local += len;
	int mode = voice.loopSeam;
	int n = voice.loopFadeN;
	if (n > 1 && (mode == 1 || mode == 2 || mode == 3)) {
		if (mode == 1 && forward && local >= len - (double)n) {
			double i = local - (len - (double)n);
			float t = (float)((i + 1.0) / (double)n);
			float tl, tr, pl, pr;
			readWrapped(store, buffer, origin, length, local, interp, tl, tr);
			// The start of this region, not the audio before the start marker.
			readWrapped(store, buffer, origin, length, i, interp, pl, pr);
			mixLaw(tl, pl, t, voice.loopLaw, l);
			mixLaw(tr, pr, t, voice.loopLaw, r);
			return;
		}
		if (mode == 2 && forward && local < (double)n) {
			float t = (float)((local + 1.0) / (double)n);
			float hl, hr, pl, pr;
			readWrapped(store, buffer, origin, length, local, interp, hl, hr);
			// The end of this region, not the audio after the end marker.
			readWrapped(store, buffer, origin, length, len - (double)n + local, interp, pl, pr);
			mixLaw(pl, hl, t, voice.loopLaw, l);
			mixLaw(pr, hr, t, voice.loopLaw, r);
			return;
		}
		if (mode == 3 && forward && local >= len - (double)n) {
			double i = local - (len - (double)n);
			double denom = (double)(n - 1);
			if (denom < 1.0)
				denom = 1.0;
			double u = i / denom;
			if (u < 0.0)
				u = 0.0;
			if (u > 1.0)
				u = 1.0;
			double s = u * u * (3.0 - 2.0 * u);
			double p = (len - (double)n) + denom * u + (double)voice.loopSlip * s;
			readWrapped(store, buffer, origin, length, p, interp, l, r);
			return;
		}
	}
	readWrapped(store, buffer, origin, length, local, interp, l, r);
}

static inline void readWrapped(SamplerStore& store, int buffer, int origin, int length, double pos, int interp, float& l, float& r) {
	if (length < 1) {
		l = 0.f;
		r = 0.f;
		return;
	}
	while (pos >= (double)length)
		pos -= (double)length;
	while (pos < 0.0)
		pos += (double)length;
	int i0 = (int)pos;
	float frac = (float)(pos - (double)i0);
	if (interp == 0 || length < 4) {
		float l0, r0, l1, r1;
		readAt(store, buffer, origin, length, i0, l0, r0);
		readAt(store, buffer, origin, length, i0 + 1, l1, r1);
		l = l0 + (l1 - l0) * frac;
		r = r0 + (r1 - r0) * frac;
		return;
	}
	float lsm[4], rsm[4];
	for (int k = 0; k < 4; k++)
		readAt(store, buffer, origin, length, i0 - 1 + k, lsm[k], rsm[k]);
	float t = frac;
	float t2 = t * t;
	float t3 = t2 * t;
	float h0 = -0.5f * t3 + t2 - 0.5f * t;
	float h1 = 1.5f * t3 - 2.5f * t2 + 1.f;
	float h2 = -1.5f * t3 + 2.f * t2 + 0.5f * t;
	float h3 = 0.5f * t3 - 0.5f * t2;
	l = h0 * lsm[0] + h1 * lsm[1] + h2 * lsm[2] + h3 * lsm[3];
	r = h0 * rsm[0] + h1 * rsm[1] + h2 * rsm[2] + h3 * rsm[3];
}

void samplerVoiceSeek(SamplerVoice& voice, int length, int reverse, int grainPhase) {
	if (length < 1)
		length = 1;
	double start = reverse ? (double)(length - 1) : 0.0;
	voice.phase = start;
	voice.analysis = start;
	voice.stretchOrigin = start;
	voice.stretchPrevOrigin = start;
	voice.readPos = start;
	voice.readValid = 0;
	voice.stretchAge = 0;
	voice.stretchHasPrev = 0;
	voice.stretchDry = 1;
	voice.stretchFrame = 1024;
	voice.stretchHop = 0;
	(void)grainPhase;
	voice.loopSeam = 0;
	voice.loopFadeN = 0;
	voice.loopLaw = 0;
	voice.loopSlip = 0.f;
	voice.grainTimer = 1000000;
	voice.grainScanPos = start;
	voice.blurDryE = 0.f;
	voice.blurWetE = 0.f;
	voice.played = 0.0;
	voice.alignOn = 0;
	voice.alignReady = 0;
	voice.blurFill = 0;
	voice.blurHop = 0;
	voice.blurReady = 0;
	voice.seek = 0;
	for (int i = 0; i < kStretchFrame; i++) {
		voice.stretchL[i] = 0.f;
		voice.stretchR[i] = 0.f;
		voice.prevL[i] = 0.f;
		voice.prevR[i] = 0.f;
	}
	for (int i = 0; i < kSamplerGrains; i++) {
		voice.grainPos[i] = start;
		voice.grainAge[i] = 0;
		voice.grainLen[i] = 0;
	}
	for (int i = 0; i < kBlurSize; i++) {
		voice.blurL[i] = 0.f;
		voice.blurR[i] = 0.f;
		voice.blurMagL[i] = 0.f;
		voice.blurMagR[i] = 0.f;
		voice.blurMixL[i] = 0.f;
		voice.blurMixR[i] = 0.f;
	}
}

static void renderTape(SamplerVoice& voice, SamplerStore& store, int buffer, int origin, int length, const SamplerRender& render, float& outL, float& outR) {
	float4x32 out = {0.f, 0.f, 0.f, 0.f};
	if (length < 2) {
		outL = 0.f;
		outR = 0.f;
		return;
	}
	float rate = render.timeRate * render.pitchRatio;
	if (!render.holdPhase && rate == 0.f) {
		outL = 0.f;
		outR = 0.f;
		return;
	}
	double len = (double)length;
	while (voice.phase >= len)
		voice.phase -= len;
	while (voice.phase < 0.0)
		voice.phase += len;
	voice.readPos = voice.phase;
	voice.readValid = 1;
	float l, r;
	if (render.loopFade > 1)
		prepareLoopSeam(voice, store, buffer, origin, length, render.loopFade, render.sampleRate);
	int forward = rate >= 0.f ? 1 : 0;
	readLoop(voice, store, buffer, origin, length, voice.phase, render.interp, forward, l, r);
	if (!render.holdPhase) {
		voice.phase += (double)rate;
		while (voice.phase >= len)
			voice.phase -= len;
		while (voice.phase < 0.0)
			voice.phase += len;
	}
	out[0] = l * voice.level;
	out[1] = r * voice.level;
	outL = out[0];
	outR = out[1];
}

// Periodic Hann over `frame` samples. With a hop of half that length,
// hann(i) + hann(i + hop) is exactly 1.
static float olaHann(int i, int frame) {
	if (frame == 1024 && (unsigned)i < 1024u)
		return kTrig.ola1024[i];
	if (frame == 2048 && (unsigned)i < 2048u)
		return kTrig.ola2048[i];
	return 0.5f - 0.5f * cosf(2.f * kPi * (float)i / (float)frame);
}

// Pitch ratios under 0.5 make the output period longer than a 1024-sample
// grain, so the overlap cannot see a whole cycle. Those notes use 2048.
static int stretchFrameFor(float pitch) {
	return pitch < 0.5f ? 2048 : 1024;
}

// Each grain is read at the musical pitch spacing. SPEED only advances the
// nominal hop, which sets the length. The next grain is placed where a
// normalized correlation says its first half continues the previous grain
// at that same spacing. When pitch and speed match, that place is exactly
// the nominal hop, and the overlap-add is the signal a tape read would
// produce. The first hop of a note has nothing to overlap, so it plays the
// slice start at full level.
static int floorToInt(double x) {
	int i = (int)x;
	if ((double)i > x)
		i--;
	return i;
}

static float4x32 splat4(float x) {
	float4x32 v = {x, x, x, x};
	return v;
}

static void lane4(float4x32 v, float* o) {
	o[0] = v[0];
	o[1] = v[1];
	o[2] = v[2];
	o[3] = v[3];
}

static void considerAlign(double ncc, int d, double& best, double& bestD) {
	bool closer = ncc >= best && fabs((double)d) < fabs(bestD);
	if (ncc > best || closer) {
		best = ncc;
		bestD = (double)d;
	}
}

static int alignRadiusOf(float pitch, float sampleRate) {
	float host = sampleRate > 1000.f ? sampleRate : 48000.f;
	int tenMs = (int)(0.010f * host + 0.5f);
	if (tenMs < 64)
		tenMs = 64;
	int radius = (int)((float)tenMs / pitch + 0.5f);
	if (radius < tenMs)
		radius = tenMs;
	if (radius > 4096)
		radius = 4096;
	return radius;
}

static double targetEnergy(const float* tgtL, const float* tgtR, int hop) {
	double e = 0.0;
	for (int k = 0; k < hop; k++)
		e += (double)tgtL[k] * tgtL[k] + (double)tgtR[k] * tgtR[k];
	return e;
}

#ifdef SAMPLER_SELF_TEST
// Original search, kept for the alignment self-test.
static void alignScalar(SamplerStore& store, int buffer, int origin, int length, const float* tgtL, const float* tgtR, double nominal, double step, int hop, int radius, int interp, double& best, double& bestD) {
#ifdef SAMPLER_SELF_TEST
	gAlignFullSearch++;
#endif
	best = -1e300;
	bestD = 0.0;
	int stride = radius > 512 ? 4 : 1;
	for (int pass = 0; pass < 2; pass++) {
		int d0 = pass == 0 ? -radius : (int)bestD - stride;
		int d1 = pass == 0 ? radius : (int)bestD + stride;
		int stepD = pass == 0 ? stride : 1;
		if (d0 < -radius)
			d0 = -radius;
		if (d1 > radius)
			d1 = radius;
		for (int d = d0; d <= d1; d += stepD) {
			double corr = 0.0;
			double eCand = 0.0;
			double eTgt = 0.0;
			double at = nominal + (double)d;
			for (int k = 0; k < hop; k++) {
				float sl, sr;
				readWrapped(store, buffer, origin, length, at + (double)k * step, interp, sl, sr);
				float tl = tgtL[k];
				float tr = tgtR[k];
				corr += (double)sl * tl + (double)sr * tr;
				eCand += (double)sl * sl + (double)sr * sr;
				eTgt += (double)tl * tl + (double)tr * tr;
			}
			double ncc = corr / sqrt(eCand * eTgt + 1e-20);
			considerAlign(ncc, d, best, bestD);
		}
	}
}
#endif

static int alignPrepare(SamplerVoice& voice, SamplerStore& store, int buffer, int origin, int length, double nominal, double step, int hop, int radius, int interp) {
	if (hop < 1 || hop > kAlignHop || radius < 0 || length < 1)
		return 0;
	int linear = (interp == 0 || length < 4) ? 1 : 0;
	double kSpan = (double)(hop - 1) * step;
	double lo = nominal - (double)radius;
	double hi = nominal + (double)radius;
	if (kSpan >= 0.0)
		hi += kSpan;
	else
		lo += kSpan;
	int win0 = floorToInt(lo) - 2;
	int win1 = floorToInt(hi) + 3;
	int winN = win1 - win0 + 1;
	if (winN < 8 || winN > kAlignScratch)
		return 0;
	for (int n = 0; n < winN; n++)
		readAt(store, buffer, origin, length, win0 + n, voice.alignScratchL[n], voice.alignScratchR[n]);
	for (int k = 0; k < hop; k++) {
		double pos = nominal + (double)k * step;
		int u = floorToInt(pos);
		float t = (float)(pos - (double)u);
		voice.alignBase[k] = u;
		if (linear) {
			voice.alignW0[k] = 0.f;
			voice.alignW1[k] = 0.f;
			voice.alignW2[k] = t;
			voice.alignW3[k] = 0.f;
		}
		else {
			float t2 = t * t;
			float t3 = t2 * t;
			voice.alignW0[k] = -0.5f * t3 + t2 - 0.5f * t;
			voice.alignW1[k] = 1.5f * t3 - 2.5f * t2 + 1.f;
			voice.alignW2[k] = -1.5f * t3 + 2.f * t2 + 0.5f * t;
			voice.alignW3[k] = 0.5f * t3 - 0.5f * t2;
		}
	}
	int iMin = 0x7fffffff;
	int iMax = -0x7fffffff;
	int pad = linear ? 0 : 1;
	int extra = linear ? 1 : 2;
	for (int k = 0; k < hop; k++) {
		int i = voice.alignBase[k] - radius - win0 - pad;
		int j = voice.alignBase[k] + radius - win0 + extra;
		if (i < iMin)
			iMin = i;
		if (j > iMax)
			iMax = j;
	}
	if (iMin < 0 || iMax >= winN)
		return 0;
	voice.alignWin0 = win0;
	voice.alignWinN = winN;
	voice.alignLinear = linear;
	voice.alignHop = hop;
	return 1;
}

#if defined(__GNUC__)
__attribute__((optimize("O3"), noinline))
#endif
static void scoreOne(const SamplerVoice& voice, const float* tgtL, const float* tgtR, int d, double& best, double& bestD) {
	double corr = 0.0;
	double eCand = 0.0;
	int hop = voice.alignHop;
	int win0 = voice.alignWin0;
	const float* L = voice.alignScratchL;
	const float* R = voice.alignScratchR;
	if (voice.alignLinear) {
		for (int k = 0; k < hop; k++) {
			int i = voice.alignBase[k] + d - win0;
			float frac = voice.alignW2[k];
			float l0 = L[i];
			float l1 = L[i + 1];
			float r0 = R[i];
			float r1 = R[i + 1];
			float sl = l0 + (l1 - l0) * frac;
			float sr = r0 + (r1 - r0) * frac;
			float tl = tgtL[k];
			float tr = tgtR[k];
			corr += (double)sl * tl + (double)sr * tr;
			eCand += (double)sl * sl + (double)sr * sr;
		}
	}
	else {
		for (int k = 0; k < hop; k++) {
			int i = voice.alignBase[k] + d - win0;
			float h0 = voice.alignW0[k];
			float h1 = voice.alignW1[k];
			float h2 = voice.alignW2[k];
			float h3 = voice.alignW3[k];
			float sl = h0 * L[i - 1] + h1 * L[i] + h2 * L[i + 1] + h3 * L[i + 2];
			float sr = h0 * R[i - 1] + h1 * R[i] + h2 * R[i + 1] + h3 * R[i + 2];
			float tl = tgtL[k];
			float tr = tgtR[k];
			corr += (double)sl * tl + (double)sr * tr;
			eCand += (double)sl * sl + (double)sr * sr;
		}
	}
	double ncc = corr / sqrt(eCand * voice.alignETgt + 1e-20);
	considerAlign(ncc, d, best, bestD);
}

#if defined(__GNUC__)
__attribute__((optimize("O3"), noinline))
#endif
static void scoreFour(const SamplerVoice& voice, const float* tgtL, const float* tgtR, int d, int stepD, double& best, double& bestD) {
	double corr[4] = {0.0, 0.0, 0.0, 0.0};
	double eCand[4] = {0.0, 0.0, 0.0, 0.0};
	int hop = voice.alignHop;
	int win0 = voice.alignWin0;
	const float* L = voice.alignScratchL;
	const float* R = voice.alignScratchR;
	int sd = stepD;
	if (voice.alignLinear) {
		for (int k = 0; k < hop; k++) {
			int i = voice.alignBase[k] + d - win0;
			float frac = voice.alignW2[k];
			float4x32 l0 = {L[i], L[i + sd], L[i + 2 * sd], L[i + 3 * sd]};
			float4x32 l1 = {L[i + 1], L[i + sd + 1], L[i + 2 * sd + 1], L[i + 3 * sd + 1]};
			float4x32 r0 = {R[i], R[i + sd], R[i + 2 * sd], R[i + 3 * sd]};
			float4x32 r1 = {R[i + 1], R[i + sd + 1], R[i + 2 * sd + 1], R[i + 3 * sd + 1]};
			float4x32 fv = splat4(frac);
			float4x32 dl = l1 - l0;
			float4x32 dr = r1 - r0;
			float4x32 sl = l0 + dl * fv;
			float4x32 sr = r0 + dr * fv;
			float sln[4], srn[4];
			lane4(sl, sln);
			lane4(sr, srn);
			float tl = tgtL[k];
			float tr = tgtR[k];
			for (int lane = 0; lane < 4; lane++) {
				corr[lane] += (double)sln[lane] * tl + (double)srn[lane] * tr;
				eCand[lane] += (double)sln[lane] * sln[lane] + (double)srn[lane] * srn[lane];
			}
		}
	}
	else {
		for (int k = 0; k < hop; k++) {
			int i = voice.alignBase[k] + d - win0;
			float4x32 h0 = splat4(voice.alignW0[k]);
			float4x32 h1 = splat4(voice.alignW1[k]);
			float4x32 h2 = splat4(voice.alignW2[k]);
			float4x32 h3 = splat4(voice.alignW3[k]);
			float4x32 l0 = {L[i - 1], L[i - 1 + sd], L[i - 1 + 2 * sd], L[i - 1 + 3 * sd]};
			float4x32 l1 = {L[i], L[i + sd], L[i + 2 * sd], L[i + 3 * sd]};
			float4x32 l2 = {L[i + 1], L[i + 1 + sd], L[i + 1 + 2 * sd], L[i + 1 + 3 * sd]};
			float4x32 l3 = {L[i + 2], L[i + 2 + sd], L[i + 2 + 2 * sd], L[i + 2 + 3 * sd]};
			float4x32 r0 = {R[i - 1], R[i - 1 + sd], R[i - 1 + 2 * sd], R[i - 1 + 3 * sd]};
			float4x32 r1 = {R[i], R[i + sd], R[i + 2 * sd], R[i + 3 * sd]};
			float4x32 r2 = {R[i + 1], R[i + 1 + sd], R[i + 1 + 2 * sd], R[i + 1 + 3 * sd]};
			float4x32 r3 = {R[i + 2], R[i + 2 + sd], R[i + 2 + 2 * sd], R[i + 2 + 3 * sd]};
			float4x32 sl = h0 * l0 + h1 * l1 + h2 * l2 + h3 * l3;
			float4x32 sr = h0 * r0 + h1 * r1 + h2 * r2 + h3 * r3;
			float sln[4], srn[4];
			lane4(sl, sln);
			lane4(sr, srn);
			float tl = tgtL[k];
			float tr = tgtR[k];
			for (int lane = 0; lane < 4; lane++) {
				corr[lane] += (double)sln[lane] * tl + (double)srn[lane] * tr;
				eCand[lane] += (double)sln[lane] * sln[lane] + (double)srn[lane] * srn[lane];
			}
		}
	}
	for (int lane = 0; lane < 4; lane++) {
		double ncc = corr[lane] / sqrt(eCand[lane] * voice.alignETgt + 1e-20);
		considerAlign(ncc, d + lane * stepD, best, bestD);
	}
}

static void alignPassReset(SamplerVoice& voice, int pass) {
	int radius = voice.alignRadius;
	int stride = voice.alignStride;
	int d0 = pass == 0 ? -radius : (int)voice.alignBestD - stride;
	int d1 = pass == 0 ? radius : (int)voice.alignBestD + stride;
	int stepD = pass == 0 ? stride : 1;
	if (d0 < -radius)
		d0 = -radius;
	if (d1 > radius)
		d1 = radius;
	voice.alignPass = pass;
	voice.alignD0 = d0;
	voice.alignD1 = d1;
	voice.alignStepD = stepD;
	voice.alignCursor = d0;
}

static int alignRowsFit(int radius, int hop) {
	int nd = radius * 2 + 1;
	if (radius > 512 || nd > kAlignCorrN || hop < 1 || hop > kAlignHop)
		return 0;
	return 1;
}

#if defined(__GNUC__)
__attribute__((optimize("O3"), noinline))
#endif
static void alignScoreRows(SamplerVoice& voice, const float* tgtL, const float* tgtR, int k0, int k1) {
	int radius = voice.alignRadius;
	int nd = radius * 2 + 1;
	int win0 = voice.alignWin0;
	const float* L = voice.alignScratchL;
	const float* R = voice.alignScratchR;
	for (int k = k0; k < k1; k++) {
		float tl = tgtL[k];
		float tr = tgtR[k];
		int origin = voice.alignBase[k] - win0 - radius;
		if (voice.alignLinear) {
			float frac = voice.alignW2[k];
			for (int n = 0; n < nd; n++) {
				int i = origin + n;
				float l0 = L[i];
				float l1 = L[i + 1];
				float r0 = R[i];
				float r1 = R[i + 1];
				float sl = l0 + (l1 - l0) * frac;
				float sr = r0 + (r1 - r0) * frac;
				voice.alignCorr[n] += (double)sl * tl + (double)sr * tr;
				voice.alignEner[n] += (double)sl * sl + (double)sr * sr;
			}
		}
		else {
			float h0 = voice.alignW0[k];
			float h1 = voice.alignW1[k];
			float h2 = voice.alignW2[k];
			float h3 = voice.alignW3[k];
			for (int n = 0; n < nd; n++) {
				int i = origin + n;
				float sl = h0 * L[i - 1] + h1 * L[i] + h2 * L[i + 1] + h3 * L[i + 2];
				float sr = h0 * R[i - 1] + h1 * R[i] + h2 * R[i + 1] + h3 * R[i + 2];
				voice.alignCorr[n] += (double)sl * tl + (double)sr * tr;
				voice.alignEner[n] += (double)sl * sl + (double)sr * sr;
			}
		}
	}
}

static void alignFinishRows(SamplerVoice& voice) {
	int radius = voice.alignRadius;
	int nd = radius * 2 + 1;
	double best = -1e300;
	double bestD = 0.0;
	double eTgt = voice.alignETgt;
	for (int n = 0; n < nd; n++) {
		double ncc = voice.alignCorr[n] / sqrt(voice.alignEner[n] * eTgt + 1e-20);
		considerAlign(ncc, n - radius, best, bestD);
	}
	voice.alignBest = best;
	voice.alignBestD = bestD;
	voice.alignReady = 1;
	voice.alignOn = 0;
	voice.alignRows = 0;
}

static void alignConsumeRows(SamplerVoice& voice, const float* tgtL, const float* tgtR, int budget) {
	int hop = voice.alignHop;
	int k = voice.alignK;
	if (k < 0)
		k = 0;
	int k1 = k + budget;
	if (k1 > hop)
		k1 = hop;
	if (k1 > k)
		alignScoreRows(voice, tgtL, tgtR, k, k1);
	voice.alignK = k1;
	if (k1 >= hop)
		alignFinishRows(voice);
}

static void alignConsume(SamplerVoice& voice, const float* tgtL, const float* tgtR, int budget) {
	int left = budget;
	while (left > 0 && voice.alignOn && !voice.alignReady) {
		if (voice.alignCursor > voice.alignD1) {
			if (voice.alignPass == 0) {
				alignPassReset(voice, 1);
				continue;
			}
			voice.alignReady = 1;
			voice.alignOn = 0;
			return;
		}
		int stepD = voice.alignStepD;
		int d = voice.alignCursor;
		if (left >= 4 && d + 3 * stepD <= voice.alignD1) {
			scoreFour(voice, tgtL, tgtR, d, stepD, voice.alignBest, voice.alignBestD);
			voice.alignCursor = d + 4 * stepD;
			left -= 4;
		}
		else {
			scoreOne(voice, tgtL, tgtR, d, voice.alignBest, voice.alignBestD);
			voice.alignCursor = d + stepD;
			left -= 1;
		}
	}
}

static void alignZeroRows(SamplerVoice& voice, int radius) {
	int nd = radius * 2 + 1;
	for (int n = 0; n < nd; n++) {
		voice.alignCorr[n] = 0.0;
		voice.alignEner[n] = 0.0;
	}
	voice.alignRows = 1;
	voice.alignK = 0;
}

static int alignSync(SamplerVoice& voice, SamplerStore& store, int buffer, int origin, int length, const float* tgtL, const float* tgtR, double nominal, double step, int hop, int radius, int interp, double& bestD) {
#ifdef SAMPLER_SELF_TEST
	// The audio fallback searches at most 64 offsets. Anything wider is the
	// unbounded search the timing test rejects.
	if (radius > 64)
		gAlignFullSearch++;
#endif
	if (!alignPrepare(voice, store, buffer, origin, length, nominal, step, hop, radius, interp))
		return 0;
	voice.alignRadius = radius;
	voice.alignStride = radius > 512 ? 4 : 1;
	voice.alignBest = -1e300;
	voice.alignBestD = 0.0;
	voice.alignETgt = targetEnergy(tgtL, tgtR, hop);
	voice.alignOn = 1;
	voice.alignReady = 0;
	if (alignRowsFit(radius, hop)) {
		alignZeroRows(voice, radius);
		alignConsumeRows(voice, tgtL, tgtR, hop);
	}
	else {
		voice.alignRows = 0;
		alignPassReset(voice, 0);
		alignConsume(voice, tgtL, tgtR, 1 << 30);
	}
	bestD = voice.alignBestD;
	voice.alignOn = 0;
	voice.alignReady = 0;
	voice.alignRows = 0;
	return 1;
}

static int alignMemoTake(SamplerAlignMemo* memo, SamplerStore& store, int buffer, int origin, int length, const float* tgtL, const float* tgtR, double nominal, double step, int hop, int radius, int interp, double& bestD) {
	if (!memo || !memo->valid || hop < 1 || hop > kAlignHop || buffer < 0 || buffer > 1)
		return 0;
	if (memo->nominal != nominal || memo->step != step || memo->hop != hop)
		return 0;
	if (memo->radius != radius || memo->interp != interp || memo->buffer != buffer)
		return 0;
	if (memo->origin != origin || memo->length != length)
		return 0;
	if (memo->gen != store.gen[buffer].load())
		return 0;
	if (memcmp(memo->tgtL, tgtL, sizeof(float) * (size_t)hop) != 0)
		return 0;
	if (memcmp(memo->tgtR, tgtR, sizeof(float) * (size_t)hop) != 0)
		return 0;
	bestD = memo->bestD;
	return 1;
}

static void alignMemoSave(SamplerAlignMemo* memo, SamplerStore& store, int buffer, int origin, int length, const float* tgtL, const float* tgtR, double nominal, double step, int hop, int radius, int interp, double bestD) {
	if (!memo || hop < 1 || hop > kAlignHop || buffer < 0 || buffer > 1)
		return;
	memo->valid = 1;
	memo->nominal = nominal;
	memo->step = step;
	memo->bestD = bestD;
	memo->hop = hop;
	memo->radius = radius;
	memo->interp = interp;
	memo->buffer = buffer;
	memo->origin = origin;
	memo->length = length;
	memo->gen = store.gen[buffer].load();
	memcpy(memo->tgtL, tgtL, sizeof(float) * (size_t)hop);
	memcpy(memo->tgtR, tgtR, sizeof(float) * (size_t)hop);
}

// Returns 1 when this voice should run the speculative search.
// A null memo means the voice is alone, so it always runs its own.
static int alignSpecClaim(SamplerAlignMemo* memo, double target, double step, int hop, int radius, int interp, int buffer, int origin, int length, unsigned gen) {
	if (!memo)
		return 1;
	if (memo->specOn && memo->specTarget == target && memo->specStep == step && memo->specHop == hop && memo->specRadius == radius && memo->specInterp == interp && memo->specBuffer == buffer && memo->specOrigin == origin && memo->specLength == length && memo->specGen == gen)
		return 0;
	memo->specOn = 1;
	memo->specTarget = target;
	memo->specStep = step;
	memo->specHop = hop;
	memo->specRadius = radius;
	memo->specInterp = interp;
	memo->specBuffer = buffer;
	memo->specOrigin = origin;
	memo->specLength = length;
	memo->specGen = gen;
	return 1;
}

static int alignTake(SamplerVoice& voice, SamplerStore& store, int buffer, int origin, int length, double nominal, double step, int hop, int radius, int interp, double& bestD) {
	if (!voice.alignReady)
		return 0;
	if (buffer < 0 || buffer > 1)
		return 0;
	if (voice.alignTarget != nominal || voice.alignStep != step || voice.alignHop != hop)
		return 0;
	if (voice.alignRadius != radius || voice.alignInterp != interp || voice.alignBuffer != buffer)
		return 0;
	if (voice.alignOrigin != origin || voice.alignLength != length)
		return 0;
	if (voice.alignGen != store.gen[buffer].load())
		return 0;
	bestD = voice.alignBestD;
	voice.alignReady = 0;
	return 1;
}

static void alignBegin(SamplerVoice& voice, SamplerAlignMemo* memo, SamplerStore& store, int buffer, int origin, int length, double nominal, double step, int hop, int radius, int interp, double rate) {
	voice.alignOn = 0;
	voice.alignReady = 0;
	voice.alignRows = 0;
	if (hop < 1 || buffer < 0 || buffer > 1)
		return;
	double target = nominal;
	for (int i = 0; i < hop; i++)
		target += rate;
	// The next grain wraps analysis into [0, length). The prediction has to
	// land on that same sample or the prepared search misses at the join.
	double len = (double)length;
	if (len > 0.0) {
		while (target >= len)
			target -= len;
		while (target < 0.0)
			target += len;
	}
	if (!alignSpecClaim(memo, target, step, hop, radius, interp, buffer, origin, length, store.gen[buffer].load()))
		return;
	const float* tgtL = voice.stretchL + hop;
	const float* tgtR = voice.stretchR + hop;
	if (!alignPrepare(voice, store, buffer, origin, length, target, step, hop, radius, interp)) {
		if (memo)
			memo->specOn = 0;
		return;
	}
	voice.alignTarget = target;
	voice.alignWalk = nominal;
	voice.alignRate = rate;
	voice.alignStep = step;
	voice.alignHop = hop;
	voice.alignRadius = radius;
	voice.alignInterp = interp;
	voice.alignBuffer = buffer;
	voice.alignOrigin = origin;
	voice.alignLength = length;
	voice.alignGen = store.gen[buffer].load();
	voice.alignStride = radius > 512 ? 4 : 1;
	voice.alignBest = -1e300;
	voice.alignBestD = 0.0;
	voice.alignETgt = targetEnergy(tgtL, tgtR, hop);
	voice.alignOn = 1;
	voice.alignReady = 0;
	if (alignRowsFit(radius, hop))
		alignZeroRows(voice, radius);
	else {
		voice.alignRows = 0;
		alignPassReset(voice, 0);
	}
}

static void alignAdvance(SamplerVoice& voice, SamplerAlignMemo* memo, double rate, int hold) {
	if (hold || rate != voice.alignRate) {
		if ((voice.alignOn || voice.alignReady) && memo)
			memo->specOn = 0;
		voice.alignOn = 0;
		voice.alignReady = 0;
		voice.alignRows = 0;
		return;
	}
	if (!voice.alignOn && !voice.alignReady)
		return;
	voice.alignWalk += rate;
	if (voice.alignOn && !voice.alignReady && voice.alignHop > 0) {
		const float* tgtL = voice.stretchL + voice.alignHop;
		const float* tgtR = voice.stretchR + voice.alignHop;
		if (voice.alignRows)
			alignConsumeRows(voice, tgtL, tgtR, 1);
		else
			alignConsume(voice, tgtL, tgtR, 2);
	}
}

static void renderStretch(SamplerVoice& voice, SamplerStore& store, int buffer, int origin, int length, const SamplerRender& render, float& outL, float& outR) {
	if (length < 2) {
		outL = 0.f;
		outR = 0.f;
		voice.alignOn = 0;
		voice.alignReady = 0;
		voice.alignRows = 0;
		return;
	}
	float pitchAbs = render.pitchRatio < 0.f ? -render.pitchRatio : render.pitchRatio;
	float speedAbs = render.timeRate < 0.f ? -render.timeRate : render.timeRate;
	// No time-stretch: the read is the same tape path as ENGINE OFF, so a
	// ratio of 1 is the recorded signal rather than a splice.
	if (pitchAbs > 0.001f && fabsf(pitchAbs - speedAbs) < 1e-3f) {
		voice.phase = voice.analysis;
		SamplerRender tape = render;
		float dir = render.timeRate < 0.f ? -1.f : 1.f;
		tape.timeRate = dir * pitchAbs;
		tape.pitchRatio = 1.f;
		tape.engine = 0;
		renderTape(voice, store, buffer, origin, length, tape, outL, outR);
		voice.analysis = voice.phase;
		voice.stretchAge = 0;
		voice.stretchHasPrev = 0;
		voice.alignOn = 0;
		voice.alignReady = 0;
		voice.alignRows = 0;
		return;
	}
	int playHop = voice.stretchHop > 1 ? voice.stretchHop : 512;
	if (voice.stretchAge <= 0 || voice.stretchAge >= playHop) {
		float pitch = render.pitchRatio;
		if (pitch < 0.f)
			pitch = -pitch;
		if (pitch < 0.001f)
			pitch = 0.001f;
		double dir = render.timeRate < 0.f ? -1.0 : 1.0;
		double speed = render.timeRate < 0.f ? -(double)render.timeRate : (double)render.timeRate;
		double len = (double)length;
		while (voice.analysis >= len)
			voice.analysis -= len;
		while (voice.analysis < 0.0)
			voice.analysis += len;
		double nominal = voice.analysis;
		double step = (double)pitch * dir;
		int frame = stretchFrameFor(pitch);
		int hop = frame / 2;
		int prevHop = voice.stretchHop;
		int prevFrame = voice.stretchFrame;
		double frameStart = nominal;
		bool continuous = fabs((double)pitch - speed) < 1e-4;
		bool canOverlap = voice.stretchHasPrev && prevHop == hop && prevFrame == frame;
		if (canOverlap) {
			memcpy(voice.prevL, voice.stretchL, sizeof(float) * (size_t)prevFrame);
			memcpy(voice.prevR, voice.stretchR, sizeof(float) * (size_t)prevFrame);
			voice.stretchPrevOrigin = voice.stretchOrigin;
		}
		if (canOverlap && continuous) {
			frameStart = nominal;
			voice.stretchDry = 0;
		}
		else if (canOverlap) {
			int radius = alignRadiusOf(pitch, render.sampleRate);
			double bestD = 0.0;
			const float* tgtL = voice.prevL + hop;
			const float* tgtR = voice.prevR + hop;
			SamplerAlignMemo* memo = render.alignMemo;
			if (alignMemoTake(memo, store, buffer, origin, length, tgtL, tgtR, nominal, step, hop, radius, render.interp, bestD)) {
			}
			else if (alignTake(voice, store, buffer, origin, length, nominal, step, hop, radius, render.interp, bestD))
				alignMemoSave(memo, store, buffer, origin, length, tgtL, tgtR, nominal, step, hop, radius, render.interp, bestD);
			else {
				// A full-radius search is about half a millisecond. On a miss,
				// search a small window around the last offset so the audio
				// thread stays inside one sample.
				double center = 0.0;
				if (voice.alignLastOk && fabs(voice.alignLastD) <= (double)radius)
					center = voice.alignLastD;
				int small = radius < 64 ? radius : 64;
				double localD = 0.0;
				if (alignSync(voice, store, buffer, origin, length, tgtL, tgtR, nominal + center, step, hop, small, render.interp, localD))
					bestD = center + localD;
				else
					bestD = center;
			}
			voice.alignLastOk = 1;
			voice.alignLastD = bestD;
			voice.alignLastStep = step;
			frameStart = nominal + bestD;
			voice.stretchDry = 0;
		}
		else {
			voice.stretchDry = 1;
		}
		if (render.loopFade > 1)
			prepareLoopSeam(voice, store, buffer, origin, length, render.loopFade, render.sampleRate);
		int forward = step >= 0.0 ? 1 : 0;
		double cursor = frameStart;
		for (int i = 0; i < frame; i++) {
			float l, r;
			readLoop(voice, store, buffer, origin, length, cursor, render.interp, forward, l, r);
			voice.stretchL[i] = l;
			voice.stretchR[i] = r;
			cursor += step;
		}
		voice.stretchOrigin = frameStart;
		voice.stretchFrame = frame;
		voice.stretchHop = hop;
		voice.analysis = nominal + (double)hop * speed * dir;
		voice.stretchHasPrev = 1;
		voice.stretchAge = 0;
		playHop = hop;
		alignBegin(voice, render.alignMemo, store, buffer, origin, length, nominal, step, hop, alignRadiusOf(pitch, render.sampleRate), render.interp, (double)render.timeRate);
	}
	int age = voice.stretchAge;
	int hop = voice.stretchHop > 1 ? voice.stretchHop : playHop;
	int frame = voice.stretchFrame > 1 ? voice.stretchFrame : hop * 2;
	double dirNow = render.timeRate < 0.f ? -1.0 : 1.0;
	float pitchNow = render.pitchRatio;
	if (pitchNow < 0.f)
		pitchNow = -pitchNow;
	if (pitchNow < 0.001f)
		pitchNow = 0.001f;
	double stepNow = (double)pitchNow * dirNow;
	float l, r;
	if (voice.stretchDry) {
		l = voice.stretchL[age];
		r = voice.stretchR[age];
		voice.readPos = voice.stretchOrigin + (double)age * stepNow;
	}
	else {
		int tail = hop + age;
		if (tail >= frame)
			tail = frame - 1;
		float rise = olaHann(age, frame);
		float fall = olaHann(tail, frame);
		float sum = rise + fall;
		if (sum < 1e-5f)
			sum = 1.f;
		l = (voice.prevL[tail] * fall + voice.stretchL[age] * rise) / sum;
		r = (voice.prevR[tail] * fall + voice.stretchR[age] * rise) / sum;
		if (fall >= rise)
			voice.readPos = voice.stretchPrevOrigin + (double)tail * stepNow;
		else
			voice.readPos = voice.stretchOrigin + (double)age * stepNow;
	}
	voice.readValid = 1;
	voice.stretchAge++;
	alignAdvance(voice, render.alignMemo, (double)render.timeRate, render.holdPhase);
	outL = l * voice.level;
	outR = r * voice.level;
}

static void renderGrain(SamplerVoice& voice, SamplerStore& store, int buffer, int origin, int length, const SamplerRender& render, float& outL, float& outR) {
	outL = 0.f;
	outR = 0.f;
	if (length < 2)
		return;
	float density = render.grainDensity;
	if (density < 0.f)
		density = 0.f;
	if (density > 1.f)
		density = 1.f;
	float hostRate = render.sampleRate > 1000.f ? render.sampleRate : 48000.f;
	float sizeNow = render.grainSize;
	if (sizeNow < 0.f)
		sizeNow = 0.f;
	if (sizeNow > 1.f)
		sizeNow = 1.f;
	int grainSamples = (int)(5.f * powf(100.f, sizeNow) * hostRate / 1000.f + 0.5f);
	if (grainSamples < 2)
		grainSamples = 2;
	float overlap = 1.f + density * (float)(kSamplerGrains - 1);
	int interval = (int)((float)grainSamples / overlap);
	if (interval < 1)
		interval = 1;
	voice.grainTimer++;
	if (voice.grainTimer >= interval) {
		voice.grainTimer = 0;
		for (int g = 0; g < kSamplerGrains; g++) {
			if (voice.grainAge[g] > 0 && voice.grainAge[g] < voice.grainLen[g])
				continue;
			int grainLen = grainSamples;
			float pos = render.grainPosition;
			if (pos < 0.f)
				pos = 0.f;
			if (pos > 1.f)
				pos = 1.f;
			float spray = (unitRand(voice.rng) - 0.5f) * render.grainSpray;
			double start = (double)(pos + spray) * (double)length;
			// Scan 0 holds the grain on the playhead. A near-zero value is a very
			// slow scan, not a hidden 1x. Pitch is not part of this rate.
			float scan = render.grainScan;
			float detune = (unitRand(voice.rng) - 0.5f) * render.grainDetune * 0.1f;
			float dir = render.timeRate < 0.f ? -1.f : 1.f;
			// New grains join the scan head, so an overlap reads one place in the
			// buffer instead of a stack of unrelated phases.
			start = voice.grainScanPos + (double)(pos + spray) * (double)length;
			if (dir < 0.f && pos == 0.f && spray == 0.f)
				start = voice.grainScanPos;
			// Fold spray back into the window. A hard clamp piles every
			// out-of-range spawn on the edge; a wrap from the start lands
			// on the tail. Reflection keeps the offset near the scan.
			if (length > 1) {
				double span = (double)length;
				for (int guard = 0; guard < 8; guard++) {
					if (start >= 0.0 && start < span)
						break;
					if (start < 0.0)
						start = -start;
					else
						start = 2.0 * span - start;
				}
				if (start < 0.0)
					start = 0.0;
				if (start >= span)
					start = span - 1.0;
			}
			voice.grainPos[g] = start;
			voice.grainInc[g] = render.pitchRatio * scan * (1.f + detune) * dir;
			voice.grainAge[g] = 0;
			voice.grainLen[g] = grainLen;
			voice.grainPan[g] = render.grainSpread * unitRand(voice.rng) + (1.f - render.grainSpread) * 0.5f;
			break;
		}
	}
	{
		float scanRate = render.grainScan;
		if (render.loopFade > 1)
			prepareLoopSeam(voice, store, buffer, origin, length, render.loopFade, render.sampleRate);
		// The playhead crosses the region at Speed times Scan. Pitch only
		// changes how fast a grain reads, so it cannot make one-shot loop.
		double scanStep = (double)render.timeRate * (double)scanRate;
		voice.grainScanPos += scanStep;
		double len = (double)length;
		if (render.looping) {
			while (voice.grainScanPos >= len)
				voice.grainScanPos -= len;
			while (voice.grainScanPos < 0.0)
				voice.grainScanPos += len;
		}
		else if (len > 0.0) {
			// One-shot stays on the last sample. Wrapping here is the loop.
			if (voice.grainScanPos >= len)
				voice.grainScanPos = len - 1e-4;
			if (voice.grainScanPos < 0.0)
				voice.grainScanPos = 0.0;
		}
	}
	float sumL = 0.f;
	float sumR = 0.f;
	float weightL = 0.f;
	float weightR = 0.f;
	for (int g = 0; g < kSamplerGrains; g++) {
		if (voice.grainLen[g] < 2 || voice.grainAge[g] >= voice.grainLen[g])
			continue;
		float l, r;
		int gForward = voice.grainInc[g] >= 0.f ? 1 : 0;
		readLoop(voice, store, buffer, origin, length, voice.grainPos[g], render.interp, gForward, l, r);
		float phase = (float)voice.grainAge[g] / (float)voice.grainLen[g];
		float shape = render.grainShape;
		if (shape < 0.f)
			shape = 0.f;
		if (shape > 1.f)
			shape = 1.f;
		float window = 0.5f - 0.5f * cosf(2.f * kPi * phase);
		window = window * (1.f - shape) + shape;
		// Center pan is unity on both channels, matching OFF and RESAMPLE.
		// Hard pan keeps that channel at unity and the other at zero.
		float pan = voice.grainPan[g];
		float gL = 1.f - (pan > 0.5f ? (pan - 0.5f) * 2.f : 0.f);
		float gR = 1.f - (pan < 0.5f ? (0.5f - pan) * 2.f : 0.f);
		sumL += l * window * gL;
		sumR += r * window * gR;
		weightL += window * gL;
		weightR += window * gR;
		voice.grainPos[g] += (double)voice.grainInc[g];
		voice.grainAge[g]++;
	}
	// The playhead is the scan, not a sprayed grain. Spray only moves the reads.
	voice.readPos = voice.grainScanPos;
	voice.readValid = 1;
	// Divide by the windows actually sounding. One grain stays at the source
	// level, and stacked grains cannot add past it.
	if (weightL > 1e-5f)
		sumL /= weightL;
	else
		sumL = 0.f;
	if (weightR > 1e-5f)
		sumR /= weightR;
	else
		sumR = 0.f;
	outL = sumL * voice.level;
	outR = sumR * voice.level;
}

static void fftRadix(float* re, float* im, int n, int sign) {
	int j = 0;
	for (int i = 1; i < n; i++) {
		int bit = n >> 1;
		for (; j & bit; bit >>= 1)
			j ^= bit;
		j ^= bit;
		if (i < j) {
			float tr = re[i];
			re[i] = re[j];
			re[j] = tr;
			float ti = im[i];
			im[i] = im[j];
			im[j] = ti;
		}
	}
	int stage = 0;
	for (int len = 2; len <= n; len <<= 1, stage++) {
		const float* twRe = sign < 0 ? kTrig.reNeg[stage] : kTrig.rePos[stage];
		const float* twIm = sign < 0 ? kTrig.imNeg[stage] : kTrig.imPos[stage];
		for (int i = 0; i < n; i += len) {
			int half = len >> 1;
			for (int k = 0; k < half; k++) {
				float curRe = twRe[k];
				float curIm = twIm[k];
				int a = i + k;
				int b = a + half;
				float vr = re[b] * curRe - im[b] * curIm;
				float vi = re[b] * curIm + im[b] * curRe;
				re[b] = re[a] - vr;
				im[b] = im[a] - vi;
				re[a] += vr;
				im[a] += vi;
			}
		}
	}
}

static float hann512(int i) {
	return kTrig.hann[i];
}

static void applyBlur(SamplerVoice& voice, float blur, float inL, float inR, float& outL, float& outR) {
	if (!(blur > 0.f)) {
		outL = inL;
		outR = inR;
		return;
	}
	if (blur > 1.f)
		blur = 1.f;
	// 50 percent overlap-add. The output sample is the slot that has already
	// collected both Hann windows, then that slot is cleared for the next hop.
	float wetL = voice.blurMixL[voice.blurFill];
	float wetR = voice.blurMixR[voice.blurFill];
	voice.blurMixL[voice.blurFill] = 0.f;
	voice.blurMixR[voice.blurFill] = 0.f;
	voice.blurL[voice.blurFill] = inL;
	voice.blurR[voice.blurFill] = inR;
	voice.blurFill++;
	if (voice.blurFill >= kBlurSize)
		voice.blurFill = 0;
	voice.blurHop++;
	if (voice.blurHop >= kBlurSize / 2) {
		float reL[kBlurSize], imL[kBlurSize], reR[kBlurSize], imR[kBlurSize];
		for (int i = 0; i < kBlurSize; i++) {
			int index = voice.blurFill + i;
			if (index >= kBlurSize)
				index -= kBlurSize;
			float window = hann512(i);
			reL[i] = voice.blurL[index] * window;
			imL[i] = 0.f;
			reR[i] = voice.blurR[index] * window;
			imR[i] = 0.f;
		}
		fftRadix(reL, imL, kBlurSize, -1);
		fftRadix(reR, imR, kBlurSize, -1);
		float energyIn = 0.f;
		float energySm = 0.f;
		float smL[kBlurSize];
		float smR[kBlurSize];
		float coeff = voice.blurReady ? blur : 0.f;
		for (int i = 0; i < kBlurSize; i++) {
			float magL = sqrtf(reL[i] * reL[i] + imL[i] * imL[i]);
			float magR = sqrtf(reR[i] * reR[i] + imR[i] * imR[i]);
			smL[i] = voice.blurMagL[i] * coeff + magL * (1.f - coeff);
			smR[i] = voice.blurMagR[i] * coeff + magR * (1.f - coeff);
			energyIn += magL * magL + magR * magR;
			energySm += smL[i] * smL[i] + smR[i] * smR[i];
		}
		voice.blurReady = 1;
		// The smoothed spectrum keeps its shape, then matches this frame's energy
		// so blur at 100% cannot freeze the first quiet grain and drop the level.
		float match = energySm > 1e-20f ? sqrtf(energyIn / energySm) : 0.f;
		for (int i = 0; i < kBlurSize; i++) {
			float magL = sqrtf(reL[i] * reL[i] + imL[i] * imL[i]);
			float magR = sqrtf(reR[i] * reR[i] + imR[i] * imR[i]);
			float outLmag = smL[i] * match;
			float outRmag = smR[i] * match;
			voice.blurMagL[i] = smL[i];
			voice.blurMagR[i] = smR[i];
			float scaleL = magL > 1e-12f ? outLmag / magL : 0.f;
			float scaleR = magR > 1e-12f ? outRmag / magR : 0.f;
			reL[i] *= scaleL;
			imL[i] *= scaleL;
			reR[i] *= scaleR;
			imR[i] *= scaleR;
		}
		fftRadix(reL, imL, kBlurSize, 1);
		fftRadix(reR, imR, kBlurSize, 1);
		float norm = 1.f / (float)kBlurSize;
		for (int i = 0; i < kBlurSize; i++) {
			int index = voice.blurFill + i;
			if (index >= kBlurSize)
				index -= kBlurSize;
			// One Hann window. A second one would square it, and the overlap of
			// the square is not flat, so the wet path would sit several dB down.
			voice.blurMixL[index] += reL[i] * norm;
			voice.blurMixR[index] += reR[i] * norm;
		}
		voice.blurHop = 0;
	}
	float mixL = inL * (1.f - blur) + wetL * blur;
	float mixR = inR * (1.f - blur) + wetR * blur;
	float inP = 0.5f * (inL * inL + inR * inR);
	float mixP = 0.5f * (mixL * mixL + mixR * mixR);
	voice.blurDryE = voice.blurDryE * 0.995f + inP * 0.005f;
	voice.blurWetE = voice.blurWetE * 0.995f + mixP * 0.005f;
	float g = 1.f;
	if (voice.blurWetE > 1e-12f && voice.blurDryE > 1e-12f)
		g = sqrtf(voice.blurDryE / voice.blurWetE);
	if (!(g > 0.25f))
		g = 0.25f;
	if (g > 2.f)
		g = 2.f;
	outL = mixL * g;
	outR = mixR * g;
}

void samplerVoiceRender(SamplerVoice& voice, SamplerStore& store, int buffer, int origin, int length, const SamplerRender& render, float& outL, float& outR) {
	float dryL = 0.f;
	float dryR = 0.f;
	// Phasor (and any other held position) is the playhead on every engine.
	// The sample under that position is what plays, so the line and the sound
	// stay on the same frame instead of a transport or a grain walking off it.
	if (render.holdPhase && length >= 2) {
		double pos = voice.phase;
		float l = 0.f;
		float r = 0.f;
		readLoop(voice, store, buffer, origin, length, pos, render.interp, 1, l, r);
		voice.phase = pos;
		voice.analysis = pos;
		voice.grainScanPos = pos;
		voice.readPos = pos;
		voice.readValid = 1;
		dryL = l * voice.level;
		dryR = r * voice.level;
		applyBlur(voice, render.blur, dryL, dryR, outL, outR);
		return;
	}
	if (render.engine == 1) {
		// RESAMPLE is the stretch reader. Pitch and V/Oct only change the
		// grain spacing. The playhead is the Speed clock, the same position
		// the display already used, and the next grain is placed on it.
		double timePos = voice.analysis;
		renderStretch(voice, store, buffer, origin, length, render, dryL, dryR);
		if (!render.holdPhase) {
			float speedAbs = render.timeRate < 0.f ? -render.timeRate : render.timeRate;
			double dir = render.timeRate < 0.f ? -1.0 : 1.0;
			timePos += (double)speedAbs * dir;
			// Loop and Loop gated keep the Speed clock inside the Start-to-End
			// region. One-shot plays off the end and must not jump back.
			if (render.looping) {
				double len = (double)length;
				if (len > 0.0) {
					while (timePos >= len)
						timePos -= len;
					while (timePos < 0.0)
						timePos += len;
				}
			}
			voice.analysis = timePos;
			voice.phase = timePos;
			voice.readPos = timePos;
			voice.readValid = 1;
		}
	}
	else if (render.engine == 2) {
		// The playhead moves at Speed times Scan. Pitch is independent, so it
		// must not be part of that step and one-shot must not wrap with it.
		// Grains stay in lock only when that is the same rate they already
		// read at. Otherwise the stretch reader keeps the pitch while the
		// playhead keeps the time.
		float dir = render.timeRate < 0.f ? -1.f : 1.f;
		float grainRate = render.pitchRatio * render.grainScan * dir;
		float headRate = render.timeRate * render.grainScan;
		if (fabsf(headRate) < 1e-5f) {
			float l = 0.f;
			float r = 0.f;
			readLoop(voice, store, buffer, origin, length, voice.grainScanPos, render.interp, 1, l, r);
			voice.readPos = voice.grainScanPos;
			voice.readValid = 1;
			dryL = l * voice.level;
			dryR = r * voice.level;
		}
		else if (fabsf(grainRate - headRate) < 1e-3f)
			renderGrain(voice, store, buffer, origin, length, render, dryL, dryR);
		else {
			SamplerRender timed = render;
			timed.engine = 1;
			timed.timeRate = headRate;
			voice.analysis = voice.grainScanPos;
			renderStretch(voice, store, buffer, origin, length, timed, dryL, dryR);
			double pos = voice.grainScanPos + (double)headRate;
			double len = (double)length;
			if (render.looping) {
				while (pos >= len)
					pos -= len;
				while (pos < 0.0)
					pos += len;
			}
			else if (len > 0.0) {
				if (pos >= len)
					pos = len - 1e-4;
				if (pos < 0.0)
					pos = 0.0;
			}
			voice.grainScanPos = pos;
			voice.analysis = pos;
			voice.phase = pos;
			voice.readPos = pos;
			voice.readValid = 1;
		}
	}
	else
		renderTape(voice, store, buffer, origin, length, render, dryL, dryR);
	applyBlur(voice, render.blur, dryL, dryR, outL, outR);
}

#ifdef SAMPLER_SELF_TEST

int samplerAlignFullSearchCount() {
	return gAlignFullSearch;
}

void samplerAlignFullSearchReset() {
	gAlignFullSearch = 0;
}

int samplerAlignSelfTest() {
	SamplerStore store;
	const int N = 8000;
	for (int i = 0; i < N; i++) {
		float s = sinf(2.f * kPi * (float)i / 87.f) + 0.25f * sinf(2.f * kPi * (float)i / 13.f);
		if (!store.write(0, i, s, 0.5f * s))
			return 300;
	}
	int frames = store.length(0);
	SamplerVoice* voice = new SamplerVoice();
	int bad = 0;
	int fast = 0;
	uint32_t rng = 0x12345678u;
	for (int n = 0; n < 300; n++) {
		float pitch = 0.45f + unitRand(rng) * (3.f - 0.45f);
		int interp = n & 1;
		int dir = (n & 2) ? -1 : 1;
		double step = (double)pitch * (double)dir;
		int hop = pitch < 0.5f ? 1024 : 512;
		int radius = alignRadiusOf(pitch, 48000.f);
		double nominal = (double)(xorshift32(rng) % (uint32_t)(frames > 1 ? frames : 1));
		float tgtL[1024];
		float tgtR[1024];
		for (int k = 0; k < hop; k++) {
			float l, r;
			readWrapped(store, 0, 0, frames, nominal + (double)k * step, interp, l, r);
			tgtL[k] = l;
			tgtR[k] = r;
		}
		double bestS = -1e300;
		double bestDS = 0.0;
		double bestD = 0.0;
		alignScalar(store, 0, 0, frames, tgtL, tgtR, nominal, step, hop, radius, interp, bestS, bestDS);
		int ok = alignSync(*voice, store, 0, 0, frames, tgtL, tgtR, nominal, step, hop, radius, interp, bestD);
		if (ok)
			fast++;
		double diff = voice->alignBest - bestS;
		if (diff < 0.0)
			diff = -diff;
		if (!ok || bestD != bestDS || diff > 4e-9)
			bad++;
	}
	delete voice;
	if (fast != 300)
		return 300;
	return bad;
}
#endif
