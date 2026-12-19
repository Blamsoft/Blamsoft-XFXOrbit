// Headless audio check for XFX Chain. No Rack UI.
// Compile src/XFXChainModule.cpp with -DCHAIN_SELF_TEST. The plugin build does not,
// so the self-checks are not in the .vcvplugin (GCC 16 ICE, issue #4).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "types.h"
#include "dsp.h"
#include "properties.h"
#include "routing.h"
#include "simd.h"
#include "effects.h"
#include "delay.h"
#include "chorus.h"
#include "circular_mono.h"
#include "circular.h"
#include "oversample.h"
#include "resample.h"
#include "vcf.h"
#undef fabs
#include "sin.h"
#include "reverb.h"
#undef min
#undef max
#include "phaser.h"
#include "sampler_voice.h"
#include <limits>

static int g_fails = 0;

static bool bad(float x) {
	if (!std::isfinite(x)) return true;
	if (x != 0.f && std::fpclassify(x) == FP_SUBNORMAL) return true;
	return false;
}

static void fail(const char* msg) {
	std::printf("FAIL %s\n", msg);
	g_fails++;
}

struct Run {
	data_t props;
	routing_t routing;
	effects_t* fx;
	Run() : fx(0) {}
	void build() {
		props.prime();
		fx = new effects_t(&props, &routing);
	}
	~Run() { delete fx; }
	void silence_all() {
		props.fx_comp_enable = props.fx_eq_enable = props.fx_chorus_enable = 0;
		props.fx_phaser_enable = props.fx_dist_enable = props.fx_delay_enable = props.fx_reverb_enable = 0;
	}
};

static void render(Run& r, int sr, int n, std::vector<float>& outL, float amp = 0.25f) {
	outL.assign(n, 0.f);
	float peak = 0.f;
	for (int i = 0; i < n; i++) {
		float s = amp * std::sin(2.f * 3.14159265f * 220.f * i / sr);
		// a short burst, then a quieter tail, so delays and reverb have something to ring
		if (i > sr / 5) s *= 0.2f;
		r.props.play_pos += kPlayPosUnitsPerBeat * ((double)r.props.tempo / 60.0) / (double)sr;
		if (r.props.play_pos > kPlayPosUnitsPerBeat * kPlayPosWrapBeats)
			r.props.play_pos -= kPlayPosUnitsPerBeat * kPlayPosWrapBeats;
		r.props.tick(64);
		float4x32 in = {s, 0.7f * s, 0.f, 0.f};
		float4x32 sc = {s, s, 0.f, 0.f};
		float4x32 o = r.fx->tick(in, sc, true);
		if (bad(o[0]) || bad(o[1])) {
			fail("non-finite or denormal sample");
			return;
		}
		if (std::fabs(o[0]) > 12.f || std::fabs(o[1]) > 12.f) {
			fail("level above 12 (DSP units, input 0.25)");
			return;
		}
		peak = std::max(peak, std::fabs(o[0]));
		outL[i] = o[0];
	}
	(void)peak;
}

static float rms(const std::vector<float>& v) {
	double s = 0;
	for (float x : v) s += x * (double)x;
	return std::sqrt(s / v.size());
}

static void one_effect(const char* name, int which, int sr) {
	INTERNAL_SAMPLE_RATE = sr;
	Run r;
	r.silence_all();
	r.props.fx_comp_mix_with_mod = 1.f;
	r.props.fx_eq_mix_with_mod = 1.f;
	r.props.fx_chorus_mix = 1.f;
	r.props.fx_phaser_mix_with_mod = 1.f;
	r.props.fx_dist_mix_with_mod = 1.f;
	r.props.fx_delay_mix_with_mod = 0.6f;
	r.props.fx_reverb_mix_with_mod = 0.7f;
	r.props.fx_dist_amount_1_with_mod = 0.8f;
	r.props.fx_dist_balance_with_mod = 0.f;
	r.props.fx_comp_threshold_with_mod = 0.25f;
	r.props.fx_comp_ratio_with_mod = 0.7f;
	r.props.fx_delay_feedback_with_mod = 0.45f;
	r.props.fx_delay_free = 1;
	r.props.fx_delay_left_free = 0.08f;
	r.props.fx_delay_right_free = 0.11f;
	switch (which) {
		case 0: r.props.fx_comp_enable = 1; break;
		case 1: r.props.fx_eq_enable = 1; r.props.fx_eq_mid_gain_with_mod = 0.8f; break;
		case 2: r.props.fx_chorus_enable = 1; r.props.fx_chorus_depth = 0.6f; break;
		case 3: r.props.fx_phaser_enable = 1; break;
		case 4: r.props.fx_dist_enable = 1; break;
		case 5: r.props.fx_delay_enable = 1; break;
		case 6: r.props.fx_reverb_enable = 1; break;
	}
	r.build();
	std::vector<float> y;
	render(r, sr, sr / 2, y);
	float e = rms(y);
	std::printf("%-10s %5d Hz  rms %.5f\n", name, sr, e);
	if (e < 1e-4f) fail("effect produced near-silence");
}

static void test_bypass(int sr) {
	INTERNAL_SAMPLE_RATE = sr;
	Run r;
	r.silence_all();
	r.build();
	const int n = 1000;
	for (int i = 0; i < n; i++) {
		float s = 0.3f * std::sin(0.07f * i);
		float4x32 in = {s, -0.5f * s, 0.f, 0.f};
		float4x32 o = r.fx->tick(in, in, false);
		if (std::fabs(o[0] - s) > 1e-6f || std::fabs(o[1] + 0.5f * s) > 1e-6f) {
			fail("bypass did not pass audio unchanged");
			return;
		}
	}
	std::printf("bypass   %5d Hz  exact\n", sr);
}

static void test_reorder(int sr) {
	INTERNAL_SAMPLE_RATE = sr;
	auto make = [&](int compSlot, int distSlot) {
		Run* r = new Run();
		r->silence_all();
		r->props.fx_comp_enable = 1;
		r->props.fx_dist_enable = 1;
		r->props.fx_comp_slot = compSlot;
		r->props.fx_dist_slot = distSlot;
		r->props.fx_comp_mix_with_mod = 1.f;
		r->props.fx_dist_mix_with_mod = 1.f;
		r->props.fx_comp_threshold_with_mod = 0.15f;
		r->props.fx_comp_ratio_with_mod = 1.f;
		r->props.fx_comp_input_gain_with_mod = 0.9f;
		r->props.fx_dist_amount_1_with_mod = 1.f;
		r->props.fx_dist_mode_1 = FX_DIST_MODE_1_HARD_CLIP;
		r->props.fx_dist_balance_with_mod = 0.f;
		r->build();
		return r;
	};
	Run* a = make(0, 1);
	Run* b = make(1, 0);
	std::vector<float> ya, yb;
	render(*a, sr, sr / 4, ya, 0.4f);
	render(*b, sr, sr / 4, yb, 0.4f);
	double diff = 0;
	for (size_t i = 0; i < ya.size(); i++) diff += std::fabs(ya[i] - yb[i]);
	diff /= ya.size();
	std::printf("reorder  %5d Hz  mean abs diff %.5f\n", sr, diff);
	if (diff < 1e-4) fail("reorder did not change the audio");
	delete a;
	delete b;
}

static void test_all(int sr) {
	INTERNAL_SAMPLE_RATE = sr;
	Run r;
	r.props.fx_delay_free = 1;
	r.props.fx_delay_left_free = 0.05f;
	r.props.fx_delay_right_free = 0.07f;
	r.build();
	std::vector<float> y;
	render(r, sr, sr / 3, y, 0.2f);
	std::printf("chain    %5d Hz  rms %.5f\n", sr, rms(y));
}

static float window_peak(delay_t& delay, int n, int tail, float excite) {
	float peak = 0.f;
	for (int i = 0; i < n; i++) {
		float s = (i < 32) ? excite : 0.f;
		float4x32 in = {s, s, 0.f, 0.f};
		float4x32 o = delay.tick(1, in);
		if (bad(o[0]) || bad(o[1])) {
			fail("delay feedback produced a non-finite sample");
			return -1.f;
		}
		if (i >= n - tail) {
			peak = std::max(peak, std::fabs(o[0]));
			peak = std::max(peak, std::fabs(o[1]));
		}
	}
	return peak;
}

// 110% feedback settles near the saturator's fixed point. Below 100% the loop decays.
static void test_delay_feedback_loop() {
	INTERNAL_SAMPLE_RATE = 48000;
	data_t props;
	routing_t routing;
	props.fx_delay_mode = FX_DELAY_MODE_NORMAL_100PERCENT_SPREAD;
	props.fx_delay_left_sync = 0;
	props.fx_delay_right_sync = 0;
	props.fx_delay_left_free = 0.005f;
	props.fx_delay_right_free = 0.005f;
	props.fx_delay_mod_amt_with_mod_filtered = 0.f;
	props.fx_delay_tone_with_mod_value = 0.f;
	props.fx_delay_width = 1.f;
	props.fx_delay_mix_with_mod_filtered = 1.f;
	props.fx_delay_feedback_with_mod_value = 110.f;
	delay_t delay(&props, &routing);

	float knee = delay_feedback_saturate(1.6f);
	float knee_neg = delay_feedback_saturate(-1.6f);
	float inside = delay_feedback_saturate(1.5f);
	if (knee != 1.6f || knee_neg != -1.6f || inside != 1.5f) fail("saturator is not transparent inside ±1.6");
	float h = 1e-3f;
	float slope_lo = (delay_feedback_saturate(1.6f) - delay_feedback_saturate(1.6f - h)) / h;
	float slope_hi = (delay_feedback_saturate(1.6f + h) - delay_feedback_saturate(1.6f)) / h;
	if (std::fabs(slope_lo - 1.f) > 0.02f || std::fabs(slope_hi - 1.f) > 0.05f)
		fail("saturator slope is not continuous at 1.6");
	float ceiling = delay_feedback_saturate(8.f);
	if (!(ceiling > 1.99f && ceiling <= 2.f)) fail("saturator does not approach 2");

	// Gain is applied before this saturator, so the stored peak solves y = sat(1.10*y).
	float fixed = 0.5f;
	for (int i = 0; i < 80; i++) fixed = delay_feedback_saturate(1.10f * fixed);

	float osc = window_peak(delay, 48000, 4000, 0.75f);
	std::printf("delay 110%% peak %.3f (fixed point %.3f)\n", osc, fixed);
	if (osc < 0.f) return;
	// The feedback DC blocker shifts the exact saturator fixed point. The loop must
	// still self-oscillate and stay under the saturator ceiling.
	if (osc < 1.4f || osc > 2.05f)
		fail("110% feedback did not settle into stable self-oscillation");

	props.fx_delay_feedback_with_mod_value = 80.f;
	float decayed = window_peak(delay, 24000, 2000, 0.f);
	std::printf("delay 80%% peak %.3f\n", decayed);
	if (decayed < 0.f) return;
	if (!(decayed < osc * 0.25f)) fail("feedback below 100% did not decay");
}

// 110% feedback, 440 Hz burst. Tone at centre stays the unfiltered loop. Tone at
// maximum (high-pass, about 300 Hz, 12 dB/oct) keeps a tail within 40 dB of that.
static float delay_tone_tail(data_t& props, float tone, std::vector<float>* left, bool* finite) {
	props.fx_delay_tone_with_mod_value = tone;
	routing_t routing;
	delay_t delay(&props, &routing);
	const int sr = 48000;
	const int burst = (int)(0.1f * sr);
	const int total = (int)(0.75f * sr);
	const int tailFrom = total - (int)(0.25f * sr);
	double energy = 0.0;
	int n = 0;
	bool ok = true;
	if (left) left->clear();
	for (int i = 0; i < total; i++) {
		float s = 0.f;
		if (i < burst)
			s = 0.5f * std::sin(2.f * 3.14159265f * 440.f * i / sr);
		float4x32 in = {s, s, 0.f, 0.f};
		float4x32 o = delay.tick(1, in);
		if (!std::isfinite(o[0]) || !std::isfinite(o[1]) || std::fabs(o[0]) > 20.f || std::fabs(o[1]) > 20.f)
			ok = false;
		if (left) left->push_back(o[0]);
		if (i >= tailFrom) {
			energy += (double)o[0] * (double)o[0];
			n++;
		}
	}
	if (finite) *finite = ok;
	return (float)std::sqrt(energy / (double)n);
}

static void test_delay_tone() {
	INTERNAL_SAMPLE_RATE = 48000;
	data_t props;
	props.fx_delay_mode = FX_DELAY_MODE_NORMAL_100PERCENT_SPREAD;
	props.fx_delay_left_sync = 0;
	props.fx_delay_right_sync = 0;
	props.fx_delay_left_free = 0.01f;
	props.fx_delay_right_free = 0.01f;
	props.fx_delay_mod_amt_with_mod_filtered = 0.f;
	props.fx_delay_width = 1.f;
	props.fx_delay_mix_with_mod_filtered = 1.f;
	props.fx_delay_feedback_with_mod_value = 110.f;

	std::vector<float> centre, deadzone;
	bool finite = true;
	float centreRms = delay_tone_tail(props, 0.f, &centre, &finite);
	bool deadFinite = true;
	delay_tone_tail(props, 1e-4f, &deadzone, &deadFinite);
	finite = finite && deadFinite;
	bool same = centre.size() == deadzone.size();
	for (size_t i = 0; same && i < centre.size(); i++)
		if (centre[i] != deadzone[i]) same = false;
	if (!same) fail("centre Tone is not the bypass");

	bool hiFinite = true;
	float hiRms = delay_tone_tail(props, 100.f, 0, &hiFinite);
	finite = finite && hiFinite;
	float db = 20.f * std::log10(hiRms / centreRms);
	std::printf("delay tone centre rms %.4f max rms %.4f (%.1f dB)\n", centreRms, hiRms, db);
	if (!(centreRms > 0.2f)) fail("centre Tone tail is quiet");
	if (!(db > -40.f)) fail("Tone maximum tail is more than 40 dB below centre");

	const float tones[] = {-100.f, -50.f, -1.f, 0.f, 1.f, 50.f, 100.f};
	for (float tone : tones) {
		bool ok = true;
		delay_tone_tail(props, tone, 0, &ok);
		if (!ok) {
			std::printf("delay tone %.0f non-finite\n", tone);
			finite = false;
		}
	}
	if (!finite) fail("delay Tone at 110% feedback was not finite");
	else if (g_fails == 0) std::printf("delay tone ok\n");
}

static bool finitePair(float a, float b) {
	return std::isfinite(a) && std::isfinite(b);
}

static void test_lookups() {
	const float nasty[] = {
		std::numeric_limits<float>::quiet_NaN(),
		std::numeric_limits<float>::infinity(),
		-std::numeric_limits<float>::infinity(),
		1e30f, -1e30f, 0.f, 0.5f, -0.25f
	};
	for (float x : nasty) {
		float th = tanh_lookup(x);
		float tn = tan_lookup(x);
		float sn = sin_lookup(x);
		if (!std::isfinite(th) || !std::isfinite(tn) || !std::isfinite(sn)) {
			fail("table lookup returned a non-finite value");
			return;
		}
		float4x32 v = {x, -x, 0.f, 0.f};
		float4x32 h = tanh(v);
		if (!finitePair(h[0], h[1])) {
			fail("vcf tanh returned a non-finite value");
			return;
		}
	}
	// pi*kMaxCutoffRatio must stay under the tan pole (pi/2 ≈ 1.571). 0.46*pi ≈ 1.445.
	{
		float arg = PI * kMaxCutoffRatio;
		float t = tan_lookup(arg);
		float alpha = (t - 1.f) / (t + 1.f);
		if (!(arg < 1.52f) || !(t > 1.f) || !std::isfinite(t) || !(alpha > -1.f && alpha < 1.f))
			fail("cutoff ratio reaches the tan pole");
	}
	if (std::fabs(tanh_lookup(0.f)) > 1e-6f) fail("tanh lookup of 0");
	if (tanh_lookup(1e30f) < 0.99f) fail("tanh lookup of +huge");
	if (tanh_lookup(-1e30f) > -0.99f) fail("tanh lookup of -huge");
	vcf_t vcf;
	float4x32 tone = {0.2f, -0.1f, 0.f, 0.f};
	for (float f : nasty) {
		float4x32 lo = vcf.lp_1(48000, f, tone);
		float4x32 hi = vcf.hp_1(48000, f, tone);
		if (!finitePair(lo[0], lo[1]) || !finitePair(hi[0], hi[1])) {
			fail("vcf filter returned a non-finite value");
			return;
		}
	}
	{
		float fc = kMaxCutoffRatio * 24000.f;
		float4x32 lo = vcf.lp_1(24000, fc, tone);
		float4x32 hi = vcf.hp_1(24000, fc, tone);
		if (!finitePair(lo[0], lo[1]) || !finitePair(hi[0], hi[1]))
			fail("one-pole at the cutoff cap");
	}
	std::printf("lookups finite\n");
}

// Enable Distortion from a fully bypassed chain, including the bad samples that
// used to index tanh_table with INT_MIN.
static void test_distortion_enable(int sr) {
	const float nasty[] = {
		std::numeric_limits<float>::quiet_NaN(),
		std::numeric_limits<float>::infinity(),
		-std::numeric_limits<float>::infinity(),
		1e30f
	};
	for (int os = 0; os <= 2; os++) {
		INTERNAL_SAMPLE_RATE = sr;
		Run r;
		r.silence_all();
		r.props.fx_dist_mode_1 = FX_DIST_MODE_1_SATURATE;
		r.props.fx_dist_mode_2 = FX_DIST_MODE_1_SATURATE;
		r.props.fx_dist_amount_1_with_mod = 0.25f;
		r.props.fx_dist_amount_2_with_mod = 0.25f;
		r.props.fx_dist_tone_1_with_mod = 0.5f;
		r.props.fx_dist_tone_2_with_mod = 0.5f;
		r.props.fx_dist_balance_with_mod = 0.f;
		r.props.fx_dist_mix_with_mod = 1.f;
		r.props.distortion_oversampling = os;
		r.props.fx_dist_enable = 0;
		r.build();
		for (int i = 0; i < 32; i++) {
			float4x32 in = {0.2f, -0.1f, 0.f, 0.f};
			r.props.tick(64);
			r.fx->tick(in, in, false);
		}
		r.props.fx_dist_enable = 1;
		// The chain crossfades for a tenth of a second. Settle, then send the bad samples.
		int settle = sr / 8;
		for (int i = 0; i < settle; i++) {
			float s = 0.25f * std::sin(0.07f * i);
			float4x32 in = {s, 0.5f * s, 0.f, 0.f};
			r.props.tick(64);
			float4x32 o = r.fx->tick(in, in, false);
			if (!finitePair(o[0], o[1])) {
				fail("distortion enable produced a non-finite sample");
				return;
			}
		}
		for (float n : nasty) {
			float4x32 in = {n, n, 0.f, 0.f};
			r.props.tick(64);
			float4x32 o = r.fx->tick(in, in, false);
			if (!finitePair(o[0], o[1])) {
				fail("saturate mode passed a non-finite sample");
				return;
			}
		}
		for (int k = 0; k < 4; k++) {
			r.props.fx_dist_enable = 0;
			for (int i = 0; i < settle; i++) {
				float s = 0.2f * std::sin(0.05f * i);
				float4x32 sine = {s, s, 0.f, 0.f};
				r.props.tick(64);
				r.fx->tick(sine, sine, false);
			}
			r.props.fx_dist_enable = 1;
			for (int i = 0; i < settle; i++) {
				float s = 0.2f * std::sin(0.05f * i);
				float4x32 sine = {s, s, 0.f, 0.f};
				r.props.tick(64);
				float4x32 o = r.fx->tick(sine, sine, false);
				if (!finitePair(o[0], o[1])) {
					fail("distortion re-enable produced a non-finite sample");
					return;
				}
			}
			float4x32 in = {nasty[k], -nasty[k], 0.f, 0.f};
			r.props.tick(64);
			float4x32 o = r.fx->tick(in, in, false);
			if (!finitePair(o[0], o[1])) {
				fail("distortion re-enable passed a non-finite sample");
				return;
			}
		}
	}
	std::printf("distortion enable %5d Hz ok\n", sr);
}

static float second_diff(const std::vector<float>& y, int i) {
	return std::fabs(y[i] - 2.f * y[i - 1] + y[i - 2]);
}

static void test_xfade_retrigger(int sr) {
	INTERNAL_SAMPLE_RATE = sr;
	Run r;
	r.silence_all();
	r.props.fx_comp_enable = 1;
	r.props.fx_chorus_enable = 1;
	r.props.fx_phaser_enable = 1;
	r.props.fx_comp_mix_with_mod = 1.f;
	r.props.fx_chorus_mix = 0.5f;
	r.props.fx_chorus_depth = 0.4f;
	r.props.fx_phaser_mix_with_mod = 1.f;
	r.props.fx_phaser_num_stages = 5;
	r.props.tempo = 120.f;
	r.build();
	std::vector<float> y;
	int n = 0;
	auto step = [&](float s) {
		r.props.play_pos += 15360.0 * (120.0 / 60.0) / (double)sr;
		r.props.tick(64);
		float4x32 in = {s, s, 0.f, 0.f};
		float4x32 o = r.fx->tick(in, in, false);
		y.push_back(o[0]);
		n++;
	};
	for (int i = 0; i < sr / 2; i++)
		step(0.25f * std::sin(2.f * 3.14159265f * 220.f * i / sr));
	const int gaps_ms[] = {10, 30, 60};
	for (int gap_ms : gaps_ms) {
		int at = n;
		int gap = sr * gap_ms / 1000;
		int tail = (int)(0.4f * sr);
		r.props.fx_phaser_enable = r.props.fx_phaser_enable ? 0 : 1;
		for (int i = 0; i < gap + tail; i++) {
			if (i == gap) r.props.fx_chorus_enable = r.props.fx_chorus_enable ? 0 : 1;
			step(0.25f * std::sin(2.f * 3.14159265f * 220.f * (at + i) / sr));
		}
		int pre = (int)(0.3f * sr);
		float base = 0.f;
		for (int i = at - pre + 1; i < at; i++) {
			if (i < 1) continue;
			base = std::max(base, std::fabs(y[i] - y[i - 1]));
		}
		float peak = 0.f;
		int from = std::max(1, at - 100);
		int to = std::min((int)y.size(), at + (int)(0.4f * sr));
		for (int i = from; i < to; i++) peak = std::max(peak, std::fabs(y[i] - y[i - 1]));
		// A restarted fade is a single-sample jump well above the sine's own slope.
		if (peak > 3.f * base + 1e-4f) {
			std::printf("xfade gap %d ms step %.5f base %.5f\n", gap_ms, peak, base);
			fail("crossfade retrigger stepped the output");
			return;
		}
	}
	std::printf("xfade retrigger %5d Hz ok\n", sr);
}

static void feed(Run& r, int sr, int count, float amp, float hz) {
	for (int i = 0; i < count; i++) {
		float s = amp * std::sin(2.f * 3.14159265f * hz * i / sr);
		if (amp > 0.5f) s = amp * ((i * 17 % 100) / 50.f - 1.f);
		r.props.tick(64);
		float4x32 in = {s, s, 0.f, 0.f};
		r.fx->tick(in, in, false);
	}
}

static void capture(Run& r, int sr, int count, std::vector<float>& y) {
	y.assign(count, 0.f);
	for (int i = 0; i < count; i++) {
		float s = 0.25f * std::sin(2.f * 3.14159265f * 440.f * i / sr);
		r.props.tick(64);
		float4x32 in = {s, s, 0.f, 0.f};
		float4x32 o = r.fx->tick(in, in, false);
		y[i] = o[0];
	}
}

static void test_distortion_stale(int sr) {
	INTERNAL_SAMPLE_RATE = sr;
	auto prepare = [&](bool loud) {
		Run* r = new Run();
		r->silence_all();
		r->props.fx_dist_mode_1 = FX_DIST_MODE_1_SATURATE;
		r->props.fx_dist_mode_2 = FX_DIST_MODE_2_SATURATE;
		r->props.fx_dist_amount_1_with_mod = 0.8f;
		r->props.fx_dist_amount_2_with_mod = 0.25f;
		r->props.fx_dist_tone_1_with_mod = 0.5f;
		r->props.fx_dist_tone_2_with_mod = 0.5f;
		r->props.fx_dist_balance_with_mod = 0.f;
		r->props.fx_dist_mix_with_mod = 1.f;
		r->props.distortion_oversampling = 1;
		r->props.fx_dist_enable = 0;
		r->props.fx_eq_enable = 0;
		r->build();
		if (loud) {
			r->props.fx_dist_enable = 1;
			feed(*r, sr, (int)(0.5f * sr), 0.8f, 0.f);
			r->props.fx_dist_enable = 0;
		}
		else {
			r->props.fx_eq_enable = 1;
			feed(*r, sr, (int)(0.2f * sr), 0.2f, 440.f);
			r->props.fx_eq_enable = 0;
			feed(*r, sr, (int)(0.3f * sr), 0.2f, 440.f);
		}
		feed(*r, sr, (int)(0.3f * sr), 0.25f, 440.f);
		r->props.fx_dist_enable = 1;
		return r;
	};
	Run* loud = prepare(true);
	Run* clean = prepare(false);
	int n = (int)(0.2f * sr);
	std::vector<float> a, b;
	capture(*loud, sr, n, a);
	capture(*clean, sr, n, b);
	float diff = 0.f;
	for (int i = 0; i < n; i++) diff = std::max(diff, std::fabs(a[i] - b[i]));
	delete loud;
	delete clean;
	if (diff >= 1e-4f) {
		std::printf("stale distortion diff %.6f\n", diff);
		fail("stale distortion copy was not reset");
	}
	else std::printf("distortion stale reset %5d Hz ok\n", sr);
}

static void test_phaser_spread(int sr) {
	INTERNAL_SAMPLE_RATE = sr;
	Run r;
	r.silence_all();
	r.props.fx_phaser_enable = 1;
	r.props.fx_phaser_mix_with_mod = 1.f;
	r.props.fx_phaser_spread_with_mod = 1.f;
	r.props.fx_phaser_feedback_with_mod = 0.f;
	r.props.fx_phaser_num_stages = 5;
	r.build();
	float prev = 0.f;
	for (int i = 0; i < 4000; i++) {
		float s = 0.25f * std::sin(2.f * 3.14159265f * 220.f * i / sr);
		r.props.tick(64);
		float4x32 in = {s, -s, 0.f, 0.f};
		prev = r.fx->tick(in, in, false)[0];
	}
	r.props.fx_phaser_spread_with_mod = 0.f;
	float step = 0.f;
	for (int i = 0; i < 128; i++) {
		float s = 0.25f * std::sin(2.f * 3.14159265f * 220.f * (4000 + i) / sr);
		r.props.tick(64);
		float4x32 in = {s, -s, 0.f, 0.f};
		float4x32 sc = {0.f, 0.f, 0.f, 0.f};
		float y = r.fx->tick(in, sc, false)[0];
		step = std::max(step, std::fabs(y - prev));
		prev = y;
	}
	if (step > 0.1f * 0.25f) {
		std::printf("spread step %.5f\n", step);
		fail("phaser spread jumped");
	}
	else std::printf("phaser spread %5d Hz ok\n", sr);
}

static void test_phaser_square(int sr) {
	INTERNAL_SAMPLE_RATE = sr;
	Run r;
	r.silence_all();
	r.props.fx_phaser_enable = 1;
	r.props.fx_phaser_mix_with_mod = 1.f;
	r.props.fx_phaser_feedback_with_mod = 0.f;
	r.props.fx_phaser_num_stages = 5;
	r.props.fx_phaser_shape = FX_PHASER_SHAPE_SQUARE;
	r.props.fx_phaser_free = 1;
	r.props.fx_phaser_rate_hz = 0.5f;
	r.build();
	const float amp = 0.25f;
	int n = (int)(2.5f * sr);
	std::vector<float> y(n);
	float dryMax = 0.f;
	float wetMax = 0.f;
	float peak = 0.f;
	for (int i = 0; i < n; i++) {
		float s = amp * std::sin(2.f * 3.14159265f * 220.f * i / sr);
		r.props.tick(64);
		float4x32 in = {s, s, 0.f, 0.f};
		float o = r.fx->tick(in, in, false)[0];
		y[i] = o;
		peak = std::max(peak, std::fabs(o));
		if (i >= 2) {
			float d0 = amp * std::sin(2.f * 3.14159265f * 220.f * i / sr);
			float d1 = amp * std::sin(2.f * 3.14159265f * 220.f * (i - 1) / sr);
			float d2 = amp * std::sin(2.f * 3.14159265f * 220.f * (i - 2) / sr);
			dryMax = std::max(dryMax, std::fabs(d0 - 2.f * d1 + d2));
			wetMax = std::max(wetMax, second_diff(y, i));
		}
	}
	if (wetMax > 4.f * dryMax + 1e-4f || peak > 1.f) {
		std::printf("square lfo wet %.5f dry %.5f peak %.3f\n", wetMax, dryMax, peak);
		fail("square phaser LFO clicked");
	}
	else std::printf("phaser square %5d Hz ok\n", sr);
}

// Period of a synced division, in beats. Phaser, chorus, delay, and the mod LFOs
// share these ratios: period = 4 * (note length in whole notes).
struct SyncDiv {
	const char* name;
	int num;
	int den;
	bool jumpsAt256;
};

static const SyncDiv kSyncDivs[] = {
	{"32/4", 32, 1, false},
	{"16/4", 16, 1, false},
	{"12/4", 12, 1, true},
	{"8/4", 8, 1, false},
	{"7/4", 7, 1, true},
	{"3/2", 6, 1, true},
	{"5/4", 5, 1, true},
	{"4/4", 4, 1, false},
	{"3/4", 3, 1, true},
	{"1/2", 2, 1, false},
	{"3/8", 3, 2, true},
	{"1/4", 1, 1, false},
	{"3/16", 3, 4, true},
	{"1/4T", 2, 3, false},
	{"1/8", 1, 2, false},
	{"3/32", 3, 8, true},
	{"1/8T", 1, 3, false},
	{"1/16", 1, 4, false},
	{"1/16T", 1, 6, false},
	{"1/32", 1, 8, false},
	{"1/64", 1, 16, false},
	{"1/128", 1, 32, false},
};

static bool wrapCovers(long wrap, int num, int den) {
	return (wrap * (long)den) % (long)num == 0;
}

// Same beat and divider the synced phaser LFO uses.
static float phaserSyncPhase(double playPos, float tempo, float ratio) {
	float lfoFreq = tempo / 60.f / 4.f / ratio;
	float beat = (float)(playPos / 4.0 / 240.0 / 16.0);
	float divider = tempo / 60.f / lfoFreq;
	float x = std::fmod(beat, divider);
	if (x < 0.f) x += divider;
	return x / divider;
}

// How far the phase steps, past the natural one-sample advance, when play_pos wraps.
static float phaseJump(double wrapBeats, double periodBeats) {
	const double step = kPlayPosUnitsPerBeat * (120.0 / 60.0) / 48000.0;
	double at = kPlayPosUnitsPerBeat * wrapBeats;
	double next = at + step;
	double limit = kPlayPosUnitsPerBeat * wrapBeats;
	if (next > limit) next -= limit;
	float ratio = (float)(periodBeats / 4.0);
	float x0 = phaserSyncPhase(at, 120.f, ratio);
	float x1 = phaserSyncPhase(next, 120.f, ratio);
	float d = x1 - x0;
	if (d < -0.5f) d += 1.f;
	float expected = (float)((step / kPlayPosUnitsPerBeat) / periodBeats);
	return std::fabs(d - expected);
}

static float phaserAcrossWrap(int rateIndex, double wrapBeats, bool doWrap) {
	INTERNAL_SAMPLE_RATE = 48000;
	const int sr = 48000;
	const double step = kPlayPosUnitsPerBeat * (120.0 / 60.0) / (double)sr;
	auto make = [&]() {
		Run* r = new Run();
		r->silence_all();
		r->props.fx_phaser_enable = 1;
		r->props.fx_phaser_free = 0;
		r->props.fx_phaser_rate = rateIndex;
		r->props.fx_phaser_shape = FX_PHASER_SHAPE_SAW;
		r->props.fx_phaser_num_stages = 4;
		r->props.fx_phaser_mix_with_mod = 1.f;
		r->props.fx_phaser_feedback_with_mod = 0.f;
		r->props.fx_phaser_spread_with_mod = 0.f;
		r->props.tempo = 120.f;
		r->build();
		return r;
	};
	Run* a = make();
	Run* b = make();
	double play = 0.0;
	for (int i = 0; i < 2000; i++) {
		play += step;
		float s = 0.2f * std::sin(2.f * 3.14159265f * 110.f * i / sr);
		float4x32 in = {s, s, 0.f, 0.f};
		a->props.play_pos = play;
		b->props.play_pos = play;
		a->props.tick(64);
		b->props.tick(64);
		a->fx->tick(in, in, false);
		b->fx->tick(in, in, false);
	}
	double wrapped = kPlayPosUnitsPerBeat * wrapBeats;
	double plain = wrapped;
	float peak = 0.f;
	for (int i = 0; i < 400; i++) {
		wrapped += step;
		plain += step;
		if (doWrap) {
			double limit = kPlayPosUnitsPerBeat * wrapBeats;
			if (wrapped > limit) wrapped -= limit;
		}
		float s = 0.2f * std::sin(2.f * 3.14159265f * 110.f * (2000 + i) / sr);
		float4x32 in = {s, s, 0.f, 0.f};
		a->props.play_pos = wrapped;
		b->props.play_pos = plain;
		a->props.tick(64);
		b->props.tick(64);
		float ya = a->fx->tick(in, in, false)[0];
		float yb = b->fx->tick(in, in, false)[0];
		peak = std::max(peak, std::fabs(ya - yb));
	}
	delete a;
	delete b;
	return peak;
}

static void test_play_pos_wrap() {
	if (kPlayPosWrapBeats != 3360.0) {
		std::printf("wrap beats %.0f\n", kPlayPosWrapBeats);
		fail("play_pos wrap is not the 3360-beat LCM");
		return;
	}
	for (const SyncDiv& d : kSyncDivs) {
		double period = (double)d.num / (double)d.den;
		if (!wrapCovers((long)kPlayPosWrapBeats, d.num, d.den)) {
			std::printf("wrap misses %s\n", d.name);
			fail("play_pos wrap is not a whole number of synced cycles");
			return;
		}
		bool covers256 = wrapCovers(256, d.num, d.den);
		if (d.jumpsAt256 == covers256) {
			std::printf("256 coverage of %s is %d\n", d.name, (int)covers256);
			fail("256-beat wrap coverage does not match the synced divisions");
			return;
		}
		float fixed = phaseJump(kPlayPosWrapBeats, period);
		// Float division of the LFO period leaves a sub-millicycle residual. A 256-beat wrap jumps by a large fraction of a cycle.
		if (fixed > 1e-3f) {
			std::printf("%s phase jump %.6f\n", d.name, fixed);
			fail("synced phase jumps at the play_pos wrap");
			return;
		}
		if (d.jumpsAt256) {
			float broken = phaseJump(256.0, period);
			if (broken < 0.05f) {
				std::printf("%s 256-beat jump %.6f\n", d.name, broken);
				fail("256-beat wrap was expected to jump this division");
				return;
			}
		}
	}
	// 7/4 is one of the divisions a 256-beat wrap breaks. The phaser output
	// follows the unwrapped clock at 3360 beats, and it does not at 256.
	float match = phaserAcrossWrap(FX_PHASER_RATE_7_4, kPlayPosWrapBeats, true);
	float broken = phaserAcrossWrap(FX_PHASER_RATE_7_4, 256.0, true);
	if (match > 1e-3f || broken < 0.02f) {
		std::printf("phaser wrap match %.6f 256-beat %.6f\n", match, broken);
		fail("synced phaser jumps at a 256-beat wrap");
		return;
	}
	std::printf("play_pos wrap %.0f beats ok (7/4 step %.5f, 256-beat step %.5f)\n", kPlayPosWrapBeats, match, broken);
}

static void test_sampler_zones() {
	SamplerZone z;
	z.enabled = 1;
	z.keyLo = 60;
	z.keyHi = 71;
	z.velLo = 0.f;
	z.velHi = 10.f;
	z.root = 60;
	z.track = 1;
	z.layerLo = 1.f;
	z.layerHi = 0.f;
	z.layerGain = 1.f;
	if (samplerMatchZone(&z, 1, 60, 5.f) != 0)
		fail("zone matches the root note");
	if (samplerMatchZone(&z, 1, 84, 5.f) != -1)
		fail("zone rejects a note outside the key range");
	if (samplerMatchZone(&z, 1, 60, 11.f) != -1)
		fail("zone rejects a velocity above the range");
	z.track = 0;
	if (std::fabs(samplerPitchRatio(z, 72) - 1.f) > 1e-5f)
		fail("pitch tracking off holds the root");
	z.track = 1;
	if (std::fabs(samplerPitchRatio(z, 72) - 2.f) > 1e-3f)
		fail("one octave above the root is double speed");
	if (samplerVoiceCount(0, 0) != 1 || samplerVoiceCount(7, 3) != 7 || samplerVoiceCount(20, 4) != 16)
		fail("voice count does not follow XFX Wave and XFX F-35");
	if (!g_fails)
		std::printf("sampler zones ok\n");
}

static double rms2(const std::vector<float>& a, const std::vector<float>& b, int skip) {
	double s = 0;
	int n = 0;
	for (int i = skip; i < (int)a.size() && i < (int)b.size(); i++) {
		s += (double)a[i] * a[i] + (double)b[i] * b[i];
		n++;
	}
	return n ? std::sqrt(s / (2.0 * n)) : 0;
}

static void renderStereo(Run& r, int sr, int n, std::vector<float>& L, std::vector<float>& R) {
	L.assign(n, 0.f);
	R.assign(n, 0.f);
	for (int i = 0; i < n; i++) {
		float s = 0.25f * std::sin(2.f * 3.14159265f * 220.f * i / sr);
		r.props.play_pos += kPlayPosUnitsPerBeat * (120.0 / 60.0) / (double)sr;
		r.props.tick(64);
		float4x32 in = {s, s, 0.f, 0.f};
		float4x32 o = r.fx->tick(in, in, false);
		L[i] = o[0];
		R[i] = o[1];
	}
}

static void test_spread_dc() {
	const int sr = 48000;
	INTERNAL_SAMPLE_RATE = sr;
	const int n = sr / 2;
	const int skip = sr / 4;

	auto setupChorus = [&](Run& r, float spread, float mix) {
		r.build();
		r.silence_all();
		r.props.fx_chorus_enable = 1;
		r.props.fx_chorus_mix = mix;
		r.props.fx_chorus_mix_filtered = mix;
		r.props.fx_chorus_spread = spread;
		r.props.fx_chorus_spread_filtered = spread;
		r.props.fx_chorus_depth = 0.9f;
		r.props.fx_chorus_depth_filtered = 0.9f;
		r.props.fx_chorus_delay = 0.5f;
		r.props.fx_chorus_delay_filtered = 0.5f;
		r.props.fx_chorus_rate = 0.85f;
		r.props.fx_chorus_rate_filtered = 0.85f;
		r.props.fx_chorus_rate_filtered_prev = -1.f;
		r.props.fx_chorus_feedback = 0.2f;
		r.props.fx_chorus_feedback_filtered = 0.2f;
	};
	Run wide;
	Run mono;
	setupChorus(wide, 1.f, 1.f);
	setupChorus(mono, 0.f, 1.f);
	std::vector<float> wL, wR, mL, mR;
	renderStereo(wide, sr, n, wL, wR);
	renderStereo(mono, sr, n, mL, mR);
	double wideRms = rms2(wL, wR, skip);
	double monoRms = rms2(mL, mR, skip);
	double db = 20.0 * std::log10((monoRms + 1e-12) / (wideRms + 1e-12));
	std::printf("chorus spread 0 vs 100: %.2f dB (rms %.4f / %.4f)\n", db, monoRms, wideRms);
	if (std::fabs(db) > 1.5) fail("chorus spread changes the level by more than 1.5 dB");

	Run dry;
	setupChorus(dry, 0.f, 0.f);
	float dryErr = 0.f;
	for (int i = 0; i < sr / 5; i++) {
		dry.props.tick(64);
		float4x32 in = {0.2f, -0.1f, 0.f, 0.f};
		dry.fx->tick(in, in, false);
	}
	for (int i = 0; i < 2000; i++) {
		float sL = 0.3f * std::sin(0.05f * i);
		float sR = -0.15f * std::sin(0.07f * i);
		dry.props.tick(64);
		float4x32 in = {sL, sR, 0.f, 0.f};
		float4x32 o = dry.fx->tick(in, in, false);
		dryErr = std::max(dryErr, std::fabs(o[0] - sL));
		dryErr = std::max(dryErr, std::fabs(o[1] - sR));
	}
	std::printf("chorus mix 0 spread 0 dry error %.6f\n", dryErr);
	if (dryErr > 1e-4f) fail("chorus spread changes the dry signal");

	Run ph;
	ph.build();
	ph.silence_all();
	ph.props.fx_phaser_enable = 1;
	ph.props.fx_phaser_mix_with_mod = 1.f;
	ph.props.fx_phaser_mix_with_mod_filtered = 1.f;
	ph.props.fx_phaser_spread_with_mod = 0.f;
	ph.props.fx_phaser_spread_with_mod_filtered = 0.f;
	ph.props.fx_phaser_offset = 1;
	ph.props.fx_phaser_shape = 1;
	ph.props.fx_phaser_num_stages = 4;
	ph.props.fx_phaser_feedback_with_mod = 0.4f;
	ph.props.fx_phaser_feedback_with_mod_filtered = 0.4f;
	ph.props.fx_phaser_free = 1;
	ph.props.fx_phaser_rate_hz = 1.f;
	float lr = 0.f;
	for (int i = 0; i < n; i++) {
		float s = 0.25f * std::sin(2.f * 3.14159265f * 220.f * i / sr);
		ph.props.tick(64);
		float4x32 in = {s, s, 0.f, 0.f};
		float4x32 o = ph.fx->tick(in, in, false);
		if (i > skip) lr = std::max(lr, std::fabs(o[0] - o[1]));
	}
	std::printf("phaser spread 0 L-R max %.6f\n", lr);
	if (lr > 1e-4f) fail("phaser spread 0 does not collapse the wet pair");

	auto meanAbs = [&](Run& r, int count) {
		double sum = 0;
		int used = 0;
		for (int i = 0; i < count; i++) {
			float s = 0.4f * std::sin(2.f * 3.14159265f * 80.f * i / sr);
			r.props.tick(64);
			float4x32 in = {s, s, 0.f, 0.f};
			float4x32 o = r.fx->tick(in, in, false);
			if (i > count / 2) {
				sum += o[0];
				used++;
			}
		}
		return used ? sum / used : 0;
	};
	Run dcCh;
	setupChorus(dcCh, 1.f, 1.f);
	dcCh.props.fx_chorus_feedback = 0.95f;
	dcCh.props.fx_chorus_feedback_filtered = 0.95f;
	double chMean = meanAbs(dcCh, sr);
	Run dcPh;
	dcPh.build();
	dcPh.silence_all();
	dcPh.props.fx_phaser_enable = 1;
	dcPh.props.fx_phaser_mix_with_mod = 1.f;
	dcPh.props.fx_phaser_mix_with_mod_filtered = 1.f;
	dcPh.props.fx_phaser_feedback_with_mod = 0.95f;
	dcPh.props.fx_phaser_feedback_with_mod_filtered = 0.95f;
	dcPh.props.fx_phaser_shape = FX_PHASER_SHAPE_SQUARE;
	dcPh.props.fx_phaser_free = 1;
	dcPh.props.fx_phaser_rate_hz = 4.f;
	dcPh.props.fx_phaser_num_stages = 6;
	double phMean = meanAbs(dcPh, sr);
	Run dcDel;
	dcDel.build();
	dcDel.silence_all();
	dcDel.props.fx_delay_enable = 1;
	dcDel.props.fx_delay_mix_with_mod = 1.f;
	dcDel.props.fx_delay_mix_with_mod_filtered = 1.f;
	dcDel.props.fx_delay_feedback_with_mod = 1.f;
	dcDel.props.fx_delay_feedback_with_mod_filtered = 1.f;
	dcDel.props.fx_delay_free = 1;
	dcDel.props.fx_delay_left_free = 0.05f;
	dcDel.props.fx_delay_right_free = 0.07f;
	double delMean = meanAbs(dcDel, sr);
	Run dcDist;
	dcDist.build();
	dcDist.silence_all();
	dcDist.props.fx_dist_enable = 1;
	dcDist.props.fx_dist_mix_with_mod = 1.f;
	dcDist.props.fx_dist_mix_with_mod_filtered = 1.f;
	dcDist.props.fx_dist_amount_1_with_mod = 1.f;
	dcDist.props.fx_dist_amount_1_with_mod_filtered = 1.f;
	dcDist.props.fx_dist_mode_1 = FX_DIST_MODE_1_HARD_CLIP;
	dcDist.props.fx_dist_balance_with_mod = 0.f;
	dcDist.props.fx_dist_balance_with_mod_filtered = 0.f;
	double distMean = meanAbs(dcDist, sr);
	std::printf("dc mean chorus %.5f phaser %.5f delay %.5f distortion %.5f\n", chMean, phMean, delMean, distMean);
	if (std::fabs(chMean) > 0.02) fail("chorus DC");
	if (std::fabs(phMean) > 0.02) fail("phaser DC");
	if (std::fabs(delMean) > 0.02) fail("delay DC");
	if (std::fabs(distMean) > 0.02) fail("distortion DC");
}

static void poisonOne(const char* name, int which, bool phaserTempoZero, int sr) {
	INTERNAL_SAMPLE_RATE = sr;
	Run r;
	r.silence_all();
	r.props.fx_comp_slot = r.props.fx_eq_slot = r.props.fx_chorus_slot = -1;
	r.props.fx_phaser_slot = r.props.fx_dist_slot = r.props.fx_delay_slot = r.props.fx_reverb_slot = -1;
	r.props.fx_comp_mix_with_mod = 1.f;
	r.props.fx_eq_mix_with_mod = 1.f;
	r.props.fx_chorus_mix = 1.f;
	r.props.fx_phaser_mix_with_mod = 1.f;
	r.props.fx_dist_mix_with_mod = 1.f;
	r.props.fx_delay_mix_with_mod = 0.6f;
	r.props.fx_reverb_mix_with_mod = 0.7f;
	r.props.fx_dist_amount_1_with_mod = 0.8f;
	r.props.fx_dist_balance_with_mod = 0.f;
	r.props.fx_comp_threshold_with_mod = 0.25f;
	r.props.fx_comp_ratio_with_mod = 0.7f;
	r.props.fx_delay_feedback_with_mod = 0.45f;
	r.props.fx_delay_free = 1;
	r.props.fx_delay_left_free = 0.08f;
	r.props.fx_delay_right_free = 0.11f;
	r.props.fx_phaser_feedback_with_mod = 0.8f;
	r.props.fx_chorus_depth = 0.6f;
	r.props.fx_eq_mid_gain_with_mod = 0.8f;
	switch (which) {
		case 0: r.props.fx_comp_enable = 1; r.props.fx_comp_slot = 0; break;
		case 1: r.props.fx_eq_enable = 1; r.props.fx_eq_slot = 0; break;
		case 2: r.props.fx_chorus_enable = 1; r.props.fx_chorus_slot = 0; break;
		case 3: r.props.fx_phaser_enable = 1; r.props.fx_phaser_slot = 0; break;
		case 4: r.props.fx_dist_enable = 1; r.props.fx_dist_slot = 0; break;
		case 5: r.props.fx_delay_enable = 1; r.props.fx_delay_slot = 0; break;
		case 6: r.props.fx_reverb_enable = 1; r.props.fx_reverb_slot = 0; break;
	}
	if (phaserTempoZero) {
		r.props.fx_phaser_free = 0;
		r.props.tempo = 0.f;
	}
	r.build();
	int before = g_fails;
	float4x32 sc = {0.f, 0.f, 0.f, 0.f};
	for (int i = 0; i < 8; i++) {
		r.props.tick(64);
		float4x32 in = {0.2f, -0.15f, 0.f, 0.f};
		float4x32 o = r.fx->tick(in, sc, false);
		if (bad(o[0]) || bad(o[1])) {
			fail("poison wake");
			break;
		}
	}
	float poisons[4] = {
		std::numeric_limits<float>::quiet_NaN(),
		std::numeric_limits<float>::infinity(),
		-std::numeric_limits<float>::infinity(),
		1e-40f
	};
	const char* tags[4] = {"nan", "+inf", "-inf", "denormal"};
	for (int p = 0; p < 4; p++) {
		r.props.tick(64);
		float4x32 in = {poisons[p], -poisons[p], 0.f, 0.f};
		r.fx->tick(in, in, false);
		// The plugin no longer replaces a non-finite sample. Reset clears it.
		r.fx->reset();
		float4x32 o = zeros;
		for (int i = 0; i < 64; i++) {
			r.props.tick(64);
			float s = 0.2f * std::sin(2.f * 3.14159265f * 220.f * i / (float)sr);
			float4x32 clean = {s, 0.7f * s, 0.f, 0.f};
			o = r.fx->tick(clean, sc, false);
			if (bad(o[0]) || bad(o[1])) {
				char buf[96];
				std::snprintf(buf, sizeof buf, "%s latched after %s", name, tags[p]);
				fail(buf);
				break;
			}
		}
	}
	if (g_fails == before) std::printf("%s poison ok\n", name);
}

static void setupChorus(data_t& props, float spread, float depth, float delayMs, float feedbackPct) {
	props.prime();
	props.fx_chorus_mix_filtered = 1.f;
	props.fx_chorus_spread = spread;
	props.fx_chorus_spread_filtered = spread;
	props.fx_chorus_depth_filtered = depth;
	props.fx_chorus_delay_filtered = delayMs / 30.f;
	props.fx_chorus_delay_value = delayMs;
	props.fx_chorus_feedback_filtered = (feedbackPct + 90.f) / 180.f;
	props.fx_chorus_feedback_value = feedbackPct;
	props.fx_chorus_rate_value = 0.35f;
	props.fx_chorus_rate_filtered_prev = props.fx_chorus_rate_filtered;
}

static void test_chorus_spread_level() {
	INTERNAL_SAMPLE_RATE = 48000;
	const int sr = 48000;
	const int n = sr;
	const int skip = sr / 2;
	const float freqs[] = {220.f, 1000.f, 5000.f, 0.f};
	const char* names[] = {"220 Hz", "1 kHz", "5 kHz", "noise"};
	for (int k = 0; k < 4; k++) {
		data_t wideProps, monoProps;
		setupChorus(wideProps, 1.f, 0.9f, 15.f, 0.f);
		setupChorus(monoProps, 0.f, 0.9f, 15.f, 0.f);
		chorus_t wide(&wideProps);
		chorus_t mono(&monoProps);
		double wE = 0, mE = 0, diff = 0;
		int count = 0;
		unsigned noise = 1u;
		for (int i = 0; i < n; i++) {
			float s;
			if (freqs[k] == 0.f) {
				noise = noise * 1664525u + 1013904223u;
				s = ((noise >> 8) & 0xffff) / 32768.f - 1.f;
			}
			else
				s = std::sin(2.f * 3.14159265f * freqs[k] * i / sr);
			float4x32 in = {s, s, 0.f, 0.f};
			float4x32 w = wide.tick(1, in);
			float4x32 m = mono.tick(1, in);
			if (i < skip) continue;
			wE += 0.5 * ((double)w[0] * w[0] + (double)w[1] * w[1]);
			mE += 0.5 * ((double)m[0] * m[0] + (double)m[1] * m[1]);
			diff = std::max(diff, (double)std::fabs(m[0] - m[1]));
			count++;
		}
		float wR = (float)std::sqrt(wE / count);
		float mR = (float)std::sqrt(mE / count);
		float db = 20.f * std::log10((mR + 1e-12f) / (wR + 1e-12f));
		std::printf("chorus spread %s  %.2f dB (0: %.3f Vrms, 1: %.3f Vrms) L-R %.4f\n", names[k], db, mR * 5.f, wR * 5.f, diff * 5.f);
		if (std::fabs(db) > 3.f) fail("chorus spread 0 vs 1 level is outside 3 dB");
		if (diff > 1e-3) fail("chorus spread 0 is not mono");
	}
}

struct RevWin { float hiLo; float hiHz; float hiDb; };

// Energy above 10 kHz over energy below 2 kHz, plus the loudest bin above 8 kHz.
static RevWin reverbTail(float dampKHz, int sr, int windowAt) {
	INTERNAL_SAMPLE_RATE = sr;
	data_t props;
	routing_t routing;
	props.prime();
	props.fx_reverb_mid_time_with_mod_value = 10.4f;
	props.fx_reverb_low_time_with_mod_value = 8.8f;
	props.fx_reverb_damping_with_mod_value = dampKHz;
	props.fx_reverb_crossover_with_mod_value = 700.f;
	props.fx_reverb_delay_with_mod_value = 36.f;
	props.fx_reverb_mod_amt_with_mod_filtered = 0.38f;
	props.fx_reverb_mod_rate_with_mod_value = 2.54f;
	props.fx_reverb_mix_with_mod_filtered = 1.f;
	reverb_t rv(&props, &routing);
	const int nfft = 8192;
	const int N = windowAt + nfft;
	std::vector<float> y(N);
	for (int i = 0; i < N; i++) {
		float s = (i == sr / 10) ? 1.f : 0.f;
		float4x32 in = {s, s, 0.f, 0.f};
		float v = rv.tick(1, in)[0];
		y[i] = v;
		if (!(v > -10.f && v < 10.f))
			fail("reverb output was not finite");
	}
	double lo = 0, hi = 0;
	float hiHz = 0.f, hiDb = -200.f;
	for (int k = 1; k < nfft / 2; k++) {
		double re = 0, im = 0;
		double w = 2.0 * 3.141592653589793 * k / nfft;
		for (int i = 0; i < nfft; i++) {
			float x = y[windowAt + i];
			re += x * std::cos(w * i);
			im -= x * std::sin(w * i);
		}
		double p = re * re + im * im;
		float hz = (float)k * sr / nfft;
		if (hz < 2000.f) lo += p;
		if (hz > 10000.f) hi += p;
		float db = 10.f * std::log10((float)(p / nfft) + 1e-20f);
		if (hz >= 8000.f && db > hiDb) { hiDb = db; hiHz = hz; }
	}
	RevWin r;
	r.hiLo = 10.f * std::log10((float)((hi + 1e-20) / (lo + 1e-20)));
	r.hiHz = hiHz;
	r.hiDb = hiDb;
	return r;
}

// Lars, Chain 2.0.5, 48 kHz, 1x. One short render for each fix.
static void test_chain_206() {
	INTERNAL_SAMPLE_RATE = 48000;
	const int sr = 48000;

	// 10 kHz is unchanged from 2.0.5 (HF/LF at 1 s was -3.6 dB). The old
	// 7.2 kHz cap measured -7.9 dB here. 22 kHz is held at that 15 kHz
	// shelf: at 4 s, HF/LF is about -12.7 dB, and the open 22 kHz shelf
	// was -8.4 dB.
	{
		RevWin d10 = reverbTail(10.f, sr, sr);
		std::printf("reverb 10 kHz HF/LF at 1 s %.1f dB\n", d10.hiLo);
		if (!(d10.hiLo > -4.6f && d10.hiLo < -2.6f))
			fail("reverb 10 kHz damping no longer matches 2.0.5");
		RevWin d22 = reverbTail(22.f, sr, 4 * sr);
		std::printf("reverb 22 kHz HF/LF at 4 s %.1f dB loudest>8k %.0f Hz %.1f dB\n",
			d22.hiLo, d22.hiHz, d22.hiDb);
		if (!(d22.hiLo < -11.f))
			fail("reverb at max damping still rings in the top octave");
	}
	for (int rate : {44100, 96000, 192000}) {
		RevWin w = reverbTail(22.f, rate, rate / 5);
		std::printf("reverb %d Hz damp 22 kHz window finite, HF/LF %.1f dB\n", rate, w.hiLo);
	}
	INTERNAL_SAMPLE_RATE = sr;

	// Chorus: 30 ms, 11 Hz, 79% depth. The long-term mean has to sit on zero.
	{
		data_t props;
		props.prime();
		props.fx_chorus_mix_filtered = 1.f;
		props.fx_chorus_spread_filtered = 1.f;
		props.fx_chorus_depth_filtered = 0.79f;
		props.fx_chorus_delay_value = 30.f;
		props.fx_chorus_feedback_value = 0.f;
		props.fx_chorus_rate_value = 10.99f;
		props.fx_chorus_rate_filtered_prev = props.fx_chorus_rate_filtered;
		chorus_t ch(&props);
		double sumL = 0, sumR = 0;
		int n = 0;
		for (int i = 0; i < sr * 2; i++) {
			float s = std::sin(2.f * 3.14159265f * 59.6f * i / sr);
			float4x32 in = {s, s, 0.f, 0.f};
			float4x32 o = ch.tick(1, in);
			if (i > sr) { sumL += o[0]; sumR += o[1]; n++; }
		}
		std::printf("chorus offset L %.5f R %.5f\n", sumL / n, sumR / n);
		if (std::fabs(sumL / n) > 0.008f || std::fabs(sumR / n) > 0.008f)
			fail("chorus delay sweep offsets the waveform");
	}

	// Phaser chorus mode (7 stages), square LFO, high feedback.
	{
		data_t props;
		routing_t routing;
		props.prime();
		props.fx_phaser_num_stages = 7;
		props.fx_phaser_num_stages_value = 7;
		props.fx_phaser_shape = FX_PHASER_SHAPE_SQUARE;
		props.fx_phaser_offset = FX_PHASER_OFFSET_90_DEGREES;
		props.fx_phaser_free = 1;
		props.fx_phaser_rate_hz = 10.f;
		props.fx_phaser_freq_with_mod_filtered = 0.5f;
		props.fx_phaser_feedback_with_mod_value = 77.8f;
		props.fx_phaser_spread_with_mod_filtered = 1.f;
		props.fx_phaser_spread_with_mod_value = 100.f;
		props.fx_phaser_mix_with_mod_filtered = 1.f;
		props.fx_phaser_mix_with_mod_value = 100.f;
		phaser_t ph(&props, &routing);
		double sum = 0;
		int n = 0;
		float peak = 0.f;
		for (int i = 0; i < sr; i++) {
			float s = std::sin(2.f * 3.14159265f * 130.8f * i / sr);
			float4x32 in = {s, s, 0.f, 0.f};
			float4x32 o = ph.tick(1, in);
			peak = std::max(peak, std::fabs(o[0]));
			if (i > sr / 2) { sum += o[0]; n++; }
		}
		std::printf("phaser chorus-mode mean %.5f peak %.2f\n", sum / n, peak);
		if (std::fabs(sum / n) > 0.01f) fail("phaser chorus mode offsets the waveform");
		if (peak > 4.f) fail("phaser chorus mode ran away");
	}

	// Spread 0%: mono (L copied to R, as the module does) matches a stereo
	// pair carrying that same signal, and the two outputs stay together.
	{
		data_t props;
		routing_t routing;
		props.prime();
		props.fx_phaser_num_stages = 6;
		props.fx_phaser_num_stages_value = 6;
		props.fx_phaser_shape = FX_PHASER_SHAPE_SQUARE;
		props.fx_phaser_offset = FX_PHASER_OFFSET_90_DEGREES;
		props.fx_phaser_free = 1;
		props.fx_phaser_rate_hz = 4.f;
		props.fx_phaser_freq_with_mod_filtered = 0.5f;
		props.fx_phaser_feedback_with_mod_value = 40.f;
		props.fx_phaser_spread_with_mod_filtered = 0.f;
		props.fx_phaser_spread_with_mod_value = 0.f;
		props.fx_phaser_mix_with_mod_filtered = 1.f;
		props.fx_phaser_mix_with_mod_value = 100.f;
		phaser_t mono(&props, &routing);
		phaser_t stereo(&props, &routing);
		float diff = 0.f;
		float lr = 0.f;
		for (int i = 0; i < sr / 4; i++) {
			float s = 0.4f * std::sin(2.f * 3.14159265f * 220.f * i / sr);
			float4x32 in = {s, s, 0.f, 0.f};
			float4x32 a = mono.tick(1, in);
			float4x32 b = stereo.tick(1, in);
			diff = std::max(diff, std::fabs(a[0] - b[0]));
			diff = std::max(diff, std::fabs(a[1] - b[1]));
			lr = std::max(lr, std::fabs(a[0] - a[1]));
		}
		std::printf("phaser spread 0 mono-vs-stereo %.6f L-R %.6f\n", diff, lr);
		if (diff > 1e-5f) fail("phaser mono and identical stereo diverged");
		if (lr > 1e-4f) fail("phaser spread 0 did not keep L and R together");
	}
}

static void test_chorus_cubic() {
	INTERNAL_SAMPLE_RATE = 48000;
	const int sr = 48000;
	const float freqs[] = {8000.f, 16000.f};
	for (float freq : freqs) {
		circular_buffer_mono_t line(false);
		double eLin = 0, eCub = 0, eSig = 0;
		int count = 0;
		const int n = sr / 2;
		for (int i = 0; i < n; i++) {
			float x = std::sin(2.f * 3.14159265f * freq * i / sr);
			line.pushSample(x);
			line.popSample();
			float d = 24.f + 6.f * std::sin(2.f * 3.14159265f * 5.f * i / sr);
			if (i < 200) continue;
			float lin = line.delayed(d);
			float cub = line.delayed_cubic(d);
			float ref = std::sin(2.f * 3.14159265f * freq * ((float)i - d) / sr);
			eLin += (double)(lin - ref) * (lin - ref);
			eCub += (double)(cub - ref) * (cub - ref);
			eSig += (double)ref * ref;
			count++;
		}
		float linDb = 10.f * std::log10((float)(eLin / eSig));
		float cubDb = 10.f * std::log10((float)(eCub / eSig));
		std::printf("chorus interp %.0f Hz linear %.1f dB cubic %.1f dB\n", freq, linDb, cubDb);
		if (freq < 10000.f) {
			if (!(cubDb < -30.f)) fail("8 kHz cubic interpolation is not about -33 dB");
		}
		else if (!(cubDb < -12.f))
			fail("16 kHz cubic interpolation is not about -13 dB");
		if (!(cubDb < linDb - 2.f)) fail("cubic interpolation did not beat linear");
	}
}

static void test_delay_ceiling() {
	INTERNAL_SAMPLE_RATE = 48000;
	data_t props;
	routing_t routing;
	props.fx_delay_mode = FX_DELAY_MODE_NORMAL_100PERCENT_SPREAD;
	props.fx_delay_left_sync = 0;
	props.fx_delay_right_sync = 0;
	props.fx_delay_left_free = 0.01f;
	props.fx_delay_right_free = 0.01f;
	props.fx_delay_mod_amt_with_mod_filtered = 0.f;
	props.fx_delay_tone_with_mod_value = 0.f;
	props.fx_delay_width = 1.f;
	props.fx_delay_mix_with_mod_filtered = 1.f;
	props.fx_delay_feedback_with_mod_value = 110.f;
	delay_t delay(&props, &routing);
	const int sr = 48000;
	const int attack = sr / 2;
	const int total = sr * 2;
	float peak = 0.f;
	bool finite = true;
	for (int i = 0; i < total; i++) {
		float env = i < attack ? (float)i / (float)attack : 1.f;
		float s = env * std::sin(2.f * 3.14159265f * 220.f * i / sr);
		float4x32 in = {s, s, 0.f, 0.f};
		float4x32 o = delay.tick(1, in);
		if (!std::isfinite(o[0]) || !std::isfinite(o[1])) finite = false;
		peak = std::max(peak, std::fabs(o[0]));
		peak = std::max(peak, std::fabs(o[1]));
	}
	std::printf("delay 110%% slow 220 Hz peak %.2f V\n", peak * 5.f);
	if (!finite) fail("delay ceiling run was not finite");
	if (peak * 5.f > 10.5f) fail("110% feedback peak is above about 10 V");

	props.fx_delay_feedback_with_mod_value = 99.f;
	delay_t quiet(&props, &routing);
	float quietPeak = 0.f;
	for (int i = 0; i < sr; i++) {
		float s = 0.2f * std::sin(2.f * 3.14159265f * 220.f * i / sr);
		float4x32 in = {s, s, 0.f, 0.f};
		float4x32 o = quiet.tick(1, in);
		quietPeak = std::max(quietPeak, std::fabs(o[0]));
	}
	std::printf("delay 99%% modest peak %.2f V\n", quietPeak * 5.f);
	if (quietPeak * 5.f > 8.f) fail("99% feedback with a modest tone left the linear region");
	if (delay_feedback_saturate(1.2f) != 1.2f || delay_feedback_saturate(-0.4f) != -0.4f)
		fail("feedback below 8 V is not bit-identical");
}

static void test_chorus_feedback_ceiling() {
	INTERNAL_SAMPLE_RATE = 48000;
	data_t props;
	setupChorus(props, 1.f, 1.f, 0.f, 90.f);
	chorus_t chorus(&props);
	const int sr = 48000;
	float peak = 0.f;
	double energy = 0;
	int n = 0;
	bool finite = true;
	for (int i = 0; i < sr; i++) {
		float s = std::sin(2.f * 3.14159265f * 440.f * i / sr);
		float4x32 in = {s, s, 0.f, 0.f};
		float4x32 o = chorus.tick(1, in);
		if (!std::isfinite(o[0]) || !std::isfinite(o[1])) finite = false;
		peak = std::max(peak, std::fabs(o[0]));
		peak = std::max(peak, std::fabs(o[1]));
		if (i > sr / 2) {
			energy += (double)o[0] * o[0];
			n++;
		}
	}
	float rmsV = (float)std::sqrt(energy / n) * 5.f;
	std::printf("chorus feedback +90%% peak %.2f V rms %.2f V\n", peak * 5.f, rmsV);
	if (!finite) fail("chorus feedback run was not finite");
	if (peak * 5.f > 10.5f) fail("chorus feedback peak is above about 10 V");
	if (delay_feedback_saturate(1.f) != 1.f) fail("chorus knee changes samples below 8 V");
}

int main() {
	extern int chainCheckLeaks();
	extern int samplerCheckLeaks();
	if (std::getenv("LEAK_ONLY")) {
		int fails = chainCheckLeaks();
		fails += samplerCheckLeaks();
		return fails ? 1 : 0;
	}
	if (std::getenv("SAMPLER_ONLY")) {
		extern int samplerCheckAll(const char* pluginDir);
		const char* pluginDir = std::getenv("CHAIN_PLUGIN_DIR");
		if (!pluginDir)
			pluginDir = ".";
		int samplerFails = samplerCheckAll(pluginDir);
		std::printf("sampler-only fails %d\n", samplerFails);
		return samplerFails ? 1 : 0;
	}
	const char* names[] = {"comp", "eq", "chorus", "phaser", "dist", "delay", "reverb"};
	for (int sr : {44100, 48000}) {
		for (int i = 0; i < 7; i++) one_effect(names[i], i, sr);
		test_bypass(sr);
		test_reorder(sr);
		test_all(sr);
	}
	test_delay_feedback_loop();
	test_delay_tone();
	test_lookups();
	for (int sr : {44100, 48000}) test_distortion_enable(sr);
	for (int sr : {44100, 48000}) {
		test_xfade_retrigger(sr);
		test_distortion_stale(sr);
		test_phaser_spread(sr);
		test_phaser_square(sr);
	}
	test_play_pos_wrap();
	test_sampler_zones();
#ifdef SAMPLER_SELF_TEST
	{
		int bad = samplerAlignSelfTest();
		std::printf("sampler align self-test mismatches %d\n", bad);
		if (bad != 0)
			fail("resample alignment search disagreed with the scalar search");
	}
#endif
	test_spread_dc();
	test_chorus_spread_level();
	test_chorus_cubic();
	test_chain_206();
	test_delay_ceiling();
	test_chorus_feedback_ceiling();
	// The module's own accumulator is checked with the self-tests.
	// tiny input must not come back as a denormal
	{
		INTERNAL_SAMPLE_RATE = 48000;
		Run r;
		r.build();
		float4x32 in = {1e-40f, -1e-40f, 0.f, 0.f};
		float4x32 o = r.fx->tick(in, in, false);
		if (bad(o[0]) || bad(o[1])) fail("denormal escaped the chain");
		else std::printf("denormal flush ok (%.3g)\n", o[0]);
	}
	for (int sr : {24000, 44100, 96000}) {
		poisonOne("comp", 0, false, sr);
		poisonOne("eq", 1, false, sr);
		poisonOne("chorus", 2, false, sr);
		poisonOne("phaser", 3, false, sr);
		poisonOne("phaser-tempo0", 3, true, sr);
		poisonOne("dist", 4, false, sr);
		poisonOne("delay", 5, false, sr);
		poisonOne("reverb", 6, false, sr);
	}
	if (g_fails) {
		std::printf("%d failure(s)\n", g_fails);
		return 1;
	}

	// Browser preview builds the widget with module == nullptr. addOutput asserts
	// if a port's type was left as the default INPUT.
	extern int chainCheckWidgets(const char* pluginDir);
	extern int chainCheckChain();
	extern int chainCheckSyncDisplay();
	extern int chainCheckRateCv();
	extern int chainCheckSteppedCv();
	extern int chainCheckClockChoice();
	extern int chainCheckChainFont();
	extern int chainCheckDelayFeedback();
	extern int chainCheckPolyInputs();
	extern int chainCheckPlayPos();
	const char* pluginDir = std::getenv("CHAIN_PLUGIN_DIR");
	if (!pluginDir) pluginDir = ".";
	int widgetFails = chainCheckWidgets(pluginDir);
	if (widgetFails) {
		std::printf("%d widget failure(s)\n", widgetFails);
		return 1;
	}
	std::printf("widget preview ok\n");
	int chainFails = chainCheckChain();
	if (chainFails) {
		std::printf("%d chain failure(s)\n", chainFails);
		return 1;
	}
	int syncFails = chainCheckSyncDisplay();
	if (syncFails) {
		std::printf("%d sync-display failure(s)\n", syncFails);
		return 1;
	}
	int rateCvFails = chainCheckRateCv();
	if (rateCvFails) {
		std::printf("%d rate-cv failure(s)\n", rateCvFails);
		return 1;
	}
	int steppedCvFails = chainCheckSteppedCv();
	if (steppedCvFails) {
		std::printf("%d stepped-cv failure(s)\n", steppedCvFails);
		return 1;
	}
	int clockFails = chainCheckClockChoice();
	if (clockFails) {
		std::printf("%d clock-choice failure(s)\n", clockFails);
		return 1;
	}
	int fontFails = chainCheckChainFont();
	if (fontFails) {
		std::printf("%d chain-font failure(s)\n", fontFails);
		return 1;
	}
	int feedbackFails = chainCheckDelayFeedback();
	if (feedbackFails) {
		std::printf("%d delay-feedback failure(s)\n", feedbackFails);
		return 1;
	}
	int polyFails = chainCheckPolyInputs();
	if (polyFails) {
		std::printf("%d poly-input failure(s)\n", polyFails);
		return 1;
	}
	int playFails = chainCheckPlayPos();
	if (playFails) {
		std::printf("%d play-pos failure(s)\n", playFails);
		return 1;
	}
	extern int samplerCheckAll(const char* pluginDir);
	int samplerFails = samplerCheckAll(pluginDir);
	if (samplerFails) {
		std::printf("%d sampler failure(s)\n", samplerFails);
		return 1;
	}
	extern int chainCheckBypass();
	extern int chainCheckEnable();
	extern int chainCheckFinite();
	if (chainCheckBypass()) return 1;
	if (chainCheckEnable()) return 1;
	if (chainCheckFinite()) return 1;
	extern int chainCheckLowRate();
	extern int chainCheckBypassBeat();
	if (chainCheckBypassBeat()) return 1;
	if (chainCheckLowRate()) return 1;
	if (chainCheckLeaks()) return 1;
	if (samplerCheckLeaks()) return 1;
	std::printf("all checks passed\n");
	return 0;
}
