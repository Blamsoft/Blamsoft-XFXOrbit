#include "XFXChain.hpp"
#include <memory>
#include "types.h"
#include "dsp.h"
#include "properties.h"
#include "routing.h"
#include "simd.h"
#include "effects.h"
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <limits>
#if defined(__SSE__)
#include <xmmintrin.h>
#include <pmmintrin.h>
#endif

static void enableFlushToZero() {
#if defined(__SSE__)
	_MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
	_MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
#elif defined(__aarch64__) || defined(__arm64__)
	// ARM FPSCR/FPCR flush-to-zero. There is no SSE MXCSR on arm64.
	uint64_t fpcr;
	__asm__ __volatile__("mrs %0, fpcr" : "=r"(fpcr));
	fpcr |= (1ULL << 24);
	__asm__ __volatile__("msr fpcr, %0" :: "r"(fpcr));
#endif
}

static const char* kLcdNames[] = {"COMP", "EQ", "CHOR", "PHSR", "DIST", "DEL", "REV"};
static const char* kEffectNames[] = {"Compressor", "EQ", "Chorus", "Phaser", "Distortion", "Delay", "Reverb"};
// Chain LCD geometry. Segment14's widest names (COMP, CHOR, PHSR, DIST) are 2.6 em.
// 9 px, with the harness treating glyphs as 15% wider, leaves 5 px beside that advance.
static const float kChainFontPx = 9.f;
static const float kChainBoxX = 16.f;
static const float kChainBoxY = 216.f;
static const float kChainBoxW = 283.f;
static const float kChainBoxH = 22.f;
static const float kChainGap = 3.f;
static const float kChainPad = 2.f;
// A click that jitters by less than this stays a bypass toggle.
static const float kChainDragPx = 4.f;
// Half of a pill. The outline height is the slot, so a radius of 0.5*height is a capsule.
static const float kChainRadius = 0.25f;

// GCC 16 on MinGW aborts in IRA on a vectorized V4SI equality of a short int array
// (issue #4, chainCheckChain). A volatile index keeps the compare scalar. The
// optimize attribute is GCC-only; clang defines __GNUC__ and does not get it.
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("no-tree-vectorize")))
#endif
static bool chainSameInts(const int* a, const int* b, int n) {
	for (volatile int i = 0; i < n; ++i) {
		if (a[i] != b[i]) return false;
	}
	return true;
}
static const int kDelayModeMap[] = {
	FX_DELAY_MODE_NORMAL_100PERCENT_SPREAD,
	FX_DELAY_MODE_PING_PONG_LEFT_100PERCENT_SPREAD,
	FX_DELAY_MODE_REVERSE_100PERCENT_SPREAD
};
static const char* kDelayDiv[] = {
	"4/4", "3/4", "1/2", "3/8", "1/4", "3/16", "1/4T", "1/8", "3/32", "1/8T", "1/16", "1/16T", "1/32", "1/64", "1/128"
};
static const char* kPhaserDiv[] = {
	"32/4", "16/4", "12/4", "8/4", "7/4", "3/2", "5/4", "4/4", "3/4", "1/2", "3/8", "1/4", "3/16", "1/4T", "1/8", "3/32", "1/8T", "1/16", "1/16T", "1/32", "1/64", "1/128"
};
// Free phaser rate: 0.01 Hz at knob 0, 10 Hz at knob 1, log. 0.5 Hz is the old 4/4 division at 120 BPM.
static const float kPhaserHzMin = 0.01f;
static const float kPhaserHzOctaves = 3.f; // 0.01 * 10^3 = 10

static float phaserDivisionRatio(int index) {
	static const float ratio[22] = {
		32.f / 4.f, 16.f / 4.f, 12.f / 4.f, 8.f / 4.f, 7.f / 4.f, 3.f / 2.f, 5.f / 4.f, 1.f,
		3.f / 4.f, 0.5f, 3.f / 8.f, 0.25f, 3.f / 16.f, 1.f / 6.f, 0.125f, 3.f / 32.f,
		1.f / 12.f, 1.f / 16.f, 1.f / 24.f, 1.f / 32.f, 1.f / 64.f, 1.f / 128.f
	};
	index = clamp(index, 0, 21);
	return ratio[index];
}

static float phaserHzFromIndex(int index) {
	// One bar at 120 BPM is 0.5 Hz, then divided by the note ratio.
	float hz = 0.5f / phaserDivisionRatio(index);
	if (hz < kPhaserHzMin) hz = kPhaserHzMin;
	if (hz > 10.f) hz = 10.f;
	return hz;
}

static float phaserNormFromHz(float hz) {
	if (hz < kPhaserHzMin) hz = kPhaserHzMin;
	float v = std::log10(hz / kPhaserHzMin) / kPhaserHzOctaves;
	return clamp(v, 0.f, 1.f);
}
static const char* kDistMode[] = {"Saturate", "Soft Clip", "Hard Clip", "Fold Back", "Sine", "Decimate", "Quantize"};
static const char* kPhaserShape[] = {"Off", "Sine", "Tri", "Saw", "Square", "Random"};
static const char* kPhaserOffset[] = {"0", "90", "180", "270"};
static const char* kDelayModeName[] = {"Normal", "Ping Pong", "Reverse"};

// Tab hit targets from scripts/make_panel.py (21 HP, gap 4, span x=14..301).
static const float kTabX[] = {14.f, 57.03f, 86.22f, 140.88f, 195.71f, 234.04f, 269.24f};
static const float kTabW[] = {39.03f, 25.18f, 50.66f, 50.82f, 34.33f, 31.19f, 31.76f};

// Knob centres from make_mockups.py. Medium knobs are 39.74 px, small are 33.45 px.
struct KnobSpot { int param; int tab; float cx, cy; bool small; };

struct XFXChainModule : Module {
	enum ParamIds {
		COMP_INPUT, COMP_THRESHOLD, COMP_KNEE, COMP_RATIO, COMP_ATTACK, COMP_RELEASE, COMP_OUTPUT, COMP_MIX,
		EQ_LOW_FREQ, EQ_MID_FREQ, EQ_HIGH_FREQ, EQ_MID_Q, EQ_LOW_GAIN, EQ_MID_GAIN, EQ_HIGH_GAIN, EQ_MIX,
		CHORUS_DELAY, CHORUS_RATE, CHORUS_DEPTH, CHORUS_FEEDBACK, CHORUS_SPREAD, CHORUS_MIX,
		PHASER_STAGES, PHASER_RATE, PHASER_FREQ, PHASER_FEEDBACK, PHASER_SHAPE, PHASER_OFFSET, PHASER_SPREAD, PHASER_MIX,
		DIST_MODE1, DIST_AMOUNT1, DIST_TONE1, DIST_BALANCE, DIST_MODE2, DIST_AMOUNT2, DIST_TONE2, DIST_MIX,
		DEL_MODE, DEL_LEFT, DEL_RIGHT, DEL_FEEDBACK, DEL_MOD_AMT, DEL_TONE, DEL_WIDTH, DEL_MOD_RATE, DEL_MIX,
		REV_MID, REV_LOW, REV_CROSS, REV_DAMP, REV_PRE, REV_MOD_AMT, REV_MOD_RATE, REV_MIX,
		CV_ATTEN1, CV_ATTEN2, CV_ATTEN3,
		ENABLE_PARAM,
		NUM_PARAMS
	};
	enum InputIds { SIDE_INPUT, SYNC_INPUT, CV1_INPUT, CV2_INPUT, CV3_INPUT, IN_L_INPUT, IN_R_INPUT, NUM_INPUTS };
	enum OutputIds { OUT_L_OUTPUT, OUT_R_OUTPUT, NUM_OUTPUTS };
	enum LightIds { NUM_LIGHTS };

	data_t props;
	routing_t routing;
	std::unique_ptr<effects_t> effects;
	int tab;
	int order[7];
	int enabled[7];
	// UI thread owns order[] and enabled[]. Audio reads this snapshot so a live
	// reorder never publishes a half-updated permutation.
	// bits 0..20: order, 3 bits per slot. bits 21..27: enabled[fx].
	std::atomic<uint32_t> chainBits;
	int cvAssign[3];
	int oversample; // 0, 1, 2 -> 1x, 2x, 4x
	int shownTab;
	bool syncHigh;
	float syncPeriod;
	float syncTime;
	float resampPhase;
	float holdL, holdR;
	// 1 = the chain is heard, 0 = the bypass copy. Moves over kEnableFadeSeconds.
	float enableMix = 1.f;
	float cvSum[3];
	int hostRate;
	int dspRate;

	struct ChainQuantity : ParamQuantity {
		enum Kind { LIN, POW10, POW2, ENUM, TIME, RATE } kind = LIN;
		float a = 0, b = 1, c = 0;
		// Note divisions while a clock is patched into SYNC. No cable means Hz or ms.
		bool showsDivision() const {
			if (kind != TIME && kind != RATE) return false;
			XFXChainModule* m = dynamic_cast<XFXChainModule*>(module);
			return m && m->syncClocked();
		}
		int divisionCount() const {
			return paramId == PHASER_RATE ? 22 : 15;
		}
		float divisionSpan() const {
			return paramId == PHASER_RATE ? 21.f : 14.f;
		}
		const char* divisionName(int index) const {
			if (index < 0 || index >= divisionCount()) return "";
			return paramId == PHASER_RATE ? kPhaserDiv[index] : kDelayDiv[index];
		}
		void setDivisionIndex(int index) {
			int n = divisionCount();
			index = clamp(index, 0, n - 1);
			setValue((float)index / divisionSpan());
		}
		float getDisplayValue() override {
			float v = getValue();
			if (kind == TIME) {
				if (showsDivision())
					return (float)(int)std::round(clamp(v, 0.f, 1.f) * 14.f);
				return 0.0064f * std::pow(2.f / 0.0064f, v) * 1000.f;
			}
			if (kind == RATE) {
				if (showsDivision())
					return (float)(int)std::round(clamp(v, 0.f, 1.f) * divisionSpan());
				return a * std::pow(10.f, b + c * v);
			}
			if (kind == LIN) return a + b * v;
			if (kind == POW10) return a * std::pow(10.f, b + c * v);
			if (kind == POW2) return a * std::pow(2.f, b * v);
			return v;
		}
		void setDisplayValue(float displayValue) override {
			if (showsDivision()) {
				setDivisionIndex((int)std::round(displayValue));
				return;
			}
			if (kind == ENUM) { setValue(displayValue); return; }
			if (kind == LIN) { setValue((displayValue - a) / b); return; }
			if (kind == TIME) {
				float sec = displayValue / 1000.f;
				if (sec <= 0.f) return;
				setValue(std::log(sec / 0.0064f) / std::log(2.f / 0.0064f));
				return;
			}
			if (kind == POW10 || kind == RATE) {
				if (displayValue <= 0.f || a == 0.f || c == 0.f) return;
				setValue((std::log10(displayValue / a) - b) / c);
				return;
			}
			if (kind == POW2) {
				if (displayValue <= 0.f) return;
				setValue(std::log(displayValue / a) / std::log(2.f) / b);
			}
		}
		std::string getDisplayValueString() override {
			int id = paramId;
			if (id == PHASER_STAGES) {
				int n = (int)std::round(getValue());
				return n >= 7 ? "Chorus" : string::f("%d", n);
			}
			if (id == PHASER_SHAPE) return kPhaserShape[(int)std::round(clamp(getValue(), 0.f, 5.f))];
			if (id == PHASER_OFFSET) return kPhaserOffset[(int)std::round(clamp(getValue(), 0.f, 3.f))];
			if (id == DIST_MODE1 || id == DIST_MODE2) return kDistMode[(int)std::round(clamp(getValue(), 0.f, 6.f))];
			if (id == DEL_MODE) return kDelayModeName[(int)std::round(clamp(getValue(), 0.f, 2.f))];
			if (showsDivision())
				return divisionName((int)std::round(clamp(getValue(), 0.f, 1.f) * divisionSpan()));
			return ParamQuantity::getDisplayValueString();
		}
		std::string getUnit() override {
			if (showsDivision()) return " div";
			return ParamQuantity::getUnit();
		}
		void setDisplayValueString(std::string s) override {
			if (!showsDivision()) {
				ParamQuantity::setDisplayValueString(s);
				return;
			}
			std::string t = s;
			for (char& c : t) c = (char)std::tolower((unsigned char)c);
			while (!t.empty() && std::isspace((unsigned char)t.front())) t.erase(t.begin());
			while (!t.empty() && std::isspace((unsigned char)t.back())) t.pop_back();
			if (t.size() >= 4 && t.compare(t.size() - 4, 4, " div") == 0)
				t = t.substr(0, t.size() - 4);
			while (!t.empty() && std::isspace((unsigned char)t.back())) t.pop_back();
			for (int i = 0; i < divisionCount(); i++) {
				std::string name = divisionName(i);
				for (char& c : name) c = (char)std::tolower((unsigned char)c);
				if (t == name) {
					setDivisionIndex(i);
					return;
				}
			}
			char* end = NULL;
			float v = std::strtof(t.c_str(), &end);
			if (end != t.c_str()) {
				while (*end && std::isspace((unsigned char)*end)) end++;
				if (*end == 0)
					setDivisionIndex((int)std::round(v));
			}
		}
	};


	XFXChainModule() {
		enableFlushToZero();

		config(NUM_PARAMS, NUM_INPUTS, NUM_OUTPUTS, NUM_LIGHTS);
		configBypass(IN_L_INPUT, OUT_L_OUTPUT);
		configBypass(IN_R_INPUT, OUT_R_OUTPUT);

		auto lin = [&](int id, float def, const char* name, const char* unit, float a, float b) {
			configParam<ChainQuantity>(id, 0.f, 1.f, def, name, unit);
			auto* q = (ChainQuantity*)paramQuantities[id];
			q->kind = ChainQuantity::LIN;
			q->a = a; q->b = b; q->c = 0.f;
		};
		auto pow10 = [&](int id, float def, const char* name, const char* unit, float a, float b, float c) {
			configParam<ChainQuantity>(id, 0.f, 1.f, def, name, unit);
			auto* q = (ChainQuantity*)paramQuantities[id];
			q->kind = ChainQuantity::POW10;
			q->a = a; q->b = b; q->c = c;
		};
		auto pow2 = [&](int id, float def, const char* name, const char* unit, float a, float b) {
			configParam<ChainQuantity>(id, 0.f, 1.f, def, name, unit);
			auto* q = (ChainQuantity*)paramQuantities[id];
			q->kind = ChainQuantity::POW2;
			q->a = a; q->b = b; q->c = 0.f;
		};
		auto stepped = [&](int id, float min, float max, float def, const char* name, const char* unit) {
			configParam<ChainQuantity>(id, min, max, def, name, unit);
			paramQuantities[id]->snapEnabled = true;
			((ChainQuantity*)paramQuantities[id])->kind = ChainQuantity::ENUM;
		};

		lin(COMP_INPUT, 0.5f, "Compressor - Input", " dB", -12.f, 24.f);
		lin(COMP_THRESHOLD, 0.7f, "Compressor - Threshold", " dB", -36.f, 36.f);
		lin(COMP_KNEE, 0.003611111f, "Compressor - Knee", " dB", 0.f, 36.f);
		pow2(COMP_RATIO, 0.21f, "Compressor - Ratio", ":1", 1.f, 4.f);
		lin(COMP_ATTACK, 0.343434343f, "Compressor - Attack", " ms", 1.f, 99.f);
		lin(COMP_RELEASE, 0.314545455f, "Compressor - Release", " ms", 50.f, 550.f);
		lin(COMP_OUTPUT, 0.5f, "Compressor - Output", " dB", -12.f, 24.f);
		lin(COMP_MIX, 1.f, "Compressor - Mix", "%", 0.f, 100.f);

		pow10(EQ_LOW_FREQ, 0.5f, "EQ - Low Frequency", " Hz", 2.f, 1.f, 1.f);
		pow10(EQ_MID_FREQ, 0.5f, "EQ - Mid Frequency", " Hz", 1.f, 2.f, 2.f);
		pow10(EQ_HIGH_FREQ, 0.5f, "EQ - High Frequency", " Hz", 2.f, 3.f, 1.f);
		lin(EQ_MID_Q, 0.444444444f, "EQ - Mid Q", "", 0.2f, 1.8f);
		lin(EQ_LOW_GAIN, 0.5f, "EQ - Low Gain", " dB", -24.f, 48.f);
		lin(EQ_MID_GAIN, 0.5f, "EQ - Mid Gain", " dB", -24.f, 48.f);
		lin(EQ_HIGH_GAIN, 0.5f, "EQ - High Gain", " dB", -24.f, 48.f);
		lin(EQ_MIX, 1.f, "EQ - Mix", "%", 0.f, 100.f);

		lin(CHORUS_DELAY, 10.f / 30.f, "Chorus - Delay", " ms", 0.f, 30.f);
		configParam<ChainQuantity>(CHORUS_RATE, 0.f, 1.f, 0.5f, "Chorus - Rate", " Hz");
		((ChainQuantity*)paramQuantities[CHORUS_RATE])->kind = ChainQuantity::RATE;
		((ChainQuantity*)paramQuantities[CHORUS_RATE])->a = 2.f;
		((ChainQuantity*)paramQuantities[CHORUS_RATE])->b = -1.f;
		((ChainQuantity*)paramQuantities[CHORUS_RATE])->c = 2.f;
		lin(CHORUS_DEPTH, 0.1f, "Chorus - Depth", "%", 0.f, 100.f);
		lin(CHORUS_FEEDBACK, 0.5f, "Chorus - Feedback", "%", -90.f, 180.f);
		lin(CHORUS_SPREAD, 1.f, "Chorus - Spread", "%", 0.f, 100.f);
		lin(CHORUS_MIX, 0.25f, "Chorus - Mix", "%", 0.f, 100.f);

		stepped(PHASER_STAGES, 1.f, 7.f, 5.f, "Phaser - Stages", "");
		configParam<ChainQuantity>(PHASER_RATE, 0.f, 1.f, phaserNormFromHz(0.5f), "Phaser - Rate", " Hz");
		((ChainQuantity*)paramQuantities[PHASER_RATE])->kind = ChainQuantity::RATE;
		((ChainQuantity*)paramQuantities[PHASER_RATE])->a = kPhaserHzMin;
		((ChainQuantity*)paramQuantities[PHASER_RATE])->b = 0.f;
		((ChainQuantity*)paramQuantities[PHASER_RATE])->c = kPhaserHzOctaves;
		pow10(PHASER_FREQ, 0.5f, "Phaser - Frequency", " Hz", 1.6f, 1.f, 3.096910013008056f);
		lin(PHASER_FEEDBACK, 0.510204082f, "Phaser - Feedback", "%", 0.f, 98.f);
		stepped(PHASER_SHAPE, 0.f, 5.f, 2.f, "Phaser - Shape", "");
		stepped(PHASER_OFFSET, 0.f, 3.f, 1.f, "Phaser - Offset", "°");
		lin(PHASER_SPREAD, 1.f, "Phaser - Spread", "%", 0.f, 100.f);
		lin(PHASER_MIX, 0.5f, "Phaser - Mix", "%", 0.f, 100.f);

		stepped(DIST_MODE1, 0.f, 6.f, 0.f, "Distortion - Mode 1", "");
		lin(DIST_AMOUNT1, 0.25f, "Distortion - Amount 1", "%", 0.f, 100.f);
		lin(DIST_TONE1, 0.5f, "Distortion - Tone 1", "%", -100.f, 200.f);
		lin(DIST_BALANCE, 0.f, "Distortion - D1-D2", "%", -100.f, 200.f);
		stepped(DIST_MODE2, 0.f, 6.f, 0.f, "Distortion - Mode 2", "");
		lin(DIST_AMOUNT2, 0.25f, "Distortion - Amount 2", "%", 0.f, 100.f);
		lin(DIST_TONE2, 0.5f, "Distortion - Tone 2", "%", -100.f, 200.f);
		lin(DIST_MIX, 1.f, "Distortion - Mix", "%", 0.f, 100.f);

		stepped(DEL_MODE, 0.f, 2.f, 0.f, "Delay - Mode", "");
		configParam<ChainQuantity>(DEL_LEFT, 0.f, 1.f, 0.5f, "Delay - Left Time", " ms");
		((ChainQuantity*)paramQuantities[DEL_LEFT])->kind = ChainQuantity::TIME;
		configParam<ChainQuantity>(DEL_RIGHT, 0.f, 1.f, 0.5f, "Delay - Right Time", " ms");
		((ChainQuantity*)paramQuantities[DEL_RIGHT])->kind = ChainQuantity::TIME;
		lin(DEL_FEEDBACK, 39.f / 110.f, "Delay - Feedback", "%", 0.f, 110.f);
		lin(DEL_MOD_AMT, 0.2f, "Delay - Mod Amount", "%", 0.f, 100.f);
		lin(DEL_TONE, 0.5f, "Delay - Tone", "%", -100.f, 200.f);
		lin(DEL_WIDTH, 1.f, "Delay - Width", "", 0.f, 10.f);
		configParam<ChainQuantity>(DEL_MOD_RATE, 0.f, 1.f, 0.215682f, "Delay - Mod Rate", " Hz");
		((ChainQuantity*)paramQuantities[DEL_MOD_RATE])->kind = ChainQuantity::RATE;
		((ChainQuantity*)paramQuantities[DEL_MOD_RATE])->a = 2.f;
		((ChainQuantity*)paramQuantities[DEL_MOD_RATE])->b = -1.f;
		((ChainQuantity*)paramQuantities[DEL_MOD_RATE])->c = 2.f;
		lin(DEL_MIX, 0.25f, "Delay - Mix", "%", 0.f, 100.f);

		pow2(REV_MID, 0.5f, "Reverb - Mid Time", " s", 0.5f, 6.f);
		pow2(REV_LOW, 0.597494f, "Reverb - Low Time", " s", 0.5f, 6.f);
		pow10(REV_CROSS, 0.880939f, "Reverb - Crossover", " Hz", 50.f, 0.f, 1.301029995663981f);
		pow10(REV_DAMP, 0.5162f, "Reverb - Damping", " kHz", 1.5f, 0.f, 1.166331421766525f);
		lin(REV_PRE, 0.08f, "Reverb - Pre-delay", " ms", 0.f, 250.f);
		lin(REV_MOD_AMT, 0.38f, "Reverb - Mod Amount", "%", 0.f, 100.f);
		configParam<ChainQuantity>(REV_MOD_RATE, 0.f, 1.f, 0.440598f, "Reverb - Mod Rate", " Hz");
		((ChainQuantity*)paramQuantities[REV_MOD_RATE])->kind = ChainQuantity::RATE;
		((ChainQuantity*)paramQuantities[REV_MOD_RATE])->a = 5.f;
		((ChainQuantity*)paramQuantities[REV_MOD_RATE])->b = -1.f;
		((ChainQuantity*)paramQuantities[REV_MOD_RATE])->c = 1.602059991327963f;
		lin(REV_MIX, 0.25f, "Reverb - Mix", "%", 0.f, 100.f);

		configSwitch(ENABLE_PARAM, 0.f, 1.f, 1.f, "Enable", {"Bypassed", "Enabled"});

		configParam(CV_ATTEN1, -1.f, 1.f, 0.f, "CV 1 - Trim", "%", 0.f, 100.f, 0.f);
		configParam(CV_ATTEN2, -1.f, 1.f, 0.f, "CV 2 - Trim", "%", 0.f, 100.f, 0.f);
		configParam(CV_ATTEN3, -1.f, 1.f, 0.f, "CV 3 - Trim", "%", 0.f, 100.f, 0.f);

		configInput(SIDE_INPUT, "Sidechain");
		configInput(SYNC_INPUT, "Sync clock");
		configInput(CV1_INPUT, "CV 1");
		configInput(CV2_INPUT, "CV 2");
		configInput(CV3_INPUT, "CV 3");
		inputInfos[CV1_INPUT]->description = "Unassigned";
		inputInfos[CV2_INPUT]->description = "Unassigned";
		inputInfos[CV3_INPUT]->description = "Unassigned";
		configInput(IN_L_INPUT, "Left");
		configInput(IN_R_INPUT, "Right");
		configOutput(OUT_L_OUTPUT, "Left");
		configOutput(OUT_R_OUTPUT, "Right");

		shownTab = -1;
		cvAssign[0] = cvAssign[1] = cvAssign[2] = -1;
		setDefaultChain();
		oversample = 0;
		syncHigh = false;
		syncPeriod = 0.5f;
		syncTime = 0.f;
		resampPhase = 0.f;
		holdL = holdR = 0.f;
		hostRate = 48000;
		dspRate = 48000;
		INTERNAL_SAMPLE_RATE = 48000;
		applyChain();
		props.prime();
		effects.reset(new effects_t(&props, &routing));
	}

	bool syncClocked() { return inputs[SYNC_INPUT].isConnected(); }

	void onReset(const ResetEvent& e) override {
		// ParamQuantity::reset goes through the engine. The headless harness has none.
		if (APP && APP->engine)
			Module::onReset(e);
		cvAssign[0] = cvAssign[1] = cvAssign[2] = -1;
		oversample = 0;
		setDefaultChain();
		refreshCvPorts();
		// Initialize restores the ENABLE param to on. The crossfade has to
		// follow it, or a finished bypass fade stays at dry after reset.
		if (!(APP && APP->engine))
			params[ENABLE_PARAM].setValue(paramQuantities[ENABLE_PARAM]->defaultValue);
		enableMix = params[ENABLE_PARAM].getValue() > 0.5f ? 1.f : 0.f;
	}

	void onSampleRateChange() override {
		int host = (int)APP->engine->getSampleRate();
		int dsp = host > 48000 ? 48000 : host;
		if (dsp < 1) dsp = 48000;
		hostRate = host;
		if (dsp != dspRate) {
			dspRate = dsp;
			INTERNAL_SAMPLE_RATE = dsp;
			if (effects) effects->reset();
		}
	}

	json_t* dataToJson() override {
		json_t* root = json_object();
		json_object_set_new(root, "tab", json_integer(tab));
		json_object_set_new(root, "oversample", json_integer(oversample));
		json_t* o = json_array();
		json_t* e = json_array();
		for (int i = 0; i < 7; i++) {
			json_array_append_new(o, json_integer(order[i]));
			json_array_append_new(e, json_integer(enabled[i]));
		}
		json_object_set_new(root, "order", o);
		json_object_set_new(root, "enabled", e);
		json_t* c = json_array();
		for (int i = 0; i < 3; i++) json_array_append_new(c, json_integer(cvAssign[i]));
		json_object_set_new(root, "cvAssign", c);
		// Marks the phaser rate knob as 0–1 Hz. Absent on patches that stored a division index.
		json_object_set_new(root, "phaserRateHz", json_true());
		// Delay feedback is percent/110. Absent on patches that stored percent/95.
		json_object_set_new(root, "delayFeedback110", json_true());
		return root;
	}

	void dataFromJson(json_t* root) override {
		json_t* t = json_object_get(root, "tab");
		if (t) tab = (int)json_integer_value(t);
		json_t* os = json_object_get(root, "oversample");
		if (os) oversample = (int)json_integer_value(os);
		json_t* o = json_object_get(root, "order");
		json_t* e = json_object_get(root, "enabled");
		if (o && e) {
			bool seen[7] = {};
			bool ok = true;
			int tmp[7];
			for (int i = 0; i < 7; i++) {
				tmp[i] = (int)json_integer_value(json_array_get(o, i));
				enabled[i] = (int)json_integer_value(json_array_get(e, i)) ? 1 : 0;
				if (tmp[i] < 0 || tmp[i] > 6 || seen[tmp[i]]) ok = false;
				else seen[tmp[i]] = true;
			}
			if (ok) for (int i = 0; i < 7; i++) order[i] = tmp[i];
		}
		json_t* c = json_object_get(root, "cvAssign");
		if (c) for (int i = 0; i < 3; i++) cvAssign[i] = (int)json_integer_value(json_array_get(c, i));
		tab = clamp(tab, 0, 6);
		oversample = clamp(oversample, 0, 2);
		for (int i = 0; i < 3; i++) {
			if (cvAssign[i] < -1 || cvAssign[i] >= CV_ATTEN1) cvAssign[i] = -1;
		}
		// Saved alpha patches keep their enabled/order/tab. Only a missing key stays on the fresh-module default.
		// Phaser rate used to be a division index 0–21. Map that to the free Hz of the same division at 120 BPM.
		if (!json_object_get(root, "phaserRateHz")) {
			float stored = params[PHASER_RATE].getValue();
			float nearest = std::round(stored);
			if (nearest >= 0.f && nearest <= 21.f && std::fabs(stored - nearest) < 0.001f)
				params[PHASER_RATE].setValue(phaserNormFromHz(phaserHzFromIndex((int)nearest)));
		}
		// The knob is still 0..1. Old saves meant percent/95, so 60% was 60/95. Rescale onto percent/110
		// so that same knob position still reads 60%, not 60/95*110.
		if (!json_object_get(root, "delayFeedback110")) {
			float stored = params[DEL_FEEDBACK].getValue();
			params[DEL_FEEDBACK].setValue(stored * (95.f / 110.f));
		}
		publishChain();
		refreshCvPorts();
	}

	void applyChain() {
		int liveOrder[7];
		int liveEnabled[7];
		loadChain(liveOrder, liveEnabled);
		for (int slot = 0; slot < 7; slot++) {
			int fx = liveOrder[slot];
			if (fx < 0 || fx > 6) continue;
			int on = liveEnabled[fx];
			switch (fx) {
				case 0: props.fx_comp_slot = slot; props.fx_comp_enable = on; break;
				case 1: props.fx_eq_slot = slot; props.fx_eq_enable = on; break;
				case 2: props.fx_chorus_slot = slot; props.fx_chorus_enable = on; break;
				case 3: props.fx_phaser_slot = slot; props.fx_phaser_enable = on; break;
				case 4: props.fx_dist_slot = slot; props.fx_dist_enable = on; break;
				case 5: props.fx_delay_slot = slot; props.fx_delay_enable = on; break;
				case 6: props.fx_reverb_slot = slot; props.fx_reverb_enable = on; break;
			}
		}
	}

	float readParam(int id, float minV, float maxV, bool integer) {
		float v = params[id].getValue();
		for (int i = 0; i < 3; i++) {
			if (cvAssign[i] == id && inputs[CV1_INPUT + i].isConnected())
				// Stepped params store the step index, so ±5 V covers the span. Continuous knobs stay 0..1.
				v += params[CV_ATTEN1 + i].getValue() * 0.1f * cvSum[i] * (integer ? (maxV - minV) : 1.f);
		}
		v = clamp(v, minV, maxV);
		if (integer) v = std::round(v);
		return v;
	}

	void pullParams() {
		for (int i = 0; i < 3; i++)
			cvSum[i] = inputs[CV1_INPUT + i].isConnected() ? inputs[CV1_INPUT + i].getVoltageSum() : 0.f;
		props.fx_comp_input_gain_with_mod = readParam(COMP_INPUT, 0, 1, false);
		props.fx_comp_threshold_with_mod = readParam(COMP_THRESHOLD, 0, 1, false);
		props.fx_comp_knee_with_mod = readParam(COMP_KNEE, 0, 1, false);
		props.fx_comp_ratio_with_mod = readParam(COMP_RATIO, 0, 1, false);
		props.fx_comp_attack_with_mod = readParam(COMP_ATTACK, 0, 1, false);
		props.fx_comp_release_with_mod = readParam(COMP_RELEASE, 0, 1, false);
		props.fx_comp_output_gain_with_mod = readParam(COMP_OUTPUT, 0, 1, false);
		props.fx_comp_mix_with_mod = readParam(COMP_MIX, 0, 1, false);

		props.fx_eq_low_freq_with_mod = readParam(EQ_LOW_FREQ, 0, 1, false);
		props.fx_eq_mid_freq_with_mod = readParam(EQ_MID_FREQ, 0, 1, false);
		props.fx_eq_high_freq_with_mod = readParam(EQ_HIGH_FREQ, 0, 1, false);
		props.fx_eq_mid_q_with_mod = readParam(EQ_MID_Q, 0, 1, false);
		props.fx_eq_low_gain_with_mod = readParam(EQ_LOW_GAIN, 0, 1, false);
		props.fx_eq_mid_gain_with_mod = readParam(EQ_MID_GAIN, 0, 1, false);
		props.fx_eq_high_gain_with_mod = readParam(EQ_HIGH_GAIN, 0, 1, false);
		props.fx_eq_mix_with_mod = readParam(EQ_MIX, 0, 1, false);

		props.fx_chorus_delay = readParam(CHORUS_DELAY, 0, 1, false);
		{
			float cr = readParam(CHORUS_RATE, 0, 1, false);
			props.fx_chorus_rate = cr;
			if (syncClocked()) {
				props.fx_chorus_sync = 1;
				props.fx_chorus_rate_div = (int)std::round(cr * 14.f);
			}
			else {
				props.fx_chorus_sync = 0;
			}
		}
		props.fx_chorus_depth = readParam(CHORUS_DEPTH, 0, 1, false);
		props.fx_chorus_feedback = readParam(CHORUS_FEEDBACK, 0, 1, false);
		props.fx_chorus_spread = readParam(CHORUS_SPREAD, 0, 1, false);
		props.fx_chorus_mix = readParam(CHORUS_MIX, 0, 1, false);

		props.fx_phaser_num_stages = (int)readParam(PHASER_STAGES, 1, 7, true);
		{
			// CV offsets the 0–1 knob, then the log curve or the division list.
			float ph = readParam(PHASER_RATE, 0, 1, false);
			if (syncClocked()) {
				props.fx_phaser_free = 0;
				props.fx_phaser_rate = (int)std::round(ph * 21.f);
			}
			else {
				props.fx_phaser_free = 1;
				props.fx_phaser_rate_hz = kPhaserHzMin * std::pow(10.f, kPhaserHzOctaves * ph);
			}
		}
		props.fx_phaser_freq_with_mod = readParam(PHASER_FREQ, 0, 1, false);
		props.fx_phaser_feedback_with_mod = readParam(PHASER_FEEDBACK, 0, 1, false);
		props.fx_phaser_shape = (int)readParam(PHASER_SHAPE, 0, 5, true);
		props.fx_phaser_offset = (int)readParam(PHASER_OFFSET, 0, 3, true);
		props.fx_phaser_spread_with_mod = readParam(PHASER_SPREAD, 0, 1, false);
		props.fx_phaser_mix_with_mod = readParam(PHASER_MIX, 0, 1, false);

		props.fx_dist_mode_1 = (int)readParam(DIST_MODE1, 0, 6, true);
		props.fx_dist_amount_1_with_mod = readParam(DIST_AMOUNT1, 0, 1, false);
		props.fx_dist_tone_1_with_mod = readParam(DIST_TONE1, 0, 1, false);
		props.fx_dist_balance_with_mod = readParam(DIST_BALANCE, 0, 1, false);
		props.fx_dist_mode_2 = (int)readParam(DIST_MODE2, 0, 6, true);
		props.fx_dist_amount_2_with_mod = readParam(DIST_AMOUNT2, 0, 1, false);
		props.fx_dist_tone_2_with_mod = readParam(DIST_TONE2, 0, 1, false);
		props.fx_dist_mix_with_mod = readParam(DIST_MIX, 0, 1, false);

		int mode = (int)readParam(DEL_MODE, 0, 2, true);
		props.fx_delay_mode = kDelayModeMap[mode];
		float left = readParam(DEL_LEFT, 0, 1, false);
		float right = readParam(DEL_RIGHT, 0, 1, false);
		float delayMod = readParam(DEL_MOD_RATE, 0, 1, false);
		float reverbMod = readParam(REV_MOD_RATE, 0, 1, false);
		bool leftSync = syncClocked();
		bool rightSync = leftSync;
		bool delayModSync = leftSync;
		bool reverbModSync = leftSync;
		props.fx_delay_left_sync = leftSync ? 1 : 0;
		props.fx_delay_right_sync = rightSync ? 1 : 0;
		props.fx_delay_mod_sync = delayModSync ? 1 : 0;
		props.fx_reverb_mod_sync = reverbModSync ? 1 : 0;
		props.sync_on = (delayModSync || reverbModSync) ? 1 : 0;
		props.fx_delay_free = (leftSync || rightSync) ? 0 : 1;
		if (leftSync)
			props.fx_delay_left_time = (int)std::round(left * 14.f);
		else
			props.fx_delay_left_free = 0.0064f * std::pow(2.f / 0.0064f, left);
		if (rightSync)
			props.fx_delay_right_time = (int)std::round(right * 14.f);
		else
			props.fx_delay_right_free = 0.0064f * std::pow(2.f / 0.0064f, right);
		if (delayModSync)
			props.fx_delay_mod_rate_div = (int)std::round(delayMod * 14.f);
		if (reverbModSync)
			props.fx_reverb_mod_rate_div = (int)std::round(reverbMod * 14.f);
		props.fx_delay_feedback_with_mod = readParam(DEL_FEEDBACK, 0, 1, false);
		props.fx_delay_mod_amt_with_mod = readParam(DEL_MOD_AMT, 0, 1, false);
		props.fx_delay_tone_with_mod = readParam(DEL_TONE, 0, 1, false);
		props.fx_delay_width = readParam(DEL_WIDTH, 0, 1, false);
		props.fx_delay_mod_rate_with_mod = delayMod;
		props.fx_delay_mix_with_mod = readParam(DEL_MIX, 0, 1, false);

		props.fx_reverb_low_time_with_mod = readParam(REV_LOW, 0, 1, false);
		props.fx_reverb_mid_time_with_mod = readParam(REV_MID, 0, 1, false);
		props.fx_reverb_crossover_with_mod = readParam(REV_CROSS, 0, 1, false);
		props.fx_reverb_damping_with_mod = readParam(REV_DAMP, 0, 1, false);
		props.fx_reverb_delay_with_mod = readParam(REV_PRE, 0, 1, false);
		props.fx_reverb_mod_amt_with_mod = readParam(REV_MOD_AMT, 0, 1, false);
		props.fx_reverb_mod_rate_with_mod = reverbMod;
		props.fx_reverb_mix_with_mod = readParam(REV_MIX, 0, 1, false);

		props.distortion_oversampling = oversample;
		props.oversampling = 0;
		applyChain();
	}

	void stepClock(float dt) {
		syncTime += dt;
		if (!inputs[SYNC_INPUT].isConnected()) {
			props.tempo = 120.f;
			return;
		}
		bool high = inputs[SYNC_INPUT].getVoltage() >= 1.f;
		if (high && !syncHigh) {
			if (syncTime > 0.02f && syncTime < 2.f) syncPeriod = syncTime;
			syncTime = 0.f;
		}
		syncHigh = high;
		props.tempo = 60.f / syncPeriod;
	}

	void dspSample(float inL, float inR, float side, float& outL, float& outR) {
		props.tick(64);
		float4x32 in = {inL, inR, 0.f, 0.f};
		float4x32 sc = {side, side, 0.f, 0.f};
		float4x32 o = effects->tick(in, sc, inputs[SIDE_INPUT].isConnected());
		outL = o[0];
		outR = o[1];
	}

	// 15 ms. Long enough that a toggle is not a click, short enough that bypass still feels immediate.
	// Linear, because the dry copy and the wet chain are the same signal plus processing:
	// a constant-power law would bump the level while they still agree.
	static constexpr float kEnableFadeSeconds = 0.015f;

	void advancePlayPos(double sampleTime) {
		props.play_pos += kPlayPosUnitsPerBeat * ((double)props.tempo / 60.0) * sampleTime;
		if (props.play_pos > kPlayPosUnitsPerBeat * kPlayPosWrapBeats)
			props.play_pos -= kPlayPosUnitsPerBeat * kPlayPosWrapBeats;
	}

	void process(const ProcessArgs& args) override {
		int host = (int)args.sampleRate;
		if (host < 1) host = 48000;
		int dsp = host > 48000 ? 48000 : host;
		if (dsp != dspRate) {
			dspRate = dsp;
			INTERNAL_SAMPLE_RATE = dsp;
			effects->reset();
		}
		hostRate = host;
		float dt = args.sampleRate >= 1.f ? args.sampleTime : (1.f / (float)host);
		stepClock(dt);
		pullParams();
		// One host sample, enabled or bypassed. Above 48 kHz the effect engine
		// still runs at 48 kHz, but the beat must not inherit that clock.
		advancePlayPos((double)dt);

		bool inLCon = inputs[IN_L_INPUT].isConnected();
		bool inRCon = inputs[IN_R_INPUT].isConnected();
		float dryL = inLCon ? inputs[IN_L_INPUT].getVoltageSum() : 0.f;
		float dryR = inRCon ? inputs[IN_R_INPUT].getVoltageSum() : 0.f;
		if (inLCon && !inRCon) dryR = dryL;
		if (inRCon && !inLCon) dryL = dryR;

		float target = params[ENABLE_PARAM].getValue() > 0.5f ? 1.f : 0.f;
		// Re-enable flushes delay, reverb, and chorus memory. A stale tail would
		// otherwise arrive as a burst. The fade then brings the fresh processing
		// in from silence. Turning the switch off keeps the DSP running for the
		// fade, so the tail that is already playing dies out instead of being cut.
		if (enableMix <= 0.f && target > 0.f)
			effects->reset();
		float denom = kEnableFadeSeconds * (float)host;
		float step = denom > 1.f ? 1.f / denom : 1.f;
		if (enableMix < target)
			enableMix = std::min(target, enableMix + step);
		else if (enableMix > target)
			enableMix = std::max(target, enableMix - step);

		if (enableMix <= 0.f) {
			processBypass(args);
			return;
		}

		float side = inputs[SIDE_INPUT].isConnected() ? inputs[SIDE_INPUT].getVoltageSum() : 0.f;
		// ±5 V is full scale inside the effect code (±1).
		float L = dryL * 0.2f;
		float R = dryR * 0.2f;
		side *= 0.2f;

		float oL, oR;
		if (host == dsp) {
			dspSample(L, R, side, oL, oR);
		}
		else {
			// Host is above 48 kHz. Run the effects at 48 kHz and hold.
			resampPhase += (float)dsp / (float)host;
			if (resampPhase >= 1.f) {
				resampPhase -= 1.f;
				dspSample(L, R, side, holdL, holdR);
			}
			oL = holdL;
			oR = holdR;
		}
		float wetL = oL * 5.f;
		float wetR = oR * 5.f;
		float g = enableMix;
		float outL = g * wetL + (1.f - g) * dryL;
		float outR = g * wetR + (1.f - g) * dryR;
		outputs[OUT_L_OUTPUT].setChannels(1);
		outputs[OUT_R_OUTPUT].setChannels(1);
		outputs[OUT_L_OUTPUT].setVoltage(outL);
		outputs[OUT_R_OUTPUT].setVoltage(outR);
	}

	void processBypass(const ProcessArgs& args) override {
		(void)args;
		bool inL = inputs[IN_L_INPUT].isConnected();
		bool inR = inputs[IN_R_INPUT].isConnected();
		int n = 1;
		if (inL && inputs[IN_L_INPUT].getChannels() > n) n = inputs[IN_L_INPUT].getChannels();
		if (inR && inputs[IN_R_INPUT].getChannels() > n) n = inputs[IN_R_INPUT].getChannels();
		if (n > 16) n = 16;
		outputs[OUT_L_OUTPUT].setChannels(n);
		outputs[OUT_R_OUTPUT].setChannels(n);
		for (int c = 0; c < n; c++) {
			float L = inL ? inputs[IN_L_INPUT].getVoltage(c) : 0.f;
			float R = inR ? inputs[IN_R_INPUT].getVoltage(c) : 0.f;
			if (inL && !inR) R = L;
			if (inR && !inL) L = R;
			outputs[OUT_L_OUTPUT].setVoltage(L, c);
			outputs[OUT_R_OUTPUT].setVoltage(R, c);
		}
	}

	void publishChain() {
		uint32_t bits = 0;
		for (int i = 0; i < 7; i++)
			bits |= (uint32_t)(order[i] & 7) << (3 * i);
		for (int i = 0; i < 7; i++)
			if (enabled[i]) bits |= 1u << (21 + i);
		chainBits.store(bits, std::memory_order_release);
	}

	void loadChain(int outOrder[7], int outEnabled[7]) const {
		uint32_t bits = chainBits.load(std::memory_order_acquire);
		for (int i = 0; i < 7; i++)
			outOrder[i] = (int)((bits >> (3 * i)) & 7);
		for (int i = 0; i < 7; i++)
			outEnabled[i] = (int)((bits >> (21 + i)) & 1);
	}

	// Fresh instance and Initialize: legend order, only Reverb enabled, REV tab selected.
	void setDefaultChain() {
		tab = 6;
		for (int i = 0; i < 7; i++) {
			order[i] = i;
			enabled[i] = (i == 6) ? 1 : 0;
		}
		publishChain();
	}

	void setChainOrder(const int src[7]) {
		for (int i = 0; i < 7; i++) order[i] = src[i];
		publishChain();
	}

	int indexOfEffect(int fx) const {
		for (int i = 0; i < 7; i++)
			if (order[i] == fx) return i;
		return -1;
	}

	void toggleSlot(int slot) {
		if (slot < 0 || slot > 6) return;
		int fx = order[slot];
		enabled[fx] = enabled[fx] ? 0 : 1;
		publishChain();
	}

	void toggleEffect(int fx) {
		if (fx < 0 || fx > 6) return;
		enabled[fx] = enabled[fx] ? 0 : 1;
		publishChain();
	}

	// Remove the effect at `from` and insert it at `to`, shifting the others. Publishes one snapshot.
	bool moveSlot(int from, int to) {
		if (from == to || from < 0 || to < 0 || from > 6 || to > 6) return false;
		int id = order[from];
		if (from < to) {
			for (int i = from; i < to; i++) order[i] = order[i + 1];
			order[to] = id;
		}
		else {
			for (int i = from; i > to; i--) order[i] = order[i - 1];
			order[to] = id;
		}
		publishChain();
		return true;
	}

	// Live drag. `slot` is where the pointer is (clamped to the end slots, including outside the display).
	// The dragged effect steps one slot at a time so every slot the pointer passes is applied, both directions.
	// Returns true if the order changed.
	bool dragEffectToSlot(int dragFx, int slot) {
		if (dragFx < 0 || dragFx > 6) return false;
		if (slot < 0) slot = 0;
		if (slot > 6) slot = 6;
		bool moved = false;
		for (int guard = 0; guard < 8; guard++) {
			int from = indexOfEffect(dragFx);
			if (from < 0 || from == slot) break;
			int step = from < slot ? from + 1 : from - 1;
			if (!moveSlot(from, step)) break;
			moved = true;
		}
		return moved;
	}

	void refreshCvPorts() {
		for (int i = 0; i < 3; i++) {
			int id = CV1_INPUT + i;
			if (!inputInfos[id]) continue;
			int p = cvAssign[i];
			if (p < 0 || p >= CV_ATTEN1 || !paramQuantities[p]) {
				inputInfos[id]->name = string::f("CV %d", i + 1);
				inputInfos[id]->description = "Unassigned";
			}
			else {
				std::string label = paramQuantities[p]->name;
				inputInfos[id]->name = string::f("CV %d: %s", i + 1, label.c_str());
				inputInfos[id]->description = label;
			}
		}
	}
};

static const KnobSpot kKnobs[] = {
	{XFXChainModule::COMP_INPUT, 0, 52.5f, 100, false},
	{XFXChainModule::COMP_THRESHOLD, 0, 122.5f, 100, false},
	{XFXChainModule::COMP_KNEE, 0, 192.5f, 100, false},
	{XFXChainModule::COMP_RATIO, 0, 262.5f, 100, false},
	{XFXChainModule::COMP_ATTACK, 0, 52.5f, 160, false},
	{XFXChainModule::COMP_RELEASE, 0, 122.5f, 160, false},
	{XFXChainModule::COMP_OUTPUT, 0, 192.5f, 160, false},
	{XFXChainModule::COMP_MIX, 0, 262.5f, 160, false},

	{XFXChainModule::EQ_LOW_FREQ, 1, 52.5f, 100, false},
	{XFXChainModule::EQ_MID_FREQ, 1, 122.5f, 100, false},
	{XFXChainModule::EQ_HIGH_FREQ, 1, 192.5f, 100, false},
	{XFXChainModule::EQ_MID_Q, 1, 262.5f, 100, false},
	{XFXChainModule::EQ_LOW_GAIN, 1, 52.5f, 160, false},
	{XFXChainModule::EQ_MID_GAIN, 1, 122.5f, 160, false},
	{XFXChainModule::EQ_HIGH_GAIN, 1, 192.5f, 160, false},
	{XFXChainModule::EQ_MIX, 1, 262.5f, 160, false},

	{XFXChainModule::CHORUS_DELAY, 2, 52.5f, 100, false},
	{XFXChainModule::CHORUS_RATE, 2, 122.5f, 100, false},
	{XFXChainModule::CHORUS_DEPTH, 2, 192.5f, 100, false},
	{XFXChainModule::CHORUS_FEEDBACK, 2, 262.5f, 100, false},
	{XFXChainModule::CHORUS_SPREAD, 2, 122.5f, 160, false},
	{XFXChainModule::CHORUS_MIX, 2, 192.5f, 160, false},

	{XFXChainModule::PHASER_STAGES, 3, 52.5f, 100, true},
	{XFXChainModule::PHASER_RATE, 3, 122.5f, 100, false},
	{XFXChainModule::PHASER_FREQ, 3, 192.5f, 100, false},
	{XFXChainModule::PHASER_FEEDBACK, 3, 262.5f, 100, false},
	{XFXChainModule::PHASER_SHAPE, 3, 52.5f, 160, true},
	{XFXChainModule::PHASER_OFFSET, 3, 122.5f, 160, false},
	{XFXChainModule::PHASER_SPREAD, 3, 192.5f, 160, false},
	{XFXChainModule::PHASER_MIX, 3, 262.5f, 160, false},

	{XFXChainModule::DIST_MODE1, 4, 52.5f, 100, true},
	{XFXChainModule::DIST_AMOUNT1, 4, 122.5f, 100, false},
	{XFXChainModule::DIST_TONE1, 4, 192.5f, 100, false},
	{XFXChainModule::DIST_BALANCE, 4, 262.5f, 100, false},
	{XFXChainModule::DIST_MODE2, 4, 52.5f, 160, true},
	{XFXChainModule::DIST_AMOUNT2, 4, 122.5f, 160, false},
	{XFXChainModule::DIST_TONE2, 4, 192.5f, 160, false},
	{XFXChainModule::DIST_MIX, 4, 262.5f, 160, false},

	{XFXChainModule::DEL_MODE, 5, 33.5f, 100, true},
	{XFXChainModule::DEL_LEFT, 5, 95.5f, 100, true},
	{XFXChainModule::DEL_RIGHT, 5, 157.5f, 100, true},
	{XFXChainModule::DEL_FEEDBACK, 5, 219.5f, 100, true},
	{XFXChainModule::DEL_MOD_AMT, 5, 281.5f, 100, true},
	{XFXChainModule::DEL_TONE, 5, 64.5f, 160, true},
	{XFXChainModule::DEL_WIDTH, 5, 126.5f, 160, true},
	{XFXChainModule::DEL_MOD_RATE, 5, 188.5f, 160, true},
	{XFXChainModule::DEL_MIX, 5, 250.5f, 160, true},

	{XFXChainModule::REV_MID, 6, 52.5f, 100, false},
	{XFXChainModule::REV_LOW, 6, 122.5f, 100, false},
	{XFXChainModule::REV_CROSS, 6, 192.5f, 100, false},
	{XFXChainModule::REV_DAMP, 6, 262.5f, 100, false},
	{XFXChainModule::REV_PRE, 6, 52.5f, 160, false},
	{XFXChainModule::REV_MOD_AMT, 6, 122.5f, 160, false},
	{XFXChainModule::REV_MOD_RATE, 6, 192.5f, 160, false},
	{XFXChainModule::REV_MIX, 6, 262.5f, 160, false},
};

static std::shared_ptr<window::Svg> loadResSvg(const std::string& filename) {
	// Svg::load is what Window::loadSvg calls. It does not need a Window, so the
	// module browser can build a preview before any extra UI state exists.
	return window::Svg::load(asset::plugin(pluginInstance, filename));
}

struct XFXChainKnob : SvgKnob {
	bool small;
	explicit XFXChainKnob(bool small_) : small(small_) {
		minAngle = -0.75 * M_PI;
		maxAngle = 0.75 * M_PI;
		if (small) {
			box.size = Vec(33.45, 33.45);
			setSvg(loadResSvg("res/XFXChainSmallKnob.svg"));
		}
		else {
			box.size = Vec(39.74, 39.74);
			setSvg(loadResSvg("res/XFXChainMediumKnob.svg"));
		}
	}
};

struct XFXChainTrimKnob : SvgKnob {
	XFXChainTrimKnob() {
		// Same travel as XFX Wave's Mod 1 trim. The SVG is 20 px, which is the on-screen size.
		minAngle = -0.75 * M_PI;
		maxAngle = 0.75 * M_PI;
		setSvg(loadResSvg("res/XFXChainTrimKnob.svg"));
	}
};

struct XFXChainPort : SvgPort {
	XFXChainPort() {
		setSvg(loadResSvg("res/XFXChainPort.svg"));
	}
};

struct XFXChainSwitch : SvgSwitch {
	XFXChainSwitch() {
		addFrame(loadResSvg("res/XFXChainSwitch0.svg"));
		addFrame(loadResSvg("res/XFXChainSwitch1.svg"));
		// The stock shadow hangs below the rocker and would meet the wordmark.
		shadow->box.size = Vec();
	}
};

struct TabButton : Widget {
	XFXChainModule* module;
	int index;
	ui::Tooltip* tooltip = NULL;
	void destroyTooltip() {
		if (!tooltip) return;
		if (APP && APP->scene)
			APP->scene->removeChild(tooltip);
		delete tooltip;
		tooltip = NULL;
	}
	~TabButton() { destroyTooltip(); }
	void onEnter(const event::Enter& e) override {
		Widget::onEnter(e);
		if (!settings::tooltips || !APP || !APP->scene) return;
		if (index < 0 || index > 6) return;
		destroyTooltip();
		tooltip = new ui::Tooltip;
		tooltip->text = kEffectNames[index];
		APP->scene->addChild(tooltip);
	}
	void onHover(const event::Hover& e) override {
		e.consume(this);
		if (tooltip && index >= 0 && index <= 6)
			tooltip->text = kEffectNames[index];
	}
	void onLeave(const event::Leave& e) override {
		Widget::onLeave(e);
		destroyTooltip();
	}
	void onButton(const event::Button& e) override {
		if (e.button == GLFW_MOUSE_BUTTON_LEFT && e.action == GLFW_PRESS && module) {
			module->tab = index;
			e.consume(this);
		}
	}
};

struct ChainReorderAction : history::ModuleAction {
	int oldOrder[7];
	int newOrder[7];
	ChainReorderAction() { name = "reorder chain"; }
	void apply(const int src[7]) {
		if (!APP || !APP->engine) return;
		Module* m = APP->engine->getModule(moduleId);
		XFXChainModule* mod = dynamic_cast<XFXChainModule*>(m);
		if (!mod) return;
		mod->setChainOrder(src);
	}
	void undo() override { apply(oldOrder); }
	void redo() override { apply(newOrder); }
};

struct ChainDisplay : Widget {
	XFXChainModule* module = NULL;
	int dragFx = -1;
	bool moved = false;
	Vec pressPos;
	int undoOrder[7] = {};

	void draw(const DrawArgs& args) override {
		// Browser preview has no module. Match a fresh instance: legend order, only REV enabled.
		int order[7] = {0, 1, 2, 3, 4, 5, 6};
		int enabled[7] = {0, 0, 0, 0, 0, 0, 1};
		if (module) {
			for (int i = 0; i < 7; i++) {
				order[i] = module->order[i];
				enabled[i] = module->enabled[i];
			}
		}
		std::shared_ptr<Font> font;
		if (APP && APP->window)
			font = APP->window->loadFont(asset::plugin(pluginInstance, "res/Segment14.ttf"));
		nvgFontSize(args.vg, kChainFontPx);
		if (font) nvgFontFaceId(args.vg, font->handle);
		nvgTextAlign(args.vg, NVG_ALIGN_CENTER | NVG_ALIGN_MIDDLE);
		const float gap = kChainGap;
		const float pad = kChainPad;
		float slotW = (box.size.x - 6.f * gap) / 7.f;
		float slotH = box.size.y - 2.f * pad;
		float radius = slotH * kChainRadius;
		for (int i = 0; i < 7; i++) {
			int fx = order[i];
			bool on = enabled[fx] != 0;
			float x = i * (slotW + gap);
			// Bypassed stays grey, bright enough to read. Enabled gold is a step lighter than the panel gold.
			NVGcolor col = on ? nvgRGB(0xff, 0xce, 0x3a) : nvgRGB(0xc6, 0xc6, 0xc6);
			nvgBeginPath(args.vg);
			nvgRoundedRect(args.vg, x, pad, slotW, slotH, radius);
			nvgStrokeColor(args.vg, col);
			nvgStrokeWidth(args.vg, (moved && fx == dragFx) ? 1.75f : 1.f);
			nvgStroke(args.vg);
			nvgFillColor(args.vg, col);
			nvgText(args.vg, x + slotW * 0.5f, box.size.y * 0.5f + 0.5f, kLcdNames[fx], NULL);
		}
	}
	int slotAt(float x) {
		// Same pitch the pills are drawn with: slot, then a gap, seven times, no trailing gap.
		float slotW = (box.size.x - 6.f * kChainGap) / 7.f;
		float pitch = slotW + kChainGap;
		if (!(pitch > 0.f)) return 0;
		if (x < 0.f) return 0;
		int s = (int)(x / pitch);
		if (s < 0) s = 0;
		if (s > 6) s = 6;
		float into = x - (float)s * pitch;
		if (into > slotW && s < 6 && into - slotW >= kChainGap * 0.5f)
			s++;
		return s;
	}
	ui::Tooltip* tooltip = NULL;
	std::string tipFor(float x) {
		int slot = slotAt(x);
		int fx = slot;
		if (module && module->order[slot] >= 0 && module->order[slot] < 7)
			fx = module->order[slot];
		return string::f("%s: click to bypass, drag to reorder", kEffectNames[fx]);
	}
	void destroyTooltip() {
		if (!tooltip) return;
		if (APP && APP->scene)
			APP->scene->removeChild(tooltip);
		delete tooltip;
		tooltip = NULL;
	}
	void onHover(const event::Hover& e) override {
		e.consume(this);
		if (tooltip)
			tooltip->text = tipFor(e.pos.x);
	}
	void onEnter(const event::Enter& e) override {
		Widget::onEnter(e);
		if (!settings::tooltips || !APP || !APP->scene) return;
		destroyTooltip();
		tooltip = new ui::Tooltip;
		tooltip->text = tipFor(0.f);
		APP->scene->addChild(tooltip);
	}
	void onLeave(const event::Leave& e) override {
		Widget::onLeave(e);
		destroyTooltip();
	}
	~ChainDisplay() { destroyTooltip(); }
	void followPointer() {
		if (!module || dragFx < 0 || !APP || !APP->scene) return;
		// mousePos is in root pixels. getAbsoluteOffset includes zoom, so divide it back out.
		float zoom = getAbsoluteZoom();
		if (!(zoom > 1e-6f)) zoom = 1.f;
		Vec local = APP->scene->getMousePos().minus(getAbsoluteOffset(Vec(0, 0))).div(zoom);
		Vec d = local.minus(pressPos);
		if (d.x * d.x + d.y * d.y < kChainDragPx * kChainDragPx) return;
		if (module->dragEffectToSlot(dragFx, slotAt(local.x)))
			moved = true;
	}
	void onButton(const event::Button& e) override {
		if (!module) return;
		if (e.button == GLFW_MOUSE_BUTTON_LEFT && e.action == GLFW_PRESS) {
			int slot = slotAt(e.pos.x);
			dragFx = module->order[slot];
			moved = false;
			pressPos = e.pos;
			for (int i = 0; i < 7; i++) undoOrder[i] = module->order[i];
			e.consume(this);
		}
	}
	void onDragMove(const event::DragMove& e) override {
		followPointer();
	}
	void onDragEnd(const event::DragEnd& e) override {
		if (!module || dragFx < 0) {
			dragFx = -1;
			return;
		}
		followPointer();
		if (!moved) {
			module->toggleEffect(dragFx);
		}
		else if (APP && APP->history && module->id >= 0) {
			bool changed = !chainSameInts(undoOrder, module->order, 7);
			if (changed) {
				ChainReorderAction* action = new ChainReorderAction;
				action->moduleId = module->id;
				for (int i = 0; i < 7; i++) {
					action->oldOrder[i] = undoOrder[i];
					action->newOrder[i] = module->order[i];
				}
				APP->history->push(action);
			}
		}
		dragFx = -1;
		moved = false;
	}
};

struct XFXChainWidget : ModuleWidget {
	XFXChainModule* mod = NULL;
	Widget* knobs[64];
	int knobTab[64];
	int knobCount = 0;
	int shown = -1;
	std::shared_ptr<window::Svg> panels[7];

	explicit XFXChainWidget(XFXChainModule* module) {
		setModule(module);
		mod = module;
		for (int i = 0; i < 7; i++)
			panels[i] = loadResSvg(string::f("res/XFXChainPanel%d.svg", i));
		// Fresh instance and the browser preview open on REV. A saved patch's tab is already on the module.
		int initialTab = module ? module->tab : 6;
		setPanel(panels[initialTab]);
		shown = initialTab;
		box.size = Vec(315, 380);

		addChild(createWidget<ScrewSilver>(Vec(RACK_GRID_WIDTH, 0)));
		addChild(createWidget<ScrewSilver>(Vec(box.size.x - 2 * RACK_GRID_WIDTH, 0)));
		addChild(createWidget<ScrewSilver>(Vec(RACK_GRID_WIDTH, RACK_GRID_HEIGHT - RACK_GRID_WIDTH)));
		addChild(createWidget<ScrewSilver>(Vec(box.size.x - 2 * RACK_GRID_WIDTH, RACK_GRID_HEIGHT - RACK_GRID_WIDTH)));

		for (int i = 0; i < 7; i++) {
			TabButton* b = new TabButton();
			b->module = module;
			b->index = i;
			b->box.pos = Vec(kTabX[i], 52);
			b->box.size = Vec(kTabW[i], 17);
			addChild(b);
		}

		for (const KnobSpot& s : kKnobs) {
			XFXChainKnob* k = new XFXChainKnob(s.small);
			float w = s.small ? 33.45f : 39.74f;
			k->box.pos = Vec(s.cx - w / 2.f, s.cy - w / 2.f);
			k->module = module;
			k->paramId = s.param;
			k->initParamQuantity();
			addParam(k);
			knobs[knobCount] = k;
			knobTab[knobCount] = s.tab;
			knobCount++;
		}

		// createInputCentered / createOutputCentered set type and portId. addOutput
		// asserts type == OUTPUT even when module is null (the module browser).
		auto addIn = [&](float cx, float cy, int id) {
			addInput(createInputCentered<XFXChainPort>(Vec(cx, cy), module, id));
		};
		auto addOut = [&](float cx, float cy, int id) {
			addOutput(createOutputCentered<XFXChainPort>(Vec(cx, cy), module, id));
		};
		addIn(46.46f, 273, XFXChainModule::SIDE_INPUT);
		addIn(81.89f, 273, XFXChainModule::SYNC_INPUT);
		addIn(117.32f, 273, XFXChainModule::CV1_INPUT);
		addIn(179.54f, 273, XFXChainModule::CV2_INPUT);
		addIn(241.75f, 273, XFXChainModule::CV3_INPUT);
		addParam(createParamCentered<XFXChainTrimKnob>(Vec(146.32f, 273), module, XFXChainModule::CV_ATTEN1));
		addParam(createParamCentered<XFXChainTrimKnob>(Vec(208.54f, 273), module, XFXChainModule::CV_ATTEN2));
		addParam(createParamCentered<XFXChainTrimKnob>(Vec(270.75f, 273), module, XFXChainModule::CV_ATTEN3));
		addIn(47.5f, 322, XFXChainModule::IN_L_INPUT);
		addIn(92.5f, 322, XFXChainModule::IN_R_INPUT);
		addOut(222.5f, 322, XFXChainModule::OUT_L_OUTPUT);
		addOut(267.5f, 322, XFXChainModule::OUT_R_OUTPUT);
		addParam(createParamCentered<XFXChainSwitch>(Vec(157.5f, 323.12f), module, XFXChainModule::ENABLE_PARAM));

		ChainDisplay* chain = new ChainDisplay();
		chain->module = module;
		chain->box.pos = Vec(kChainBoxX, kChainBoxY);
		chain->box.size = Vec(kChainBoxW, kChainBoxH);
		addChild(chain);

		for (int i = 0; i < knobCount; i++)
			knobs[i]->visible = knobTab[i] == initialTab;
	}

	void applyTab(int tab) {
		if (tab == shown) return;
		shown = tab;
		if (mod) mod->shownTab = tab;
		if (panels[tab]) setPanel(panels[tab]);
		for (int i = 0; i < knobCount; i++)
			knobs[i]->visible = knobTab[i] == tab;
	}

	void step() override {
		ModuleWidget::step();
		if (mod) mod->refreshCvPorts();
		applyTab(mod ? mod->tab : 6);
	}

	void appendContextMenu(Menu* menu) override {
		XFXChainModule* m = dynamic_cast<XFXChainModule*>(module);
		if (!m) return;
		menu->addChild(new MenuSeparator);
		menu->addChild(createSubmenuItem("Distortion oversampling",
			m->oversample == 0 ? "Low (1x)" : m->oversample == 1 ? "Medium (2x)" : "High (4x)",
			[=](Menu* sub) {
				sub->addChild(createMenuItem("Low (1x)", m->oversample == 0 ? "✓" : "", [=]() { m->oversample = 0; }));
				sub->addChild(createMenuItem("Medium (2x)", m->oversample == 1 ? "✓" : "", [=]() { m->oversample = 1; }));
				sub->addChild(createMenuItem("High (4x)", m->oversample == 2 ? "✓" : "", [=]() { m->oversample = 2; }));
			}));
		static const struct { int first; int count; const char* name; } groups[] = {
			{XFXChainModule::COMP_INPUT, 8, "Compressor"},
			{XFXChainModule::EQ_LOW_FREQ, 8, "EQ"},
			{XFXChainModule::CHORUS_DELAY, 6, "Chorus"},
			{XFXChainModule::PHASER_STAGES, 8, "Phaser"},
			{XFXChainModule::DIST_MODE1, 8, "Distortion"},
			{XFXChainModule::DEL_MODE, 9, "Delay"},
			{XFXChainModule::REV_MID, 8, "Reverb"},
		};
		for (int cv = 0; cv < 3; cv++) {
			menu->addChild(createSubmenuItem(string::f("CV %d assign", cv + 1),
				m->cvAssign[cv] < 0 ? "Off" : m->paramQuantities[m->cvAssign[cv]]->name,
				[=](Menu* sub) {
					sub->addChild(createMenuItem("Off", m->cvAssign[cv] < 0 ? "✓" : "", [=]() {
						m->cvAssign[cv] = -1;
						m->refreshCvPorts();
					}));
					for (int gi = 0; gi < 7; gi++) {
						int first = groups[gi].first;
						int count = groups[gi].count;
						std::string groupName = groups[gi].name;
						sub->addChild(createSubmenuItem(groupName, "", [=](Menu* fxMenu) {
							for (int n = 0; n < count; n++) {
								int p = first + n;
								std::string mark = m->cvAssign[cv] == p ? "✓" : "";
								std::string label = m->paramQuantities[p]->name;
								fxMenu->addChild(createMenuItem(label, mark, [=]() {
									m->cvAssign[cv] = p;
									m->refreshCvPorts();
								}));
							}
						}));
					}
				}));
		}
	}
};

Model* modelXFXChain = createModel<XFXChainModule, XFXChainWidget>("Chain");

// Harness only. The plugin build leaves this unset so GCC 16 never compiles chainCheckChain.
#ifdef CHAIN_SELF_TEST

static int chainWidgetFail(bool ok, const char* msg) {
	if (ok) return 0;
	std::fprintf(stderr, "FAIL widget: %s\n", msg);
	return 1;
}

static int chainCheckOneWidget(XFXChainWidget* w, bool preview) {
	int fails = 0;
	fails += chainWidgetFail(w->getModule() == w->mod, "module pointer");
	fails += chainWidgetFail(preview == (w->getModule() == nullptr), preview ? "preview has no module" : "live widget has a module");
	auto outputs = w->getOutputs();
	auto inputs = w->getInputs();
	fails += chainWidgetFail(outputs.size() == 2, "two outputs");
	fails += chainWidgetFail(inputs.size() == (size_t)XFXChainModule::NUM_INPUTS, "input count");
	bool seenOut[2] = {};
	for (PortWidget* p : outputs) {
		fails += chainWidgetFail(p->type == engine::Port::OUTPUT, "output type");
		fails += chainWidgetFail(p->portId >= 0 && p->portId < XFXChainModule::NUM_OUTPUTS, "output id range");
		if (p->portId >= 0 && p->portId < 2) {
			fails += chainWidgetFail(!seenOut[p->portId], "duplicate output id");
			seenOut[p->portId] = true;
		}
	}
	bool seenIn[16] = {};
	for (PortWidget* p : inputs) {
		fails += chainWidgetFail(p->type == engine::Port::INPUT, "input type");
		fails += chainWidgetFail(p->portId >= 0 && p->portId < XFXChainModule::NUM_INPUTS, "input id range");
		if (p->portId >= 0 && p->portId < 16) {
			fails += chainWidgetFail(!seenIn[p->portId], "duplicate input id");
			seenIn[p->portId] = true;
		}
	}
	// SvgPanel::step reads APP->window, which the module browser has and this
	// harness does not. Construction is what the browser aborts in.
	fails += chainWidgetFail(std::fabs(w->box.size.x - 315.f) < 0.5f, "21 HP width");
	fails += chainWidgetFail(std::fabs(w->box.size.y - 380.f) < 0.5f, "panel height");
	fails += chainWidgetFail(w->shown == 6, "REV tab shown");
	int visible = 0;
	int visibleRev = 0;
	for (int i = 0; i < w->knobCount; i++) {
		if (!w->knobs[i]->visible) continue;
		visible++;
		if (w->knobTab[i] == 6) visibleRev++;
	}
	fails += chainWidgetFail(visible == 8 && visibleRev == 8, "REV tab knobs visible");
	if (!preview && w->mod) {
		fails += chainWidgetFail(w->mod->tab == 6, "init tab is REV");
		for (int i = 0; i < 7; i++) {
			fails += chainWidgetFail(w->mod->order[i] == i, "legend chain order");
			fails += chainWidgetFail(w->mod->enabled[i] == (i == 6 ? 1 : 0), "only REV enabled");
		}
	}
	return fails;
}

static bool chainOrderIs(XFXChainModule* m, const int expect[7]) {
	if (!chainSameInts(m->order, expect, 7)) return false;
	int live[7], en[7];
	m->loadChain(live, en);
	if (!chainSameInts(live, expect, 7)) return false;
	if (!chainSameInts(en, m->enabled, 7)) return false;
	bool seen[7] = {};
	for (int i = 0; i < 7; i++) {
		if (expect[i] < 0 || expect[i] > 6 || seen[expect[i]]) return false;
		seen[expect[i]] = true;
	}
	return true;
}

// Live reorder: the dragged effect steps through every slot the pointer enters, both directions.
int chainCheckChain() {
	int fails = 0;
	XFXChainModule* m = new XFXChainModule;
	const int legend[7] = {0, 1, 2, 3, 4, 5, 6};
	fails += chainWidgetFail(chainOrderIs(m, legend), "default order");
	fails += chainWidgetFail(m->tab == 6 && m->enabled[6] == 1 && m->enabled[0] == 0, "default only REV");

	// Drag COMP (effect 0) one slot at a time to the right, then back left.
	fails += chainWidgetFail(m->dragEffectToSlot(0, 1), "step to slot 1");
	const int s1[7] = {1, 0, 2, 3, 4, 5, 6};
	fails += chainWidgetFail(chainOrderIs(m, s1), "order after slot 1");
	fails += chainWidgetFail(m->dragEffectToSlot(0, 2), "step to slot 2");
	const int s2[7] = {1, 2, 0, 3, 4, 5, 6};
	fails += chainWidgetFail(chainOrderIs(m, s2), "order after slot 2");
	fails += chainWidgetFail(m->dragEffectToSlot(0, 3), "step to slot 3");
	const int s3[7] = {1, 2, 3, 0, 4, 5, 6};
	fails += chainWidgetFail(chainOrderIs(m, s3), "order after slot 3");
	fails += chainWidgetFail(m->dragEffectToSlot(0, 1), "step back to slot 1");
	fails += chainWidgetFail(chainOrderIs(m, s1), "order after reversing to slot 1");

	// A jump still walks the slots in between, and matches stepping one at a time.
	fails += chainWidgetFail(m->dragEffectToSlot(0, 4), "jump to slot 4");
	const int s4[7] = {1, 2, 3, 4, 0, 5, 6};
	fails += chainWidgetFail(chainOrderIs(m, s4), "order after jump to slot 4");
	m->setChainOrder(s1);
	m->dragEffectToSlot(0, 2);
	m->dragEffectToSlot(0, 3);
	m->dragEffectToSlot(0, 4);
	fails += chainWidgetFail(chainOrderIs(m, s4), "stepped path matches jump");

	// Outside the display clamps to the end slots.
	fails += chainWidgetFail(m->dragEffectToSlot(0, 99), "clamp to last slot");
	const int s6[7] = {1, 2, 3, 4, 5, 6, 0};
	fails += chainWidgetFail(chainOrderIs(m, s6), "order at last slot");
	fails += chainWidgetFail(m->dragEffectToSlot(0, -5), "clamp to first slot");
	fails += chainWidgetFail(chainOrderIs(m, legend), "order back at legend");
	fails += chainWidgetFail(!m->dragEffectToSlot(0, 0), "same slot is not a move");

	// Bypass toggle does not reorder. DSP reads the published snapshot.
	int before = m->enabled[0];
	m->toggleEffect(0);
	fails += chainWidgetFail(m->enabled[0] != before, "toggle bypass");
	fails += chainWidgetFail(chainOrderIs(m, legend), "toggle keeps order");
	m->applyChain();
	fails += chainWidgetFail(m->props.fx_comp_slot == 0, "dsp comp slot");
	fails += chainWidgetFail(m->props.fx_comp_enable == m->enabled[0], "dsp comp enable");
	fails += chainWidgetFail(m->props.fx_reverb_slot == 6 && m->props.fx_reverb_enable == 1, "dsp reverb still on");
	m->dragEffectToSlot(0, 3);
	m->applyChain();
	fails += chainWidgetFail(m->props.fx_comp_slot == 3, "dsp follows live reorder");
	fails += chainWidgetFail(m->props.fx_eq_slot == 0, "dsp eq shifted");

	int snapped[7];
	for (int i = 0; i < 7; i++) snapped[i] = m->order[i];
	m->dragEffectToSlot(6, 0);
	m->setChainOrder(snapped);
	fails += chainWidgetFail(chainOrderIs(m, snapped), "undo restores the pre-drag order");

	// Initialize restores the fresh-module chain. A saved alpha patch still loads.
	m->tab = 1;
	m->enabled[0] = 1;
	m->onReset({});
	fails += chainWidgetFail(m->tab == 6, "reset tab is REV");
	fails += chainWidgetFail(chainOrderIs(m, legend), "reset order");
	for (int i = 0; i < 7; i++)
		fails += chainWidgetFail(m->enabled[i] == (i == 6 ? 1 : 0), "reset only REV");

	json_t* root = json_object();
	json_object_set_new(root, "tab", json_integer(2));
	json_t* oj = json_array();
	json_t* ej = json_array();
	const int saved[7] = {6, 5, 4, 3, 2, 1, 0};
	for (int i = 0; i < 7; i++) {
		json_array_append_new(oj, json_integer(saved[i]));
		json_array_append_new(ej, json_integer(1));
	}
	json_object_set_new(root, "order", oj);
	json_object_set_new(root, "enabled", ej);
	m->dataFromJson(root);
	json_decref(root);
	fails += chainWidgetFail(m->tab == 2, "saved tab loads");
	fails += chainWidgetFail(chainOrderIs(m, saved), "saved order loads");
	bool allOn = true;
	for (int i = 0; i < 7; i++) if (!m->enabled[i]) allOn = false;
	fails += chainWidgetFail(allOn, "saved enables load");

	m->cvAssign[0] = XFXChainModule::REV_MIX;
	m->refreshCvPorts();
	fails += chainWidgetFail(m->inputInfos[XFXChainModule::CV1_INPUT]->description == "Reverb - Mix", "cv port description");
	fails += chainWidgetFail(m->paramQuantities[XFXChainModule::COMP_MIX]->name == "Compressor - Mix", "mix names are prefixed");
	fails += chainWidgetFail(m->paramQuantities[XFXChainModule::REV_MIX]->name == "Reverb - Mix", "reverb mix name");

	delete m;
	if (!fails) std::printf("chain reorder ok\n");
	return fails;
}

static int chainExpectStr(const std::string& got, const char* expect, const char* msg) {
	if (got == expect) return 0;
	std::fprintf(stderr, "FAIL %s: got \"%s\" expected \"%s\"\n", msg, got.c_str(), expect);
	return 1;
}

// Rack's tooltip is "Name: <value><unit>". The value the user reads is the suffix.
static int chainExpectEnding(const std::string& got, const char* suffix, const char* msg) {
	std::string tail = suffix;
	if (got.size() >= tail.size() && got.compare(got.size() - tail.size(), tail.size(), tail) == 0)
		return 0;
	std::fprintf(stderr, "FAIL %s: got \"%s\" expected to end with \"%s\"\n", msg, got.c_str(), suffix);
	return 1;
}

static bool chainNear(const std::string& s, float expect) {
	char* end = NULL;
	float v = std::strtof(s.c_str(), &end);
	return end != s.c_str() && std::fabs(v - expect) < 0.05f;
}

// Synced divisions read as "3/8 div". Free delay times stay in ms and free rates stay in Hz.
int chainCheckSyncDisplay() {
	int fails = 0;
	// ParamQuantity::setValue writes through the engine. A stand-in is enough for the text field.
	Context* previous = contextGet();
	Context ctx;
	unsigned char engineInternal[0x200] = {};
	struct EngineHead { void* internal; };
	EngineHead engineHead;
	engineHead.internal = engineInternal;
	ctx.engine = reinterpret_cast<engine::Engine*>(&engineHead);
	contextSet(&ctx);

	XFXChainModule* m = new XFXChainModule;
	auto* left = (XFXChainModule::ChainQuantity*)m->paramQuantities[XFXChainModule::DEL_LEFT];
	auto* right = (XFXChainModule::ChainQuantity*)m->paramQuantities[XFXChainModule::DEL_RIGHT];
	auto* dRate = (XFXChainModule::ChainQuantity*)m->paramQuantities[XFXChainModule::DEL_MOD_RATE];
	auto* rRate = (XFXChainModule::ChainQuantity*)m->paramQuantities[XFXChainModule::REV_MOD_RATE];
	auto* phaser = (XFXChainModule::ChainQuantity*)m->paramQuantities[XFXChainModule::PHASER_RATE];
	auto* chorus = (XFXChainModule::ChainQuantity*)m->paramQuantities[XFXChainModule::CHORUS_RATE];

	left->setDisplayValueString("250");
	fails += chainExpectStr(left->getUnit(), " ms", "free left unit");
	fails += chainWidgetFail(chainNear(left->getDisplayValueString(), 250.f), "free left reads back in ms");
	fails += chainWidgetFail(left->getString().find("div") == std::string::npos, "free left has no div");
	fails += chainExpectEnding(left->getString(), "250 ms", "free left full string");

	right->setDisplayValueString("80");
	fails += chainExpectStr(right->getUnit(), " ms", "free right unit");
	fails += chainWidgetFail(chainNear(right->getDisplayValueString(), 80.f), "free right reads back in ms");

	dRate->setDisplayValueString("4");
	fails += chainExpectStr(dRate->getUnit(), " Hz", "free delay rate unit");
	fails += chainWidgetFail(chainNear(dRate->getDisplayValueString(), 4.f), "free delay rate reads back in Hz");

	rRate->setDisplayValueString("1.5");
	fails += chainExpectStr(rRate->getUnit(), " Hz", "free reverb rate unit");
	fails += chainWidgetFail(chainNear(rRate->getDisplayValueString(), 1.5f), "free reverb rate reads back in Hz");

	chorus->setDisplayValueString("2");
	fails += chainExpectStr(chorus->getUnit(), " Hz", "chorus rate stays in Hz");

	phaser->setDisplayValueString("0.5");
	fails += chainExpectStr(phaser->getUnit(), " Hz", "free phaser unit");
	fails += chainWidgetFail(chainNear(phaser->getDisplayValueString(), 0.5f), "free phaser reads back in Hz");
	fails += chainWidgetFail(phaser->getString().find("div") == std::string::npos, "free phaser has no div");
	fails += chainExpectEnding(phaser->getString(), "0.5 Hz", "free phaser full string");
	phaser->setDisplayValueString("2");
	fails += chainWidgetFail(chainNear(phaser->getDisplayValueString(), 2.f), "typing a free phaser rate");

	m->inputs[XFXChainModule::SYNC_INPUT].channels = 1;

	left->setDisplayValueString("3/8");
	fails += chainExpectStr(left->getDisplayValueString(), "3/8", "synced left division");
	fails += chainExpectStr(left->getUnit(), " div", "synced left unit");
	fails += chainExpectEnding(left->getString(), "3/8 div", "synced left full string");
	left->setDisplayValueString("1/8T div");
	fails += chainExpectEnding(left->getString(), "1/8T div", "synced left typed with unit");
	fails += chainWidgetFail(left->getString().find("ms") == std::string::npos, "synced left has no ms");

	right->setDisplayValueString("1/4");
	fails += chainExpectEnding(right->getString(), "1/4 div", "synced right full string");

	dRate->setDisplayValueString("3/16");
	fails += chainExpectEnding(dRate->getString(), "3/16 div", "synced delay rate");
	fails += chainWidgetFail(dRate->getString().find("Hz") == std::string::npos, "synced delay rate has no Hz");

	rRate->setDisplayValueString("1/8");
	fails += chainExpectEnding(rRate->getString(), "1/8 div", "synced reverb rate");

	fails += chainExpectStr(chorus->getUnit(), " div", "chorus rate follows sync");
	fails += chainExpectEnding(chorus->getString(), "1/8 div", "chorus rate division");

	phaser->setDisplayValueString("1/8");
	fails += chainExpectStr(phaser->getDisplayValueString(), "1/8", "synced phaser division");
	fails += chainExpectStr(phaser->getUnit(), " div", "synced phaser unit");
	fails += chainExpectEnding(phaser->getString(), "1/8 div", "synced phaser full string");
	phaser->setDisplayValueString("1/8T div");
	fails += chainExpectEnding(phaser->getString(), "1/8T div", "synced phaser typed with unit");
	phaser->setDisplayValueString("4/4");
	fails += chainExpectEnding(phaser->getString(), "4/4 div", "synced phaser 4/4");

	m->inputs[XFXChainModule::SYNC_INPUT].channels = 0;
	phaser->setDisplayValueString("0.25");
	fails += chainExpectStr(phaser->getUnit(), " Hz", "phaser returns to Hz");
	fails += chainWidgetFail(chainNear(phaser->getDisplayValueString(), 0.25f), "typing Hz after phaser sync");

	// An alpha patch stored the division index. Index 7 (4/4) becomes 0.5 Hz, its rate at 120 BPM.
	m->params[XFXChainModule::PHASER_RATE].setValue(7.f);
	json_t* legacy = json_object();
	m->dataFromJson(legacy);
	json_decref(legacy);
	fails += chainWidgetFail(chainNear(phaser->getDisplayValueString(), 0.5f), "legacy 4/4 index maps to 0.5 Hz");
	m->params[XFXChainModule::PHASER_RATE].setValue(0.2f);
	json_t* current = json_object();
	json_object_set_new(current, "phaserRateHz", json_true());
	m->dataFromJson(current);
	json_decref(current);
	fails += chainWidgetFail(std::fabs(m->params[XFXChainModule::PHASER_RATE].getValue() - 0.2f) < 0.001f, "new phaser rate is not remapped");

	m->inputs[XFXChainModule::SYNC_INPUT].channels = 0;
	left->setDisplayValueString("120");
	fails += chainExpectStr(left->getUnit(), " ms", "unsynced left unit");
	fails += chainWidgetFail(chainNear(left->getDisplayValueString(), 120.f), "typing ms after sync");
	dRate->setDisplayValueString("5");
	fails += chainExpectStr(dRate->getUnit(), " Hz", "unsynced delay rate unit");
	fails += chainWidgetFail(chainNear(dRate->getDisplayValueString(), 5.f), "typing Hz after sync");

	for (int i = 0; i < 3; i++) {
		float v = m->params[XFXChainModule::CV_ATTEN1 + i].getValue();
		fails += chainWidgetFail(std::fabs(v) < 1e-5f, "new cv trim is centered");
		fails += chainWidgetFail(std::fabs(m->paramQuantities[XFXChainModule::CV_ATTEN1 + i]->getDisplayValue()) < 0.05f, "new cv trim displays 0%");
	}
	// A saved +100% trim is the raw value 1. Loading must not rewrite it.
	m->params[XFXChainModule::CV_ATTEN1].setValue(1.f);
	json_t* keepTrim = json_object();
	json_object_set_new(keepTrim, "phaserRateHz", json_true());
	m->dataFromJson(keepTrim);
	json_decref(keepTrim);
	fails += chainWidgetFail(std::fabs(m->params[XFXChainModule::CV_ATTEN1].getValue() - 1.f) < 1e-5f, "saved cv trim stays +100%");
	m->onReset({});
	fails += chainWidgetFail(std::fabs(m->params[XFXChainModule::CV_ATTEN1].getValue()) < 1e-5f, "initialize centers cv trim");

	ctx.engine = NULL;
	contextSet(previous);
	delete m;
	if (!fails) std::printf("sync display ok\n");
	return fails;
}

// CV on phaser rate, and on delay/reverb mod rate while synced, offsets the 0–1 knob then quantizes or maps to Hz.
int chainCheckRateCv() {
	int fails = 0;
	XFXChainModule* m = new XFXChainModule;
	m->params[XFXChainModule::CV_ATTEN1].setValue(1.f);
	m->inputs[XFXChainModule::CV1_INPUT].channels = 1;
	m->inputs[XFXChainModule::CV1_INPUT].setVoltage(5.f); // +0.5 at full trim

	m->cvAssign[0] = XFXChainModule::PHASER_RATE;
	m->params[XFXChainModule::PHASER_RATE].setValue(0.f);
	m->pullParams();
	fails += chainWidgetFail(m->props.fx_phaser_free == 1, "phaser free while unsynced");
	float expectHz = 0.01f * std::pow(10.f, 3.f * 0.5f);
	fails += chainWidgetFail(std::fabs(m->props.fx_phaser_rate_hz - expectHz) < 1e-4f, "phaser free CV offsets the log curve");
	m->params[XFXChainModule::PHASER_RATE].setValue(1.f);
	m->pullParams();
	fails += chainWidgetFail(std::fabs(m->props.fx_phaser_rate_hz - 10.f) < 1e-4f, "phaser free CV clamps at 10 Hz");
	m->params[XFXChainModule::CV_ATTEN1].setValue(-1.f);
	m->params[XFXChainModule::PHASER_RATE].setValue(0.2f);
	m->pullParams();
	fails += chainWidgetFail(std::fabs(m->props.fx_phaser_rate_hz - 0.01f) < 1e-4f, "phaser free CV clamps at 0.01 Hz");

	m->params[XFXChainModule::CV_ATTEN1].setValue(1.f);
	m->params[XFXChainModule::PHASER_RATE].setValue(0.f);
	m->inputs[XFXChainModule::SYNC_INPUT].channels = 1;
	m->pullParams();
	fails += chainWidgetFail(m->props.fx_phaser_free == 0, "phaser synced");
	fails += chainWidgetFail(m->props.fx_phaser_rate == (int)std::round(0.5f * 21.f), "phaser synced CV quantizes");
	m->inputs[XFXChainModule::CV1_INPUT].channels = 0;
	m->pullParams();
	fails += chainWidgetFail(m->props.fx_phaser_rate == 0, "phaser synced knob alone");

	m->cvAssign[0] = XFXChainModule::DEL_MOD_RATE;
	m->inputs[XFXChainModule::CV1_INPUT].channels = 1;
	m->params[XFXChainModule::DEL_MOD_RATE].setValue(0.f);
	m->pullParams();
	fails += chainWidgetFail(m->props.fx_delay_mod_rate_div == 7, "delay mod rate synced CV quantizes");
	m->inputs[XFXChainModule::SYNC_INPUT].channels = 0;
	m->pullParams();
	fails += chainWidgetFail(std::fabs(m->props.fx_delay_mod_rate_with_mod - 0.5f) < 1e-4f, "delay mod rate free CV offsets");

	m->cvAssign[0] = XFXChainModule::REV_MOD_RATE;
	m->inputs[XFXChainModule::SYNC_INPUT].channels = 1;
	m->params[XFXChainModule::REV_MOD_RATE].setValue(0.f);
	m->pullParams();
	fails += chainWidgetFail(m->props.fx_reverb_mod_rate_div == 7, "reverb mod rate synced CV quantizes");
	m->inputs[XFXChainModule::CV1_INPUT].channels = 0;
	m->pullParams();
	fails += chainWidgetFail(m->props.fx_reverb_mod_rate_div == 0, "reverb mod rate synced knob alone");

	delete m;
	if (!fails) std::printf("rate cv ok\n");
	return fails;
}

// Stepped params store a step index. ±5 V at full trim must cross more than one step.
int chainCheckSteppedCv() {
	int fails = 0;
	XFXChainModule* m = new XFXChainModule;
	m->params[XFXChainModule::PHASER_STAGES].setValue(3.f);
	m->cvAssign[0] = XFXChainModule::PHASER_STAGES;
	m->params[XFXChainModule::CV_ATTEN1].setValue(1.f);
	m->inputs[XFXChainModule::CV1_INPUT].channels = 1;
	m->inputs[XFXChainModule::CV1_INPUT].setVoltage(5.f);
	m->pullParams();
	int up = m->props.fx_phaser_num_stages;
	fails += chainWidgetFail(up > 4, "plus 5 V moves Phaser Stages by more than one step");

	m->params[XFXChainModule::PHASER_STAGES].setValue(3.f);
	m->inputs[XFXChainModule::CV1_INPUT].setVoltage(-5.f);
	m->pullParams();
	int down = m->props.fx_phaser_num_stages;
	fails += chainWidgetFail(down < 3, "minus 5 V moves Phaser Stages down");

	delete m;
	if (!fails) std::printf("stepped cv ok (%d up, %d down from 3)\n", up, down);
	else std::printf("stepped cv stages up %d down %d\n", up, down);
	return fails;
}

// A SYNC cable is the only switch: patched means divisions, unpatched means Hz.
int chainCheckClockChoice() {
	int fails = 0;
	XFXChainModule* m = new XFXChainModule;
	auto* chorus = (XFXChainModule::ChainQuantity*)m->paramQuantities[XFXChainModule::CHORUS_RATE];
	m->params[XFXChainModule::CHORUS_RATE].setValue(0.5f);
	m->pullParams();
	fails += chainWidgetFail(m->props.fx_chorus_sync == 0, "chorus is free with no clock");
	fails += chainWidgetFail(chorus->getUnit() == " Hz", "chorus readout is Hz");

	m->inputs[XFXChainModule::SYNC_INPUT].channels = 1;
	m->params[XFXChainModule::CHORUS_RATE].setValue(0.f);
	m->pullParams();
	fails += chainWidgetFail(m->props.fx_chorus_sync == 1, "chorus syncs with the clock");
	fails += chainWidgetFail(m->props.fx_chorus_rate_div == 0, "chorus division at knob zero");
	fails += chainWidgetFail(chorus->getUnit() == " div", "chorus readout is a division");

	m->cvAssign[0] = XFXChainModule::CHORUS_RATE;
	m->params[XFXChainModule::CV_ATTEN1].setValue(1.f);
	m->inputs[XFXChainModule::CV1_INPUT].channels = 1;
	m->inputs[XFXChainModule::CV1_INPUT].setVoltage(5.f);
	m->pullParams();
	fails += chainWidgetFail(m->props.fx_chorus_rate_div == 7, "chorus CV quantizes while synced");

	m->inputs[XFXChainModule::SYNC_INPUT].channels = 0;
	m->pullParams();
	fails += chainWidgetFail(m->props.fx_chorus_sync == 0, "unplugging SYNC returns chorus to free");
	fails += chainWidgetFail(std::fabs(m->props.fx_chorus_rate - 0.5f) < 1e-4f, "free chorus keeps the CV offset");
	fails += chainWidgetFail(chorus->getUnit() == " Hz", "unplugged chorus readout is Hz");

	ChainDisplay* chain = new ChainDisplay;
	chain->box.size = Vec(283, 22);
	float slotW = (283.f - 6.f * kChainGap) / 7.f;
	float pitch = slotW + kChainGap;
	for (int i = 0; i < 7; i++) {
		float center = (float)i * pitch + slotW * 0.5f;
		fails += chainWidgetFail(chain->slotAt(center) == i, "chain slot hit matches the drawn pill");
	}
	std::string tip = chain->tipFor(4.f * pitch + slotW * 0.5f);
	fails += chainWidgetFail(tip == "Distortion: click to bypass, drag to reorder", "chain hover tip");
	delete chain;

	delete m;
	if (!fails) std::printf("clock choice ok\n");
	return fails;
}

// Delay feedback is still a 0..1 knob. Old patches stored percent/95. New ones store percent/110.
int chainCheckDelayFeedback() {
	int fails = 0;
	Context* previous = contextGet();
	Context ctx;
	unsigned char engineInternal[0x200] = {};
	struct EngineHead { void* internal; };
	EngineHead engineHead;
	engineHead.internal = engineInternal;
	ctx.engine = reinterpret_cast<engine::Engine*>(&engineHead);
	contextSet(&ctx);

	XFXChainModule* m = new XFXChainModule;
	auto* q = (XFXChainModule::ChainQuantity*)m->paramQuantities[XFXChainModule::DEL_FEEDBACK];
	fails += chainWidgetFail(std::fabs(q->getDisplayValue() - 39.f) < 0.05f, "fresh feedback is 39%");
	fails += chainWidgetFail(std::fabs(q->getDisplayValue() - 110.f * m->params[XFXChainModule::DEL_FEEDBACK].getValue()) < 0.001f, "feedback display is percent of 110");

	// A knob saved at 60% on the old 95% scale.
	m->params[XFXChainModule::DEL_FEEDBACK].setValue(60.f / 95.f);
	json_t* legacy = json_object();
	m->dataFromJson(legacy);
	json_decref(legacy);
	fails += chainWidgetFail(std::fabs(q->getDisplayValue() - 60.f) < 0.05f, "legacy 60% stays 60%");
	fails += chainWidgetFail(std::fabs(m->params[XFXChainModule::DEL_FEEDBACK].getValue() - 60.f / 110.f) < 1e-4f, "legacy 60% lands on the 110 scale");

	// A new save at 60% (already percent/110) must not be scaled again.
	m->params[XFXChainModule::DEL_FEEDBACK].setValue(60.f / 110.f);
	json_t* current = json_object();
	json_object_set_new(current, "delayFeedback110", json_true());
	m->dataFromJson(current);
	json_decref(current);
	fails += chainWidgetFail(std::fabs(q->getDisplayValue() - 60.f) < 0.05f, "new 60% stays 60%");

	m->params[XFXChainModule::DEL_FEEDBACK].setValue(1.f);
	fails += chainWidgetFail(std::fabs(q->getDisplayValue() - 110.f) < 0.05f, "full knob is 110%");
	json_t* saved = m->dataToJson();
	fails += chainWidgetFail(json_is_true(json_object_get(saved, "delayFeedback110")), "saves mark the 110 scale");
	json_decref(saved);

	ctx.engine = NULL;
	contextSet(previous);
	delete m;
	if (!fails) std::printf("delay feedback scale ok\n");
	return fails;
}

// Widest names are 2.6 em. Assume macOS draws them 15% wider, and keep 5 px clear of each side of the outline.
int chainCheckChainFont() {
	const float s = kChainFontPx;
	const float slotW = (kChainBoxW - 6.f * kChainGap) / 7.f;
	const float slotH = kChainBoxH - 2.f * kChainPad;
	const float radius = slotH * kChainRadius;
	const float halfInk = 0.38f * s;
	const float textW = 2.6f * s * 1.15f;
	const float margin = (slotW - textW) * 0.5f;
	int fails = 0;
	fails += chainWidgetFail(halfInk < radius, "chain glyphs shorter than the capsule");
	fails += chainWidgetFail(margin >= 5.f, "widest chain name has 5 px of side margin");
	if (fails)
		std::fprintf(stderr, "chain font %.1f px, widened text %.2f, margin %.2f\n", s, textW, margin);
	else
		std::printf("chain font %.0f px ok (widened text %.1f, margin %.1f)\n", s, textW, margin);
	return fails;
}

// Constructs the browser preview (module == nullptr) and a widget with a real module.
// Rack's addOutput/addInput assert on a wrong port type or a duplicate id.
int chainCheckWidgets(const char* pluginDir) {
	Context* previous = contextGet();
	Context ctx;
	ctx.event = new widget::EventState;
	contextSet(&ctx);

	Plugin* plugin = new Plugin;
	plugin->path = pluginDir ? pluginDir : "";
	pluginInstance = plugin;

	int fails = 0;
	fails += chainWidgetFail(modelXFXChain->slug == "Chain", "module slug is Chain");
	XFXChainWidget* preview = new XFXChainWidget(nullptr);
	fails += chainCheckOneWidget(preview, true);

	XFXChainModule* module = new XFXChainModule;
	XFXChainWidget* live = new XFXChainWidget(module);
	fails += chainCheckOneWidget(live, false);

	// ~PortWidget clears cables through APP->scene when its module is set, and
	// ~ModuleWidget deletes the module through APP->engine. The harness has neither.
	auto release = [](XFXChainWidget* w) {
		if (!w)
			return;
		for (Widget* child : w->children) {
			if (auto* port = dynamic_cast<PortWidget*>(child))
				port->module = NULL;
		}
		Module* owned = w->module;
		w->module = NULL;
		delete w;
		delete owned;
	};
	release(preview);
	release(live);
	delete plugin;
	contextSet(previous);
	return fails;
}

int chainCheckPolyInputs() {
	int fails = 0;
	XFXChainModule* m = new XFXChainModule;
	for (int i = 0; i < 7; i++) m->enabled[i] = 0;
	m->publishChain();
	m->inputs[XFXChainModule::IN_L_INPUT].channels = 4;
	for (int c = 0; c < 4; c++) m->inputs[XFXChainModule::IN_L_INPUT].setVoltage(1.f, c);
	m->inputs[XFXChainModule::IN_R_INPUT].channels = 2;
	m->inputs[XFXChainModule::IN_R_INPUT].setVoltage(0.5f, 0);
	m->inputs[XFXChainModule::IN_R_INPUT].setVoltage(0.5f, 1);
	Module::ProcessArgs args;
	args.sampleRate = 48000.f;
	args.sampleTime = 1.f / 48000.f;
	for (int i = 0; i < 8000; i++) m->process(args);
	float outL = m->outputs[XFXChainModule::OUT_L_OUTPUT].getVoltage();
	float outR = m->outputs[XFXChainModule::OUT_R_OUTPUT].getVoltage();
	fails += chainWidgetFail(std::fabs(outL - 4.f) < 1e-3f, "poly left sums to 4 V");
	fails += chainWidgetFail(std::fabs(outR - 1.f) < 1e-3f, "poly right sums to 1 V");

	m->inputs[XFXChainModule::IN_L_INPUT].channels = 1;
	m->inputs[XFXChainModule::IN_L_INPUT].setVoltage(1.f, 0);
	m->process(args);
	fails += chainWidgetFail(std::fabs(m->outputs[XFXChainModule::OUT_L_OUTPUT].getVoltage() - 1.f) < 1e-3f, "mono left stays 1 V");

	m->cvAssign[0] = XFXChainModule::CHORUS_MIX;
	m->inputs[XFXChainModule::CV1_INPUT].channels = 3;
	for (int c = 0; c < 3; c++) m->inputs[XFXChainModule::CV1_INPUT].setVoltage(1.f, c);
	m->params[XFXChainModule::CV_ATTEN1].setValue(1.f);
	m->params[XFXChainModule::CHORUS_MIX].setValue(0.f);
	m->pullParams();
	fails += chainWidgetFail(std::fabs(m->props.fx_chorus_mix - 0.3f) < 1e-4f, "three CV volts sum");
	m->inputs[XFXChainModule::CV1_INPUT].channels = 1;
	m->inputs[XFXChainModule::CV1_INPUT].setVoltage(1.f, 0);
	m->pullParams();
	fails += chainWidgetFail(std::fabs(m->props.fx_chorus_mix - 0.1f) < 1e-4f, "one CV volt is unchanged");

	for (int i = 0; i < 7; i++) m->enabled[i] = 0;
	m->enabled[0] = 1;
	m->publishChain();
	m->inputs[XFXChainModule::IN_L_INPUT].channels = 1;
	m->inputs[XFXChainModule::IN_L_INPUT].setVoltage(1.f, 0);
	m->inputs[XFXChainModule::SIDE_INPUT].channels = 2;
	m->inputs[XFXChainModule::SIDE_INPUT].setVoltage(1.f, 0);
	m->inputs[XFXChainModule::SIDE_INPUT].setVoltage(1.f, 1);
	bool finite = true;
	for (int i = 0; i < 200; i++) {
		m->process(args);
		float l = m->outputs[XFXChainModule::OUT_L_OUTPUT].getVoltage();
		float r = m->outputs[XFXChainModule::OUT_R_OUTPUT].getVoltage();
		if (!std::isfinite(l) || !std::isfinite(r)) finite = false;
	}
	fails += chainWidgetFail(finite, "poly sidechain stays finite");

	delete m;
	if (!fails) std::printf("poly inputs ok\n");
	return fails;
}

int chainCheckPlayPos() {
	int fails = 0;
	INTERNAL_SAMPLE_RATE = 48000;
	XFXChainModule* m = new XFXChainModule;
	for (int i = 0; i < 7; i++) m->enabled[i] = 0;
	m->publishChain();
	Module::ProcessArgs args;
	args.sampleRate = 48000.f;
	args.sampleTime = 1.f / 48000.f;
	double prev = 0.0;
	int wraps = 0;
	const int n = 130 * 48000;
	for (int i = 0; i < n; i++) {
		m->process(args);
		double p = m->props.play_pos;
		if (p + 1.0 < prev) wraps++;
		prev = p;
	}
	double beats = m->props.play_pos / kPlayPosUnitsPerBeat + wraps * kPlayPosWrapBeats;
	fails += chainWidgetFail(wraps == 0, "play_pos does not wrap inside 260 beats");
	fails += chainWidgetFail(std::fabs(beats - 260.0) < 1e-3, "play_pos matches elapsed beats");

	// Cross the wrap in a handful of samples. 3360 beats, not 256, lands back near zero.
	const double step = kPlayPosUnitsPerBeat * (120.0 / 60.0) * (double)args.sampleTime;
	m->props.play_pos = kPlayPosUnitsPerBeat * kPlayPosWrapBeats - 0.1;
	prev = m->props.play_pos;
	wraps = 0;
	for (int i = 0; i < 8; i++) {
		m->process(args);
		double p = m->props.play_pos;
		if (p + 1.0 < prev) wraps++;
		prev = p;
	}
	double expected = -0.1 + 8.0 * step;
	fails += chainWidgetFail(wraps == 1, "play_pos wraps once at the beat multiple");
	fails += chainWidgetFail(std::fabs(m->props.play_pos - expected) < 1e-6, "wrap subtracts the full beat multiple");
	delete m;
	if (!fails) std::printf("play_pos ok (%.6f beats, wrap at %.0f)\n", beats, kPlayPosWrapBeats);
	else std::printf("play_pos beats %.6f wraps %d pos %.6f\n", beats, wraps, prev);
	return fails;
}

// Bypass for 60 s above 48 kHz, then enable. Beat phase matches an always-on run.
int chainCheckBypassBeat() {
	int fails = 0;
	const float rates[] = {96000.f, 192000.f};
	for (float sr : rates) {
		auto run = [&](bool bypass) {
			XFXChainModule* m = new XFXChainModule;
			for (int i = 0; i < 7; i++) m->enabled[i] = 0;
			m->publishChain();
			m->params[XFXChainModule::ENABLE_PARAM].setValue(bypass ? 0.f : 1.f);
			m->enableMix = bypass ? 0.f : 1.f;
			m->inputs[XFXChainModule::SYNC_INPUT].channels = 1;
			Module::ProcessArgs args;
			args.sampleRate = sr;
			args.sampleTime = 1.f / sr;
			const int total = (int)(sr * 60.f);
			const int period = (int)(sr * 0.5f);
			for (int i = 0; i < total; i++) {
				if (bypass && i + 1 == total)
					m->params[XFXChainModule::ENABLE_PARAM].setValue(1.f);
				float clock = ((i % period) < period / 2) ? 10.f : 0.f;
				m->inputs[XFXChainModule::SYNC_INPUT].setVoltage(clock);
				m->process(args);
			}
			double pos = m->props.play_pos;
			delete m;
			return pos;
		};
		double enabled = run(false);
		double skipped = run(true);
		double sample = kPlayPosUnitsPerBeat * (120.0 / 60.0) * (1.0 / (double)sr);
		double err = std::fabs(enabled - skipped);
		double samples = sample > 0.0 ? err / sample : 1e9;
		std::printf("bypass beat %.0f kHz err %.3f samples (pos %.6f vs %.6f)\n", sr / 1000.f, samples, enabled, skipped);
		fails += chainWidgetFail(samples < 1.0, "bypassed beat phase matches the enabled clock");
	}
	return fails;
}

// Create, process, save, load, and destroy. LeakSanitizer and valgrind run this in a loop.
int chainCheckLeaks() {
	Module::ProcessArgs args;
	args.sampleRate = 48000.f;
	args.sampleTime = 1.f / 48000.f;
	for (int n = 0; n < 8; n++) {
		XFXChainModule* m = new XFXChainModule;
		for (int i = 0; i < 7; i++) m->enabled[i] = 1;
		m->publishChain();
		m->inputs[XFXChainModule::IN_L_INPUT].channels = 1;
		m->inputs[XFXChainModule::IN_R_INPUT].channels = 1;
		m->inputs[XFXChainModule::IN_L_INPUT].setVoltage(0.2f, 0);
		m->inputs[XFXChainModule::IN_R_INPUT].setVoltage(0.1f, 0);
		for (int i = 0; i < 128; i++) m->process(args);
		json_t* saved = m->dataToJson();
		m->dataFromJson(saved);
		json_decref(saved);
		for (int i = 0; i < 128; i++) m->process(args);
		delete m;
	}
	std::printf("module construct/destruct ok\n");
	return 0;
}

int chainCheckBypass() {
	XFXChainModule* m = new XFXChainModule;
	m->inputs[XFXChainModule::IN_L_INPUT].channels = 1;
	m->inputs[XFXChainModule::IN_L_INPUT].setVoltage(1.25f, 0);
	m->inputs[XFXChainModule::IN_R_INPUT].channels = 0;
	Module::ProcessArgs args;
	args.sampleRate = 48000.f;
	args.sampleTime = 1.f / 48000.f;
	m->processBypass(args);
	int fails = 0;
	fails += chainWidgetFail(std::fabs(m->outputs[XFXChainModule::OUT_L_OUTPUT].getVoltage() - 1.25f) < 1e-5f, "bypass left copies the mono input");
	fails += chainWidgetFail(std::fabs(m->outputs[XFXChainModule::OUT_R_OUTPUT].getVoltage() - 1.25f) < 1e-5f, "bypass right copies the mono input");
	m->inputs[XFXChainModule::IN_R_INPUT].channels = 1;
	m->inputs[XFXChainModule::IN_R_INPUT].setVoltage(-0.5f, 0);
	m->processBypass(args);
	fails += chainWidgetFail(std::fabs(m->outputs[XFXChainModule::OUT_L_OUTPUT].getVoltage() - 1.25f) < 1e-5f, "bypass stereo keeps left");
	fails += chainWidgetFail(std::fabs(m->outputs[XFXChainModule::OUT_R_OUTPUT].getVoltage() + 0.5f) < 1e-5f, "bypass stereo keeps right");
	delete m;
	if (!fails) std::printf("bypass mono copy ok\n");
	return fails;
}

int chainCheckEnable() {
	XFXChainModule* m = new XFXChainModule;
	Module::ProcessArgs args;
	args.sampleRate = 48000.f;
	args.sampleTime = 1.f / 48000.f;
	int fails = 0;
	fails += chainWidgetFail(m->params[XFXChainModule::ENABLE_PARAM].getValue() > 0.5f, "enable defaults on");
	fails += chainWidgetFail(m->paramQuantities[XFXChainModule::ENABLE_PARAM]->name == "Enable", "enable name");

	m->params[XFXChainModule::ENABLE_PARAM].setValue(0.f);
	m->enableMix = 0.f;
	m->inputs[XFXChainModule::IN_L_INPUT].channels = 1;
	m->inputs[XFXChainModule::IN_L_INPUT].setVoltage(0.8f, 0);
	m->inputs[XFXChainModule::IN_R_INPUT].channels = 0;
	m->process(args);
	fails += chainWidgetFail(std::fabs(m->outputs[XFXChainModule::OUT_L_OUTPUT].getVoltage() - 0.8f) < 1e-4f, "enable bypass equals the input");
	fails += chainWidgetFail(std::fabs(m->outputs[XFXChainModule::OUT_R_OUTPUT].getVoltage() - 0.8f) < 1e-4f, "enable bypass copies mono to both outputs");
	m->inputs[XFXChainModule::IN_R_INPUT].channels = 1;
	m->inputs[XFXChainModule::IN_R_INPUT].setVoltage(-0.35f, 0);
	m->process(args);
	fails += chainWidgetFail(std::fabs(m->outputs[XFXChainModule::OUT_L_OUTPUT].getVoltage() - 0.8f) < 1e-4f, "enable bypass keeps left");
	fails += chainWidgetFail(std::fabs(m->outputs[XFXChainModule::OUT_R_OUTPUT].getVoltage() + 0.35f) < 1e-4f, "enable bypass keeps right");

	for (int i = 0; i < 7; i++) m->enabled[i] = 0;
	m->enabled[4] = 1;
	m->publishChain();
	m->params[XFXChainModule::DIST_MODE1].setValue(2.f);
	m->params[XFXChainModule::DIST_AMOUNT1].setValue(1.f);
	m->params[XFXChainModule::DIST_MIX].setValue(1.f);
	m->params[XFXChainModule::ENABLE_PARAM].setValue(1.f);
	m->enableMix = 1.f;
	m->inputs[XFXChainModule::IN_R_INPUT].channels = 0;
	const float twopi = 6.28318530718f;
	auto sine = [&](int i) {
		m->inputs[XFXChainModule::IN_L_INPUT].setVoltage(std::sin(twopi * 220.f * i / 48000.f), 0);
	};
	float prev = 0.f;
	float steady = 0.f;
	for (int i = 0; i < 4000; i++) {
		sine(i);
		m->process(args);
		float y = m->outputs[XFXChainModule::OUT_L_OUTPUT].getVoltage();
		if (i > 2000)
			steady = std::max(steady, std::fabs(y - prev));
		prev = y;
	}
	m->params[XFXChainModule::ENABLE_PARAM].setValue(0.f);
	float fadeStep = 0.f;
	int untilDry = -1;
	for (int i = 0; i < 2000; i++) {
		sine(4000 + i);
		float in = m->inputs[XFXChainModule::IN_L_INPUT].getVoltage();
		m->process(args);
		float y = m->outputs[XFXChainModule::OUT_L_OUTPUT].getVoltage();
		float yr = m->outputs[XFXChainModule::OUT_R_OUTPUT].getVoltage();
		fadeStep = std::max(fadeStep, std::fabs(y - prev));
		prev = y;
		if (untilDry < 0 && std::fabs(y - in) < 1e-3f && std::fabs(yr - in) < 1e-3f)
			untilDry = i;
	}
	std::printf("enable fade step %.4f steady %.4f dry at %d samples\n", fadeStep, steady, untilDry);
	fails += chainWidgetFail(fadeStep < steady + 0.05f, "enable crossfade has no click");
	fails += chainWidgetFail(untilDry > 200 && untilDry < 800, "enable crossfade lasts about 15 ms");
	fails += chainWidgetFail(m->enableMix <= 0.f, "enable fade reaches bypass");
	m->onReset({});
	fails += chainWidgetFail(m->params[XFXChainModule::ENABLE_PARAM].getValue() > 0.5f, "initialize restores ENABLE");
	fails += chainWidgetFail(m->enableMix == 1.f, "initialize snaps the enable crossfade on");
	m->inputs[XFXChainModule::IN_L_INPUT].setVoltage(0.8f, 0);
	m->process(args);
	float after = m->outputs[XFXChainModule::OUT_L_OUTPUT].getVoltage();
	fails += chainWidgetFail(std::fabs(after - 0.8f) > 0.05f, "initialize output is fully enabled");
	std::printf("enable reset mix %.3f out %.3f\n", m->enableMix, after);
	delete m;
	if (!fails) std::printf("enable crossfade ok\n");
	return fails;
}

static bool chainSampleBad(float x) {
	if (!std::isfinite(x)) return true;
	if (x != 0.f && std::fpclassify(x) == FP_SUBNORMAL) return true;
	if (std::fabs(x) > 40.f) return true;
	return false;
}

// A non-finite input is not rewritten by the plugin. Reset, which is kept,
// must clear it, and the audio that follows must be finite.
int chainCheckFinite() {
	XFXChainModule* m = new XFXChainModule;
	Module::ProcessArgs args;
	args.sampleRate = 48000.f;
	args.sampleTime = 1.f / 48000.f;
	int fails = 0;
	for (int i = 0; i < 7; i++) m->enabled[i] = 1;
	m->publishChain();
	m->params[XFXChainModule::ENABLE_PARAM].setValue(1.f);
	m->enableMix = 1.f;
	m->inputs[XFXChainModule::IN_L_INPUT].channels = 1;
	m->inputs[XFXChainModule::IN_R_INPUT].channels = 1;
	m->inputs[XFXChainModule::IN_L_INPUT].setVoltage(0.4f, 0);
	m->inputs[XFXChainModule::IN_R_INPUT].setVoltage(-0.2f, 0);
	for (int i = 0; i < 16; i++) m->process(args);
	float poisons[4] = {
		std::numeric_limits<float>::quiet_NaN(),
		std::numeric_limits<float>::infinity(),
		-std::numeric_limits<float>::infinity(),
		1e-40f
	};
	for (int p = 0; p < 4; p++) {
		m->inputs[XFXChainModule::IN_L_INPUT].setVoltage(poisons[p], 0);
		m->inputs[XFXChainModule::IN_R_INPUT].setVoltage(-poisons[p], 0);
		m->process(args);
		m->effects->reset();
		for (int i = 0; i < 32; i++) {
			m->inputs[XFXChainModule::IN_L_INPUT].setVoltage(0.25f * std::sin(0.05f * i), 0);
			m->inputs[XFXChainModule::IN_R_INPUT].setVoltage(-0.1f, 0);
			m->process(args);
			float y = m->outputs[XFXChainModule::OUT_L_OUTPUT].getVoltage();
			float yr = m->outputs[XFXChainModule::OUT_R_OUTPUT].getVoltage();
			if (chainSampleBad(y) || chainSampleBad(yr)) {
				fails += chainWidgetFail(false, "chain stayed non-finite after reset");
				break;
			}
		}
	}
	delete m;
	if (!fails) std::printf("chain finite output ok\n");
	return fails;
}

int chainCheckLowRate() {
	const float rates[] = {
		0.f, 8000.f, 11025.f, 22050.f, 24000.f, 32000.f,
		44100.f, 48000.f, 88200.f, 96000.f, 176400.f, 192000.f
	};
	const char* names[] = {"comp", "eq", "chorus", "phaser", "dist", "delay", "reverb"};
	const int begin[] = {
		XFXChainModule::COMP_INPUT, XFXChainModule::EQ_LOW_FREQ, XFXChainModule::CHORUS_DELAY,
		XFXChainModule::PHASER_STAGES, XFXChainModule::DIST_MODE1, XFXChainModule::DEL_MODE,
		XFXChainModule::REV_MID
	};
	const int end[] = {
		XFXChainModule::COMP_MIX, XFXChainModule::EQ_MIX, XFXChainModule::CHORUS_MIX,
		XFXChainModule::PHASER_MIX, XFXChainModule::DIST_MIX, XFXChainModule::DEL_MIX,
		XFXChainModule::REV_MIX
	};
	const int mix[] = {
		XFXChainModule::COMP_MIX, XFXChainModule::EQ_MIX, XFXChainModule::CHORUS_MIX,
		XFXChainModule::PHASER_MIX, XFXChainModule::DIST_MIX, XFXChainModule::DEL_MIX,
		XFXChainModule::REV_MIX
	};
	XFXChainModule* m = new XFXChainModule;
	m->params[XFXChainModule::ENABLE_PARAM].setValue(1.f);
	m->enableMix = 1.f;
	m->inputs[XFXChainModule::IN_L_INPUT].channels = 1;
	m->inputs[XFXChainModule::IN_R_INPUT].channels = 1;
	int fails = 0;
	unsigned seed = 1u;
	auto setSpan = [&](int b, int e, int mode) {
		for (int p = b; p <= e; p++) {
			float lo = m->paramQuantities[p]->minValue;
			float hi = m->paramQuantities[p]->maxValue;
			float v = lo;
			if (mode == 1) v = hi;
			else if (mode == 2) {
				seed = seed * 1664525u + 1013904223u;
				float u = (float)((seed >> 8) & 0xffffff) / 16777215.f;
				v = lo + (hi - lo) * u;
			}
			else if (mode == 3) v = m->paramQuantities[p]->defaultValue;
			m->params[p].setValue(v);
		}
	};
	auto run = [&](float sr, int n, int kind, int b, int e, int mode) -> int {
		Module::ProcessArgs args;
		float rate = sr >= 1.f ? sr : 48000.f;
		args.sampleRate = sr >= 1.f ? sr : 0.f;
		args.sampleTime = 1.f / rate;
		float sum = 0.f;
		int counted = 0;
		for (int i = 0; i < n; i++) {
			if (mode == 2 && (i % 64) == 0) setSpan(b, e, 2);
			float x;
			unsigned s = seed + (unsigned)i * 9781u;
			if (kind == 1) x = 0.5f;
			else if (kind == 2) {
				s = s * 1664525u + 1013904223u;
				x = ((s >> 8) & 0xffff) / 32768.f - 1.f;
				x *= 0.25f;
			}
			else x = std::sin(6.28318530718f * 220.f * (float)i / rate);
			m->inputs[XFXChainModule::IN_L_INPUT].setVoltage(x, 0);
			m->inputs[XFXChainModule::IN_R_INPUT].setVoltage(0.7f * x, 0);
			m->process(args);
			float y = m->outputs[XFXChainModule::OUT_L_OUTPUT].getVoltage();
			float yr = m->outputs[XFXChainModule::OUT_R_OUTPUT].getVoltage();
			if (chainSampleBad(y) || chainSampleBad(yr)) return 1;
			if (i > n * 3 / 4) {
				sum += y * y;
				counted++;
			}
		}
		if (sr == 0.f && INTERNAL_SAMPLE_RATE != 48000) return 2;
		(void)sum;
		(void)counted;
		return 0;
	};
	for (float sr : rates) {
		int n = (int)((sr >= 1.f ? sr : 48000.f) * 0.02f);
		if (n < 256) n = 256;
		if (n > 2048) n = 2048;
		for (int fx = 0; fx < 7; fx++) {
			for (int i = 0; i < 7; i++) m->enabled[i] = 0;
			m->enabled[fx] = 1;
			m->publishChain();
			for (int mode = 0; mode < 3; mode++) {
				setSpan(begin[fx], end[fx], mode);
				m->effects->reset();
				for (int kind = 0; kind < 3; kind++) {
					int rc = run(sr, n, kind, begin[fx], end[fx], mode);
					if (rc) {
						std::fprintf(stderr, "FAIL low-rate %s sr %.0f mode %d kind %d\n", names[fx], sr, mode, kind);
						fails++;
						if (fails > 8) {
							delete m;
							return fails;
						}
					}
				}
			}
		}
		for (int i = 0; i < 7; i++) m->enabled[i] = 1;
		m->publishChain();
		for (int fx = 0; fx < 7; fx++) setSpan(begin[fx], end[fx], 2);
		m->effects->reset();
		if (run(sr, n, 2, begin[0], end[6], 2)) {
			std::fprintf(stderr, "FAIL low-rate all-on sr %.0f\n", sr);
			fails++;
		}
	}
	// 24 kHz, full wet, defaults: the effect must still pass a tone.
	for (int fx = 0; fx < 7; fx++) {
		for (int i = 0; i < 7; i++) m->enabled[i] = 0;
		m->enabled[fx] = 1;
		m->publishChain();
		setSpan(begin[fx], end[fx], 3);
		m->params[mix[fx]].setValue(m->paramQuantities[mix[fx]]->maxValue);
		if (fx == 5) {
			m->params[XFXChainModule::DEL_LEFT].setValue(0.15f);
			m->params[XFXChainModule::DEL_RIGHT].setValue(0.15f);
		}
		if (fx == 6) m->params[XFXChainModule::REV_PRE].setValue(0.f);
		m->oversample = 0;
		m->effects->reset();
		Module::ProcessArgs args;
		args.sampleRate = 24000.f;
		args.sampleTime = 1.f / 24000.f;
		double sum = 0.0;
		int counted = 0;
		const int n = 8000;
		for (int i = 0; i < n; i++) {
			float x = 0.5f * std::sin(6.28318530718f * 220.f * (float)i / 24000.f);
			m->inputs[XFXChainModule::IN_L_INPUT].setVoltage(x, 0);
			m->inputs[XFXChainModule::IN_R_INPUT].setVoltage(0.7f * x, 0);
			m->process(args);
			float y = m->outputs[XFXChainModule::OUT_L_OUTPUT].getVoltage();
			float yr = m->outputs[XFXChainModule::OUT_R_OUTPUT].getVoltage();
			if (chainSampleBad(y) || chainSampleBad(yr)) {
				std::fprintf(stderr, "FAIL 24 kHz %s non-finite\n", names[fx]);
				fails++;
				break;
			}
			if (i > n * 3 / 4) {
				sum += (double)y * (double)y;
				counted++;
			}
		}
		float rms = counted ? (float)std::sqrt(sum / (double)counted) : 0.f;
		if (!(rms > 0.02f)) {
			std::fprintf(stderr, "FAIL 24 kHz %s silent rms %.5f\n", names[fx], rms);
			fails++;
		}
	}
	// Distortion oversampling at 24 kHz, tone at both ends.
	for (int os = 0; os <= 2; os++) {
		for (int i = 0; i < 7; i++) m->enabled[i] = 0;
		m->enabled[4] = 1;
		m->publishChain();
		m->oversample = os;
		setSpan(XFXChainModule::DIST_MODE1, XFXChainModule::DIST_MIX, 1);
		m->effects->reset();
		if (run(24000.f, 1024, 0, XFXChainModule::DIST_MODE1, XFXChainModule::DIST_MIX, 1)) {
			std::fprintf(stderr, "FAIL distortion oversample %d at 24 kHz\n", os);
			fails++;
		}
	}
	m->oversample = 0;
	delete m;
	if (!fails) std::printf("low sample rate ok\n");
	return fails;
}

#endif // CHAIN_SELF_TEST
