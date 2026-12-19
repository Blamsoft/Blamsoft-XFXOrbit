#include "XFXChain.hpp"
#include "types.h"
#include "simd.h"
#include "sampler_voice.h"
#include "sampler_wav.h"
#include <osdialog.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <atomic>
#include <chrono>
#include <time.h>
#include <cstdlib>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <vector>
#if defined(__SSE__)
#include <xmmintrin.h>
#include <pmmintrin.h>
#endif

static const char kSamplerB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

static std::string samplerBase64(const uint8_t* data, size_t n) {
	std::string out;
	out.reserve(((n + 2) / 3) * 4);
	for (size_t i = 0; i < n; i += 3) {
		unsigned v = (unsigned)data[i] << 16;
		int have = 1;
		if (i + 1 < n) {
			v |= (unsigned)data[i + 1] << 8;
			have++;
		}
		if (i + 2 < n) {
			v |= (unsigned)data[i + 2];
			have++;
		}
		out.push_back(kSamplerB64[(v >> 18) & 63]);
		out.push_back(kSamplerB64[(v >> 12) & 63]);
		out.push_back(have > 1 ? kSamplerB64[(v >> 6) & 63] : '=');
		out.push_back(have > 2 ? kSamplerB64[v & 63] : '=');
	}
	return out;
}

static int samplerB64Val(char c) {
	if (c >= 'A' && c <= 'Z')
		return c - 'A';
	if (c >= 'a' && c <= 'z')
		return c - 'a' + 26;
	if (c >= '0' && c <= '9')
		return c - '0' + 52;
	if (c == '+')
		return 62;
	if (c == '/')
		return 63;
	return -1;
}

static bool samplerUnbase64(const char* text, std::vector<uint8_t>& out) {
	out.clear();
	if (!text)
		return false;
	unsigned acc = 0;
	int bits = 0;
	for (const char* p = text; *p; p++) {
		if (*p == '=' || *p == '\n' || *p == '\r' || *p == ' ')
			continue;
		int v = samplerB64Val(*p);
		if (v < 0)
			return false;
		acc = (acc << 6) | (unsigned)v;
		bits += 6;
		if (bits >= 8) {
			bits -= 8;
			out.push_back((uint8_t)((acc >> bits) & 0xff));
		}
	}
	return true;
}

// 16-bit stereo with a peak, so a restored buffer matches the ear and a
// two-minute take stays about half the size of raw float32. Rack deletes
// the module storage directory on remove, so undo cannot read bufferA.wav.
static json_t* samplerBufferToJson(SamplerStore& store, int buffer, int rate) {
	json_t* o = json_object();
	int frames = store.length(buffer);
	if (frames < 0)
		frames = 0;
	json_object_set_new(o, "frames", json_integer(frames));
	json_object_set_new(o, "rate", json_integer(rate > 0 ? rate : 48000));
	if (frames < 1)
		return o;
	float peak = 0.f;
	for (int i = 0; i < frames; i++) {
		float l = 0.f, r = 0.f;
		store.read(buffer, i, l, r);
		float a = std::fabs(l) > std::fabs(r) ? std::fabs(l) : std::fabs(r);
		if (a > peak)
			peak = a;
	}
	if (!(peak > 0.f))
		peak = 1.f;
	std::vector<uint8_t> pcm((size_t)frames * 4);
	for (int i = 0; i < frames; i++) {
		float l = 0.f, r = 0.f;
		store.read(buffer, i, l, r);
		auto q = [&](float s) -> int {
			float x = s / peak * 32767.f;
			if (x > 32767.f)
				x = 32767.f;
			if (x < -32767.f)
				x = -32767.f;
			return (int)std::floor(x + (x >= 0.f ? 0.5f : -0.5f));
		};
		int sl = q(l);
		int sr = q(r);
		size_t at = (size_t)i * 4;
		pcm[at] = (uint8_t)(sl & 0xff);
		pcm[at + 1] = (uint8_t)((sl >> 8) & 0xff);
		pcm[at + 2] = (uint8_t)(sr & 0xff);
		pcm[at + 3] = (uint8_t)((sr >> 8) & 0xff);
	}
	json_object_set_new(o, "peak", json_real(peak));
	std::string b64 = samplerBase64(pcm.data(), pcm.size());
	json_object_set_new(o, "pcm", json_string(b64.c_str()));
	return o;
}

static bool samplerBufferFromJson(json_t* o, std::vector<float>& left, std::vector<float>& right) {
	left.clear();
	right.clear();
	if (!o)
		return false;
	json_t* pcm = json_object_get(o, "pcm");
	if (!pcm || !json_is_string(pcm))
		return false;
	std::vector<uint8_t> raw;
	if (!samplerUnbase64(json_string_value(pcm), raw) || raw.size() < 4 || (raw.size() % 4) != 0)
		return false;
	float peak = 1.f;
	json_t* pk = json_object_get(o, "peak");
	if (pk)
		peak = (float)json_number_value(pk);
	if (!(peak > 0.f))
		peak = 1.f;
	int frames = (int)(raw.size() / 4);
	left.resize((size_t)frames);
	right.resize((size_t)frames);
	for (int i = 0; i < frames; i++) {
		size_t at = (size_t)i * 4;
		int sl = (int)raw[at] | ((int)raw[at + 1] << 8);
		int sr = (int)raw[at + 2] | ((int)raw[at + 3] << 8);
		if (sl & 0x8000)
			sl -= 65536;
		if (sr & 0x8000)
			sr -= 65536;
		left[(size_t)i] = (float)sl / 32767.f * peak;
		right[(size_t)i] = (float)sr / 32767.f * peak;
	}
	return true;
}

static void samplerReleaseTake(SamplerTake* take) {
	if (!take)
		return;
	for (int i = 0; i < take->ownedCount; i++) {
		if (!take->owned[i])
			continue;
		delete[] take->owned[i]->left;
		delete[] take->owned[i]->right;
		delete take->owned[i];
		take->owned[i] = 0;
	}
	take->ownedCount = 0;
	delete take;
}

// Shared recorder plus up to 16 playback voices.
// Polyphony matches XFX Wave (src/XFXWaveModule.cpp: channel count from the
// pitch input, floor of 1, one voice struct per channel, midi = 60 + 12*V)
// and XFX F-35 (src/XFXFilterModule.cpp: NUM_CHANNELS 16, per-channel state
// allocated up front, per-channel getVoltage with a channel-0 fallback,
// stereo packed into float4x32). Neither module has a sum-to-mono menu;
// that switch is the sampler-only option Andrew asked for.

static const char* samplerNoteName(int note) {
	static const char* names[] = {"C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"};
	static char buf[8];
	if (note < 0)
		note = 0;
	if (note > 127)
		note = 127;
	int oct = note / 12 - 1;
	std::snprintf(buf, sizeof(buf), "%s%d", names[note % 12], oct);
	return buf;
}

static void enableFlushToZero() {
#if defined(__SSE__)
	_MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
	_MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
#elif defined(__aarch64__) || defined(__arm64__)
	uint64_t fpcr;
	__asm__ __volatile__("mrs %0, fpcr" : "=r"(fpcr));
	fpcr |= (1ULL << 24);
	__asm__ __volatile__("msr fpcr, %0" :: "r"(fpcr));
#endif
}

static bool samplerFinite(float x) {
	union { float f; uint32_t u; } bits;
	bits.f = x;
	return (bits.u & 0x7f800000u) != 0x7f800000u;
}

static std::shared_ptr<window::Svg> loadResSvg(const std::string& filename) {
	return window::Svg::load(asset::plugin(pluginInstance, filename));
}

// 0 one-shot, 1 one-shot gated, 2 loop transport, 3 loop gated.
static const int kLcdCells = 7;
static const float kLcdBoxX = 14.f;
static const float kLcdBoxW = 332.f;
static const float kLcdPad = 2.f;
static const float kLcdGap = 3.f;
static const float kLcdY = 214.f;
static const float kLcdHitH = 26.f;

static float samplerLcdCellW() {
	return (kLcdBoxW - 2.f * kLcdPad - (float)(kLcdCells - 1) * kLcdGap) / (float)kLcdCells;
}

static float samplerLcdCellX(int i) {
	return kLcdBoxX + kLcdPad + (float)i * (samplerLcdCellW() + kLcdGap);
}

static const int kSamplerHistSlots = 8;

struct SamplerPcm {
	int frames;
	float peak;
	std::vector<int16_t> lr;
	SamplerPcm() : frames(0), peak(1.f) {}
	int bytes() const { return (int)lr.size() * (int)sizeof(int16_t); }
	void clear() {
		frames = 0;
		peak = 1.f;
		lr.clear();
		lr.shrink_to_fit();
	}
};

// Record and overdub keep one overwritten span. Crop and divide keep the
// discarded head and tail. Multiply and insert keep only the added frames.
// Load keeps the previous buffer and the loaded audio. Swap keeps the index.
// Clear keeps each buffer that was wiped.
static const int kHistRecord = 1;
static const int kHistOverdub = 2;
static const int kHistLoad = 3;
static const int kHistCrop = 4;
static const int kHistSwap = 5;
static const int kHistMultiply = 6;
static const int kHistInsert = 7;
static const int kHistDivide = 8;
static const int kHistClear = 9;
static const size_t kSamplerHistCap = 256u * 1024u * 1024u;

struct XFXSamplerModule;

struct SamplerEditAction : history::ModuleAction {
	int kind;
	int restorable;
	int buffer;
	int activeBefore;
	int activeAfter;
	int oldLen;
	int newLen;
	int rangeLo;
	int rangeHi;
	int cleared;
	int cropStart;
	int cropKeep;
	int cropFade;
	float playStart;
	float playLength;
	SamplerPcm beforePcm;
	SamplerPcm afterPcm;
	SamplerPcm cropHead;
	SamplerPcm cropTail;
	std::string loadPath;
	XFXSamplerModule* owner;
	size_t charged;
	SamplerEditAction()
		: kind(0), restorable(1), buffer(0), activeBefore(0), activeAfter(0), oldLen(0), newLen(0), rangeLo(-1), rangeHi(-1), cleared(0), cropStart(0), cropKeep(0), cropFade(0), playStart(0.f), playLength(1.f), owner(NULL), charged(0) {}
	~SamplerEditAction() override;
	int pcmBytes() const {
		return beforePcm.bytes() + afterPcm.bytes() + cropHead.bytes() + cropTail.bytes();
	}
	void strip();
	void undo() override;
	void redo() override;
	void applyTo(XFXSamplerModule* module, bool oldState);
};

static int16_t samplerQuantize(float s, float peak) {
	float x = (peak > 0.f ? s / peak : s) * 32767.f;
	if (x > 32767.f)
		x = 32767.f;
	if (x < -32767.f)
		x = -32767.f;
	return (int16_t)std::floor(x + (x >= 0.f ? 0.5f : -0.5f));
}

// [frame0, frame1). The peak is local to this span.
static void samplerEncodeSpan(SamplerStore& store, const SamplerTable& table, int origin, const SamplerInsert& map, int frame0, int frame1, SamplerPcm& out) {
	if (frame0 < 0)
		frame0 = 0;
	if (frame1 < frame0)
		frame1 = frame0;
	int frames = frame1 - frame0;
	if (frames > kRecordCapFrames)
		frames = kRecordCapFrames;
	out.frames = frames;
	out.lr.clear();
	if (frames < 1) {
		out.peak = 1.f;
		return;
	}
	std::vector<float> tmp((size_t)frames * 2);
	float peak = 0.f;
	for (int i = 0; i < frames; i++) {
		float l = 0.f, r = 0.f;
		store.readHeld(table, origin, map, frame0 + i, l, r);
		tmp[(size_t)i * 2] = l;
		tmp[(size_t)i * 2 + 1] = r;
		float a = std::fabs(l) > std::fabs(r) ? std::fabs(l) : std::fabs(r);
		if (a > peak)
			peak = a;
	}
	if (!(peak > 0.f))
		peak = 1.f;
	out.peak = peak;
	out.lr.resize((size_t)frames * 2);
	for (int i = 0; i < frames; i++) {
		out.lr[(size_t)i * 2] = samplerQuantize(tmp[(size_t)i * 2], peak);
		out.lr[(size_t)i * 2 + 1] = samplerQuantize(tmp[(size_t)i * 2 + 1], peak);
	}
}

static void samplerDecodePcm(const SamplerPcm& pcm, std::vector<float>& left, std::vector<float>& right) {
	left.assign((size_t)pcm.frames, 0.f);
	right.assign((size_t)pcm.frames, 0.f);
	float peak = pcm.peak > 0.f ? pcm.peak : 1.f;
	for (int i = 0; i < pcm.frames; i++) {
		int16_t sl = (i * 2 < (int)pcm.lr.size()) ? pcm.lr[(size_t)i * 2] : 0;
		int16_t sr = (i * 2 + 1 < (int)pcm.lr.size()) ? pcm.lr[(size_t)i * 2 + 1] : 0;
		left[(size_t)i] = (float)sl / 32767.f * peak;
		right[(size_t)i] = (float)sr / 32767.f * peak;
	}
}

static const int kModeOneShot = 0;
static const int kModeOneShotGate = 1;
static const int kModeLoop = 2;
static const int kModeLoopGate = 3;

struct XFXSamplerModule : Module {
	enum ParamIds {
		LOOP_INPUT, LOOP_FEEDBACK, LOOP_FADE, LOOP_THRESHOLD, LOOP_MIX,
		LOOP_QUANTIZE, LOOP_BARS, LOOP_REC_MODE,
		PLAY_SPEED, PLAY_PITCH, PLAY_START, PLAY_LENGTH, PLAY_GLIDE,
		PLAY_ENGINE, PLAY_SLICES, PLAY_SLICE, PLAY_DIRECTION,
		GRAIN_SIZE, GRAIN_DENSITY, GRAIN_POSITION, GRAIN_SPRAY, GRAIN_SCAN,
		GRAIN_SHAPE, GRAIN_DETUNE, GRAIN_SPREAD, GRAIN_BLUR,
		FN_REC, FN_PLAY, FN_ODUB, FN_MULT, FN_INS, FN_REV, FN_UNDO, FN_SWAP,
		CV_ATTEN1, CV_ATTEN2, CV_ATTEN3,
		PLAY_MODE, PLAY_ROOT, SAMPLE_ATTACK, SAMPLE_RELEASE, SAMPLE_VEL,
		FN_LOAD, FN_CROP,
		MONITOR_PARAM,
		NUM_PARAMS
	};
	// Ids follow the jacks, left to right. Upper row, then the audio row.
	// The alpha does not load older cable maps.
	enum InputIds {
		VOCT_INPUT, GATE_INPUT, VEL_INPUT,
		CV1_INPUT, CV2_INPUT, CV3_INPUT,
		IN_L_INPUT, IN_R_INPUT, SYNC_INPUT, REC_GATE_INPUT,
		NUM_INPUTS
	};
	static const int kCvCount = 3;
	enum OutputIds { OUT_L_OUTPUT, OUT_R_OUTPUT, TRIG_OUTPUT, NUM_OUTPUTS };

	int tab;
	int shownTab;
	// Written from the UI thread, read every sample. Atomic so an assignment
	// cannot stay invisible to the audio thread or tear on the way in.
	std::atomic<int> cvAssign[3];
	bool sumMono;
	int zoneCount;
	SamplerZone zones[kSamplerZones];
	SamplerVoice voices[kSamplerVoices];
	SamplerAlignMemo alignMemo;
	SamplerStore store;
	dsp::SchmittTrigger recGate;
	dsp::SchmittTrigger playGate;
	int recOn;
	int playOn;
	int recBuffer;
	int recAway;
	int recArm;
	int odubArm;
	int odubLive;
	int loopBeat;
	int interp;
	int pongSign;
	int transportSign;
	int punchIn;
	int punchOutLeft;
	int seamLeft;
	int seamTotal;
	int seamLen;
	int seamBuffer;
	int lastWinOrigin;
	int lastWinLen;
	int lastSlice;
	double seamPhase[kSamplerVoices];
	float seamHoldL[kSamplerVoices];
	float seamHoldR[kSamplerVoices];
	float glideRate[kSamplerVoices];
	float glidePitch[kSamplerVoices];
	int lastEngine;
	int lastPlayMode;
	unsigned heardGen;
	int armSeek;
	std::atomic<int> statusCode;
	std::string patchDir;
	// Bit 0/1: that buffer was restored from JSON, so onAdd must not replace it
	// with a patch-storage WAV Rack is about to delete.
	int jsonAudio;
	std::string loadedPath[2];
	// Fixed path bytes written on the UI thread. The audio thread never reads them.
	char pathChars[2][512];
	std::atomic<int> pathClearBits;
	// Bit 0/1: the next take on that buffer is a file/menu load and should push history.
	std::atomic<int> userLoadBits;
	// Bit 0/1: the next take is a JSON or history restore and must not push history.
	std::atomic<int> quietLoadBits;
	std::thread loadThread;
	std::thread saveThread;
	std::atomic<int> ioStop;
	std::atomic<int> loadBusy;
	std::atomic<int> saveArmed;
	std::mutex ioMu;
	char armedSaveChars[512];
	int armedSaveBuffer;
	int odubOn;
	int multOn;
	int insOn;
	int swapOn;
	int swapArmed;
	// Set when the sounding playhead wraps. SWAP waits for this, not the
	// 1x transport clock, so a slower Speed is not cut off early.
	int heardWrap;
	int swapPrevValid;
	double swapPrevPos;
	// UI thread posts 1 for buffer A or 2 for buffer B. Audio consumes it.
	std::atomic<int> bankPick;
	std::atomic<float> playheadNorm;
	std::atomic<int> playheadBuffer;
	// One normalized playhead per voice. Written on the audio thread, read
	// by the display. -1 means that voice is silent.
	std::atomic<float> playheadCh[kSamplerVoices];
	int swapLeft;
	int swapTotal;
	int swapBuffer;
	int swapLen;
	int swapEngine;
	double swapPhase[kSamplerVoices];
	float swapHoldL[kSamplerVoices];
	float swapHoldR[kSamplerVoices];
	double loopClock;
	int baseLen;
	int multPos;
	int insertAt;
	int insertBase;
	int insertAdded;
	int trigLeft;
	int requestDivide;
	int requestMultiply;
	// 2, 3, or 4. The Multiply menu and a Multiply CV edge both use it.
	int multiplyRatio;
	// What a normal take does when REC ends. 0 stop, 1 play, 2 overdub.
	// Background recording onto the other slot does not use this.
	int afterRecord;
	// 0 opposite slot, manual swap. 1 opposite slot, swap when the take ends.
	// 2 same slot, even while the loop is playing.
	int bgRecord;
	// Dynamic gate stays open this many milliseconds after the input drops.
	int dynReleaseMs;
	int requestClear;
	int autoSwapQuant;
	// Instant divide or multiply rewrites this buffer itself. The generation
	// bump must not restart the playhead; the loop clock stays where it was.
	int bufferEdit;
	int requestCrop;
	struct HistSlot {
		std::atomic<int> state;
		int kind;
		int buffer;
		int touch;
		int activeBefore;
		int activeAfter;
		int oldFrames;
		int newFrames;
		int cleared;
		int rangeLo;
		int rangeHi;
		int cropStart;
		int cropKeep;
		int cropFade;
		float playStart;
		float playLength;
		SamplerTable before[2];
		SamplerTable after[2];
		int originBefore[2];
		int originAfter[2];
		SamplerInsert mapBefore[2];
		SamplerInsert mapAfter[2];
		char label[64];
		HistSlot() : state(0), kind(0), buffer(0), touch(0), activeBefore(0), activeAfter(0), oldFrames(0), newFrames(0), cleared(0), rangeLo(-1), rangeHi(-1), cropStart(0), cropKeep(0), cropFade(0), playStart(0.f), playLength(1.f) {
			label[0] = 0;
		}
	};
	HistSlot hist[kSamplerHistSlots];
	int recHist;
	int odubHist;
	int multHist;
	int insHist;
	std::atomic<int> histSuppress;
	int histAlive;
	size_t histBytes;
	std::vector<SamplerEditAction*> liveHist;
	std::vector<SamplerEditAction*> parked;
	bool gateStopsAtEnd;
	int dynamicLive;
	int silenceRun;
	float lastSync;
	int clockTimer;
	int clockPeriod;
	int beatCount;
	// Tempo fit. Fit length 0 is Off, -1 is Auto, and a positive value is a
	// beat count. Fit mode 0 is varispeed, 1 keeps pitch through RESAMPLE.
	// beatLen is the recorded length of that buffer, in beats. Zero means the
	// buffer was loaded or recorded with SYNC unpatched, so Fit length applies.
	std::atomic<int> fitLength;
	std::atomic<int> fitMode;
	std::atomic<int> beatLen[2];
	int clockAvg[4];
	int clockAvgN;
	int clockAvgPos;
	double tempoSpb;
	int tempoLive;
	// Set when a saved clock period is restored. The first edge after load is
	// only a phase reset; the interval since process() started is not a beat.
	int syncPrime;
	int syncBeat;
	double syncFrac;
	double fitMul;
	double fitAvgSeen;
	int fitSlewLeft;
	int recBeatEdges;
	int recBeatSync;
	int recTrackBeats;
	double fitCorrect[kSamplerVoices];
	int fitCorrectLeft[kSamplerVoices];
	int fitCorrectSpan[kSamplerVoices];
	int recClosing;
	int recLatched;
	int sampleRateHeld;
	float inGain;
	float inGainKnob;
	int inGainValid;
	float preL[960];
	float preR[960];
	int prePos;
	int cvHigh[3];
	int cropFlash;
	float cropThresholdDb;
	// 0 hides the input, 1 mixes it in. Moves over 15 ms so the switch does not click.
	float monitorMix;

	struct SamplerQuantity : ParamQuantity {
		enum Kind { LIN, POW50, ATTACK, RELEASE, NOTE, GRAIN_MS, GRAIN_DENS, GRAIN_CENTS } kind = LIN;
		float a = 0.f, b = 1.f;
		float getValue() override {
			if (!module)
				return 0.f;
			if (APP && APP->engine)
				return ParamQuantity::getValue();
			return module->params[paramId].getValue();
		}
		float getDisplayValue() override {
			float v = getValue();
			if (kind == POW50)
				return std::pow(50.f, v);
			if (kind == ATTACK)
				return std::pow(2000.f, v);
			if (kind == RELEASE)
				return 2.f * std::pow(2500.f, v);
			if (kind == NOTE)
				return v;
			if (kind == GRAIN_MS)
				return 5.f * std::pow(100.f, v);
			if (kind == GRAIN_DENS) {
				float size = module->params[GRAIN_SIZE].getValue();
				if (size < 0.f)
					size = 0.f;
				if (size > 1.f)
					size = 1.f;
				float overlap = 1.f + v * 15.f;
				return 200.f * overlap / std::pow(100.f, size);
			}
			if (kind == GRAIN_CENTS)
				return 1200.f * std::log2(1.f + 0.05f * v);
			return a + b * v;
		}
		void setDisplayValue(float displayValue) override {
			float stored = displayValue;
			if (kind == POW50) {
				if (displayValue <= 0.f)
					return;
				stored = std::log(displayValue) / std::log(50.f);
			}
			else if (kind == ATTACK) {
				if (displayValue < 1.f)
					displayValue = 1.f;
				stored = std::log(displayValue) / std::log(2000.f);
			}
			else if (kind == RELEASE) {
				if (displayValue < 2.f)
					displayValue = 2.f;
				stored = std::log(displayValue / 2.f) / std::log(2500.f);
			}
			else if (kind == NOTE) {
				stored = displayValue;
			}
			else if (kind == GRAIN_MS) {
				if (displayValue < 5.f)
					displayValue = 5.f;
				stored = std::log(displayValue / 5.f) / std::log(100.f);
			}
			else if (kind == GRAIN_DENS) {
				float size = module->params[GRAIN_SIZE].getValue();
				if (size < 0.f)
					size = 0.f;
				if (size > 1.f)
					size = 1.f;
				float overlap = displayValue * std::pow(100.f, size) / 200.f;
				stored = (overlap - 1.f) / 15.f;
			}
			else if (kind == GRAIN_CENTS) {
				if (displayValue < 0.f)
					displayValue = 0.f;
				float ratio = std::pow(2.f, displayValue / 1200.f);
				stored = (ratio - 1.f) / 0.05f;
			}
			else if (b != 0.f) {
				stored = (displayValue - a) / b;
			}
			stored = clamp(stored, minValue, maxValue);
			if (!module)
				return;
			// The headless harness has no Engine. Inside Rack, setValue records history.
			if (APP && APP->engine)
				ParamQuantity::setValue(stored);
			else
				module->params[paramId].setValue(stored);
		}
		std::string getDisplayValueString() override {
			if (kind == NOTE) {
				int note = (int)(getValue() + 0.5f);
				return samplerNoteName(note);
			}
			return ParamQuantity::getDisplayValueString();
		}
		std::string getDescription() override {
			// Grain knobs do nothing until the engine is Granular. Say so in the
			// hover text. The parameter name and the stored value stay put, so
			// automation and MIDI mapping are unchanged.
			if (module && paramId >= XFXSamplerModule::GRAIN_SIZE && paramId <= XFXSamplerModule::GRAIN_BLUR) {
				int engine = (int)(module->params[XFXSamplerModule::PLAY_ENGINE].getValue() + 0.5f);
				if (engine != 2)
					return "Change engine to Granular";
			}
			return ParamQuantity::getDescription();
		}
	};

	XFXSamplerModule() {
		ioStop.store(0);
		loadBusy.store(0);
		saveArmed.store(0);
		histSuppress.store(0);
		pathClearBits.store(0);
		userLoadBits.store(0);
		quietLoadBits.store(0);
		pathChars[0][0] = 0;
		pathChars[1][0] = 0;
		histAlive = 1;
		histBytes = 0;
		recHist = -1;
		odubHist = -1;
		multHist = -1;
		insHist = -1;
		statusCode.store(0);
		armedSaveBuffer = 0;
		armedSaveChars[0] = 0;
		interp = 0;
		config(NUM_PARAMS, NUM_INPUTS, NUM_OUTPUTS, 0);
		configBypass(IN_L_INPUT, OUT_L_OUTPUT);
		configBypass(IN_R_INPUT, OUT_R_OUTPUT);

		auto lin = [&](int id, float def, const char* name, const char* unit, float a, float b) {
			configParam<SamplerQuantity>(id, 0.f, 1.f, def, name, unit);
			auto* q = (SamplerQuantity*)paramQuantities[id];
			q->kind = SamplerQuantity::LIN;
			q->a = a;
			q->b = b;
		};
		auto stepped = [&](int id, float minV, float maxV, float def, const char* name) {
			configParam(id, minV, maxV, def, name);
			paramQuantities[id]->snapEnabled = true;
		};

		lin(LOOP_INPUT, 0.8333f, "Loop - Input", " dB", -60.f, 72.f);
		lin(LOOP_FEEDBACK, 1.f, "Loop - Feedback", "%", 0.f, 100.f);
		configParam<SamplerQuantity>(LOOP_FADE, 0.f, 1.f, 0.5f, "Loop - Fade", " ms");
		((SamplerQuantity*)paramQuantities[LOOP_FADE])->kind = SamplerQuantity::POW50;
		lin(LOOP_THRESHOLD, 0.5f, "Loop - Threshold", " dBFS", -60.f, 60.f);
		lin(LOOP_MIX, 0.5f, "Loop - Mix", "%", 0.f, 100.f);
		configSwitch(LOOP_QUANTIZE, 0.f, 2.f, 0.f, "Loop - Quantize", {"Off", "Beat", "Bar"});
		configSwitch(LOOP_BARS, 0.f, 8.f, 0.f, "Loop - Bars", {"Off (1 bar)", "1 bar", "2 bars", "3 bars", "4 bars", "5 bars", "6 bars", "7 bars", "8 bars"});
		paramQuantities[LOOP_BARS]->description = "How many bars a quantized recording waits. 0 waits one bar, the same as 1.";
		configSwitch(LOOP_REC_MODE, 0.f, 2.f, 0.f, "Loop - Record Mode", {"New take", "Punch-in", "Dynamic"});
		paramQuantities[LOOP_REC_MODE]->description = "New take clears the buffer and records. Punch-in writes into the loop you are hearing. Dynamic records while the input is above the threshold.";

		configParam(PLAY_SPEED, -2.f, 2.f, 1.f, "Play - Speed", "x");
		paramQuantities[PLAY_SPEED]->description = "In OFF, Speed is varispeed: pitch and time change together. In RESAMPLE, Speed sets time only.";
		configParam(PLAY_PITCH, -24.f, 24.f, 0.f, "Play - Pitch", " semitones");
		paramQuantities[PLAY_PITCH]->description = "In RESAMPLE and GRANULAR, Pitch and V/Oct change pitch only. Speed sets the timing. One-shot still crosses the region once.";
		lin(PLAY_START, 0.f, "Play - Start", "%", 0.f, 100.f);
		lin(PLAY_LENGTH, 1.f, "Play - Length", "%", 0.f, 100.f);
		lin(PLAY_GLIDE, 0.f, "Play - Glide", "", 0.f, 1.f);
		configSwitch(PLAY_ENGINE, 0.f, 2.f, 0.f, "Engine", {"OFF", "RESAMPLE", "GRANULAR"});
		paramQuantities[PLAY_ENGINE]->description = "OFF is varispeed: Speed changes pitch and time together. RESAMPLE changes pitch without changing length, and Speed and tempo-fit set the timing. GRANULAR plays grains.";
		stepped(PLAY_SLICES, 0.f, 63.f, 0.f, "Play - Slices");
		stepped(PLAY_SLICE, 0.f, 63.f, 0.f, "Play - Slice");
		stepped(PLAY_DIRECTION, 0.f, 2.f, 0.f, "Play - Direction");
		configSwitch(PLAY_MODE, 0.f, 3.f, 0.f, "Play - Mode", {"One-shot", "One-shot gated", "Loop", "Loop gated"});
		paramQuantities[PLAY_MODE]->description = "One-shot plays once and ignores gate low. One-shot gated releases when the gate goes low. Loop keeps cycling until the next trigger, stop, or a mode change. A gate that is already high when Loop starts raises Play. With several gate channels, each voice releases when its gate goes low. Loop gated cycles while the gate is high.";
		configParam<SamplerQuantity>(PLAY_ROOT, 0.f, 127.f, 60.f, "Play - Root");
		((SamplerQuantity*)paramQuantities[PLAY_ROOT])->kind = SamplerQuantity::NOTE;
		paramQuantities[PLAY_ROOT]->snapEnabled = true;
		configParam<SamplerQuantity>(SAMPLE_ATTACK, 0.f, 1.f, 0.f, "Play - Attack", " ms");
		((SamplerQuantity*)paramQuantities[SAMPLE_ATTACK])->kind = SamplerQuantity::ATTACK;
		configParam<SamplerQuantity>(SAMPLE_RELEASE, 0.f, 1.f, 0.f, "Play - Release", " ms");
		((SamplerQuantity*)paramQuantities[SAMPLE_RELEASE])->kind = SamplerQuantity::RELEASE;
		lin(SAMPLE_VEL, 1.f, "VEL", "%", 0.f, 100.f);

		configParam<SamplerQuantity>(GRAIN_SIZE, 0.f, 1.f, 0.5f, "Grain size", "ms");
		((SamplerQuantity*)paramQuantities[GRAIN_SIZE])->kind = SamplerQuantity::GRAIN_MS;
		paramQuantities[GRAIN_SIZE]->description = "Length of one grain, from 5 ms to 500 ms.";
		configParam<SamplerQuantity>(GRAIN_DENSITY, 0.f, 1.f, 0.5f, "Grain density", "grains/s");
		((SamplerQuantity*)paramQuantities[GRAIN_DENSITY])->kind = SamplerQuantity::GRAIN_DENS;
		paramQuantities[GRAIN_DENSITY]->description = "How often a new grain starts. The rate also follows the grain size.";
		lin(GRAIN_POSITION, 0.f, "Start position", "%", 0.f, 100.f);
		paramQuantities[GRAIN_POSITION]->description = "Where in the buffer a new grain begins, before spray.";
		lin(GRAIN_SPRAY, 0.1f, "Position spray", "%", 0.f, 50.f);
		paramQuantities[GRAIN_SPRAY]->description = "Random start offset, up to this many percent of the buffer on either side of the start position.";
		configParam<SamplerQuantity>(GRAIN_SCAN, -2.f, 2.f, 1.f, "Scan speed", "x");
		paramQuantities[GRAIN_SCAN]->description = "How fast the playhead moves through the region, on top of Speed. 0 holds it still so a Phasor can scrub. Negative plays backwards. Pitch does not change this rate.";
		lin(GRAIN_SHAPE, 0.f, "Grain window shape", "%", 0.f, 100.f);
		paramQuantities[GRAIN_SHAPE]->description = "0 percent is a smooth Hann window. 100 percent is a sharp rectangle.";
		configParam<SamplerQuantity>(GRAIN_DETUNE, 0.f, 1.f, 0.f, "Random detune", "cents");
		((SamplerQuantity*)paramQuantities[GRAIN_DETUNE])->kind = SamplerQuantity::GRAIN_CENTS;
		paramQuantities[GRAIN_DETUNE]->description = "Random pitch of each grain, up to this many cents sharp or flat.";
		lin(GRAIN_SPREAD, 0.5f, "Stereo spread", "%", 0.f, 100.f);
		paramQuantities[GRAIN_SPREAD]->description = "0 percent keeps every grain in the center. 100 percent pans each grain at random.";
		lin(GRAIN_BLUR, 0.f, "Blur", "%", 0.f, 100.f);
		paramQuantities[GRAIN_BLUR]->description = "Mix of the dry engine and a 512-point spectral smear. 0 percent is a straight copy.";

		configSwitch(FN_REC, 0.f, 1.f, 0.f, "Record", {"Off", "On"});
		configSwitch(FN_PLAY, 0.f, 1.f, 0.f, "Play", {"Off", "On"});
		configSwitch(FN_ODUB, 0.f, 1.f, 0.f, "Overdub", {"Off", "On"});
		paramQuantities[FN_ODUB]->description = "Mixes the input onto the loop you are hearing. Feedback is how much of the existing loop is kept. 100 percent stacks. 0 percent replaces. Record while a loop is playing captures a new take on the other slot instead.";
		configSwitch(FN_MULT, 0.f, 1.f, 0.f, "Append", {"Off", "On"});
		paramQuantities[FN_MULT]->description = "While this is on, each pass appends another copy of the loop mixed with the input. Turn Append off to stop. The audio already added stays. Multiply in the Playback menu repeats the buffer in place.";
		configSwitch(FN_INS, 0.f, 1.f, 0.f, "Insert", {"Off", "On"});
		configSwitch(FN_REV, 0.f, 1.f, 0.f, "Reverse", {"Off", "On"});
		// Kept so later param ids do not move. The cell and the behavior are gone.
		configButton(FN_UNDO, "Undo");
		paramQuantities[FN_UNDO]->description = "Removed. Buffer edits are in Rack's Edit menu.";
		configButton(FN_SWAP, "Swap");
		paramQuantities[FN_SWAP]->description = "Arms a switch to the other slot when the sounding loop wraps. Press SWAP again to cancel. The A and B tabs do the same. The cell stays lit while the switch is waiting.";
		configButton(FN_LOAD, "Load");
		configButton(FN_CROP, "Crop");
		configSwitch(MONITOR_PARAM, 0.f, 1.f, 0.f, "Listen", {"Off", "On"});
		paramQuantities[MONITOR_PARAM]->description = "Passes the input through to the output in all modes.";

		for (int i = 0; i < kCvCount; i++) {
			configParam(CV_ATTEN1 + i, -1.f, 1.f, 0.f, string::f("CV %d - Trim", i + 1), "%", 0.f, 100.f, 0.f);
			paramQuantities[CV_ATTEN1 + i]->description = "Scales a parameter target. Phasor, Velocity, Divide, and Multiply read the 0 to 10 V cable directly, so this knob does not change them.";
		}

		configInput(IN_L_INPUT, "Left");
		configInput(IN_R_INPUT, "Right");
		configInput(REC_GATE_INPUT, "REC gate");
		configInput(GATE_INPUT, "GATE");
		configInput(VEL_INPUT, "VEL");
		configInput(SYNC_INPUT, "Sync clock");
		configInput(VOCT_INPUT, "V/OCT");
		for (int i = 0; i < kCvCount; i++) {
			configInput(CV1_INPUT + i, string::f("CV %d", i + 1));
			inputInfos[CV1_INPUT + i]->description = "Unassigned";
		}
		configOutput(OUT_L_OUTPUT, "Left");
		configOutput(OUT_R_OUTPUT, "Right");
		configOutput(TRIG_OUTPUT, "End of cycle (loop wrap / one-shot end)");

		tab = 0;
		shownTab = -1;
		sumMono = false;
		zoneCount = 0;
		gateStopsAtEnd = false;
		multiplyRatio = 2;
		afterRecord = 0;
		bgRecord = 0;
		dynReleaseMs = 400;
		requestClear = 0;
		autoSwapQuant = 0;
		requestCrop = 0;
		clearZones();
		cvAssign[0] = PLAY_SPEED;
		cvAssign[1] = PLAY_START;
		cvAssign[2] = PLAY_LENGTH;
		cropFlash = 0;
		cropThresholdDb = -60.f;
		monitorMix = 0.f;
		fitLength.store(0);
		fitMode.store(0);
		beatLen[0].store(0);
		beatLen[1].store(0);
		jsonAudio = 0;
		loadedPath[0].clear();
		loadedPath[1].clear();
		bankPick.store(0);
		playheadNorm.store(-1.f);
		playheadBuffer.store(0);
		for (int c = 0; c < kSamplerVoices; c++)
			playheadCh[c].store(-1.f);
		resetTransport();
		for (int c = 0; c < kSamplerVoices; c++) {
			voices[c].reset();
			voices[c].rng = 0xA341316Cu ^ (uint32_t)(c * 0x9E3779B9u);
			if (voices[c].rng == 0)
				voices[c].rng = 1;
		}
	}

	void resetTransport() {
		recOn = 0;
		playOn = 0;
		recBuffer = 0;
		recAway = 0;
		recArm = 0;
		odubArm = 0;
		odubLive = 0;
		loopBeat = 0;
		pongSign = 1;
		transportSign = 1;
		punchIn = 0;
		punchOutLeft = 0;
		seamLeft = 0;
		seamTotal = 32;
		seamLen = 0;
		seamBuffer = 0;
		lastWinOrigin = -1;
		lastWinLen = -1;
		lastSlice = -1;
		lastEngine = -1;
		lastPlayMode = -1;
		armSeek = 0;
		odubOn = 0;
		multOn = 0;
		insOn = 0;
		swapOn = 0;
		swapArmed = 0;
		heardWrap = 0;
		swapPrevValid = 0;
		swapPrevPos = 0.0;
		swapLeft = 0;
		swapTotal = 0;
		swapBuffer = 0;
		swapLen = 0;
		swapEngine = 0;
		loopClock = 0.0;
		baseLen = 0;
		multPos = 0;
		insertAt = 0;
		insertBase = 0;
		insertAdded = 0;
		trigLeft = 0;
		requestDivide = 0;
		requestMultiply = 0;
		bufferEdit = 0;
		dynamicLive = 0;
		silenceRun = 0;
		lastSync = 0.f;
		clockTimer = 0;
		clockPeriod = 0;
		beatCount = 0;
		for (int i = 0; i < 4; i++)
			clockAvg[i] = 0;
		clockAvgN = 0;
		clockAvgPos = 0;
		tempoSpb = 0.0;
		tempoLive = 0;
		syncPrime = 0;
		syncBeat = 0;
		syncFrac = 0.0;
		fitMul = 1.0;
		fitAvgSeen = -1.0;
		fitSlewLeft = 0;
		recBeatEdges = 0;
		recBeatSync = 0;
		recTrackBeats = 0;
		for (int c = 0; c < kSamplerVoices; c++) {
			fitCorrect[c] = 0.0;
			fitCorrectLeft[c] = 0;
			fitCorrectSpan[c] = 0;
		}
		recClosing = 0;
		recLatched = 0;
		sampleRateHeld = 48000;
		inGain = 1.f;
		inGainKnob = 0.f;
		inGainValid = 0;
		store.active = 0;
		prePos = 0;
		for (int c = 0; c < kSamplerVoices; c++) {
			swapPhase[c] = 0.0;
			seamPhase[c] = 0.0;
			glideRate[c] = 1.f;
			glidePitch[c] = 1.f;
		}
		lastEngine = -1;
		lastPlayMode = -1;
		heardGen = 0;
		armSeek = 0;
		statusCode.store(0);
		for (int i = 0; i < kCvCount; i++)
			cvHigh[i] = 0;
		for (int i = 0; i < 960; i++) {
			preL[i] = 0.f;
			preR[i] = 0.f;
		}
	}

	void clearZones() {
		for (int i = 0; i < kSamplerZones; i++) {
			zones[i].enabled = 0;
			zones[i].keyLo = 0;
			zones[i].keyHi = 127;
			zones[i].velLo = 0.f;
			zones[i].velHi = 10.f;
			zones[i].root = 60;
			zones[i].track = 1;
			zones[i].layerLo = 1.f;
			zones[i].layerHi = 0.f;
			zones[i].layerGain = 1.f;
		}
	}

	// F-35: if this channel exists on the cable, use it, otherwise channel 0.
	float channelVoltage(Input& in, int c) {
		if (c < in.channels)
			return in.getVoltage(c);
		return in.getVoltage();
	}

	void setPathChars(int buffer, const std::string& src) {
		if (buffer < 0 || buffer > 1)
			return;
		size_t n = src.size();
		if (n > 511)
			n = 511;
		if (n)
			std::memcpy(pathChars[buffer], src.data(), n);
		pathChars[buffer][n] = 0;
		loadedPath[buffer] = src;
	}

	void applyPathClears() {
		int bits = pathClearBits.exchange(0);
		for (int b = 0; b < 2; b++) {
			if (!(bits & (1 << b)))
				continue;
			loadedPath[b].clear();
			pathChars[b][0] = 0;
		}
	}

	void dropHistSlot(HistSlot& slot) {
		for (int b = 0; b < 2; b++) {
			store.dropHeld(slot.before[b]);
			store.dropHeld(slot.after[b]);
		}
	}

	// Claims a slot and retains the buffers the edit is about to change.
	// Atomic refcounts only. No allocation and no lock.
	int historyOpen(int buffer, int kind, const char* label) {
		if (histSuppress.load())
			return -1;
		int slot = -1;
		for (int i = 0; i < kSamplerHistSlots; i++) {
			int expected = 0;
			if (hist[i].state.compare_exchange_strong(expected, 1)) {
				slot = i;
				break;
			}
		}
		if (slot < 0) {
			for (int i = 0; i < kSamplerHistSlots; i++) {
				int expected = 2;
				if (!hist[i].state.compare_exchange_strong(expected, 4))
					continue;
				dropHistSlot(hist[i]);
				hist[i].state.store(0);
				int again = 0;
				if (hist[i].state.compare_exchange_strong(again, 1)) {
					slot = i;
					break;
				}
			}
		}
		if (slot < 0)
			return -1;
		HistSlot& s = hist[slot];
		s.kind = kind;
		s.buffer = buffer;
		s.cleared = 0;
		s.rangeLo = -1;
		s.rangeHi = -1;
		s.oldFrames = 0;
		s.newFrames = 0;
		s.cropStart = 0;
		s.cropKeep = 0;
		s.cropFade = 0;
		if (kind == kHistClear) {
			s.buffer = -1;
			s.touch = 3;
		}
		else if (buffer < 0)
			s.touch = 0;
		else
			s.touch = 1 << buffer;
		s.activeBefore = store.active;
		s.activeAfter = store.active;
		std::snprintf(s.label, sizeof s.label, "%s", label ? label : "XFX Sampler edit");
		for (int b = 0; b < 2; b++) {
			s.before[b] = SamplerTable();
			s.after[b] = SamplerTable();
			if (s.touch & (1 << b)) {
				store.holdBuffer(s.before[b], s.originBefore[b], s.mapBefore[b], b);
				s.oldFrames = s.before[b].frames;
			}
		}
		if (kind == kHistClear) {
			s.oldFrames = s.before[0].frames;
			s.newFrames = s.before[1].frames;
		}
		return slot;
	}

	void noteEditFrame(int slot, int frame) {
		if (slot < 0 || slot >= kSamplerHistSlots || frame < 0)
			return;
		if (hist[slot].state.load() != 1)
			return;
		HistSlot& s = hist[slot];
		if (s.rangeLo < 0 || frame < s.rangeLo)
			s.rangeLo = frame;
		if (frame > s.rangeHi)
			s.rangeHi = frame;
	}

	void historyClose(int slot) {
		if (slot < 0 || slot >= kSamplerHistSlots)
			return;
		if (hist[slot].state.load() != 1)
			return;
		HistSlot& s = hist[slot];
		s.activeAfter = store.active;
		if (s.kind != kHistClear && s.buffer >= 0 && s.buffer <= 1)
			s.newFrames = store.length(s.buffer);
		for (int b = 0; b < 2; b++) {
			if (s.touch & (1 << b))
				store.holdBuffer(s.after[b], s.originAfter[b], s.mapAfter[b], b);
		}
		s.state.store(2);
	}

	void historyAbort(int slot) {
		if (slot < 0 || slot >= kSamplerHistSlots)
			return;
		if (hist[slot].state.load() != 1)
			return;
		dropHistSlot(hist[slot]);
		hist[slot].state.store(0);
	}

	void abortOpenEdits() {
		historyAbort(recHist);
		historyAbort(odubHist);
		historyAbort(multHist);
		historyAbort(insHist);
		recHist = odubHist = multHist = insHist = -1;
	}

	void detachAction(SamplerEditAction* action) {
		if (!action)
			return;
		for (size_t i = 0; i < liveHist.size(); i++) {
			if (liveHist[i] != action)
				continue;
			if (histBytes >= action->charged)
				histBytes -= action->charged;
			else
				histBytes = 0;
			action->charged = 0;
			liveHist.erase(liveHist.begin() + (long)i);
			break;
		}
		action->owner = NULL;
	}

	void accountAction(SamplerEditAction* action) {
		if (!action)
			return;
		action->owner = this;
		action->charged = (size_t)action->pcmBytes();
		liveHist.push_back(action);
		histBytes += action->charged;
		while (histBytes > kSamplerHistCap) {
			SamplerEditAction* old = NULL;
			for (size_t i = 0; i < liveHist.size(); i++) {
				if (liveHist[i] != action && liveHist[i]->restorable && liveHist[i]->pcmBytes() > 0) {
					old = liveHist[i];
					break;
				}
			}
			if (!old)
				break;
			size_t n = old->charged;
			old->strip();
			if (histBytes >= n)
				histBytes -= n;
			else
				histBytes = 0;
			old->charged = 0;
		}
	}

	void publishAction(SamplerEditAction* action) {
		if (!action)
			return;
		accountAction(action);
		if (APP && APP->history && id >= 0)
			APP->history->push(action);
		else
			parked.push_back(action);
	}

	// UI thread. Copies only the span the edit changed, then pushes a Rack action.
	void drainHistory() {
		applyPathClears();
		for (int i = 0; i < kSamplerHistSlots; i++) {
			int expected = 2;
			if (!hist[i].state.compare_exchange_strong(expected, 3))
				continue;
			HistSlot& s = hist[i];
			int b = s.buffer;
			SamplerEditAction* action = new SamplerEditAction;
			action->name = s.label;
			action->moduleId = id;
			action->kind = s.kind;
			action->buffer = b;
			action->activeBefore = s.activeBefore;
			action->activeAfter = s.activeAfter;
			action->oldLen = s.oldFrames;
			action->newLen = s.newFrames;
			action->rangeLo = s.rangeLo;
			action->rangeHi = s.rangeHi;
			action->cleared = s.cleared;
			action->cropStart = s.cropStart;
			action->cropKeep = s.cropKeep;
			action->cropFade = s.cropFade;
			action->playStart = s.playStart;
			action->playLength = s.playLength;
			bool keep = true;
			if (s.kind == kHistClear) {
				samplerEncodeSpan(store, s.before[0], s.originBefore[0], s.mapBefore[0], 0, s.oldFrames, action->beforePcm);
				samplerEncodeSpan(store, s.before[1], s.originBefore[1], s.mapBefore[1], 0, s.newFrames, action->afterPcm);
				keep = s.oldFrames > 0 || s.newFrames > 0;
			}
			else if (s.kind == kHistSwap)
				keep = s.activeBefore != s.activeAfter;
			else if (b >= 0 && b <= 1 && (s.touch & (1 << b))) {
				if (s.kind == kHistCrop || s.kind == kHistDivide) {
					int headEnd = s.cropStart + s.cropFade;
					int tailStart = s.cropStart + s.cropKeep - s.cropFade;
					if (headEnd < 0)
						headEnd = 0;
					if (tailStart < headEnd)
						tailStart = headEnd;
					samplerEncodeSpan(store, s.before[b], s.originBefore[b], s.mapBefore[b], 0, headEnd, action->cropHead);
					samplerEncodeSpan(store, s.before[b], s.originBefore[b], s.mapBefore[b], tailStart, s.oldFrames, action->cropTail);
					keep = action->cropHead.frames + action->cropTail.frames > 0;
				}
				else if (s.kind == kHistLoad) {
					samplerEncodeSpan(store, s.before[b], s.originBefore[b], s.mapBefore[b], 0, s.oldFrames, action->beforePcm);
					samplerEncodeSpan(store, s.after[b], s.originAfter[b], s.mapAfter[b], 0, s.newFrames, action->afterPcm);
					action->loadPath = pathChars[b];
					keep = true;
				}
				else if (s.kind == kHistMultiply) {
					samplerEncodeSpan(store, s.after[b], s.originAfter[b], s.mapAfter[b], s.oldFrames, s.newFrames, action->afterPcm);
					keep = s.newFrames > s.oldFrames;
				}
				else if (s.kind == kHistInsert) {
					int added = s.newFrames - s.oldFrames;
					if (added < 0)
						added = 0;
					samplerEncodeSpan(store, s.after[b], s.originAfter[b], s.mapAfter[b], s.rangeLo, s.rangeLo + added, action->afterPcm);
					keep = added > 0;
				}
				else if (s.cleared) {
					samplerEncodeSpan(store, s.before[b], s.originBefore[b], s.mapBefore[b], 0, s.oldFrames, action->beforePcm);
					samplerEncodeSpan(store, s.after[b], s.originAfter[b], s.mapAfter[b], 0, s.newFrames, action->afterPcm);
					keep = s.oldFrames != s.newFrames || action->beforePcm.lr != action->afterPcm.lr;
				}
				else if (s.rangeLo >= 0 && s.rangeHi >= s.rangeLo) {
					int end = s.rangeHi + 1;
					samplerEncodeSpan(store, s.before[b], s.originBefore[b], s.mapBefore[b], s.rangeLo, end, action->beforePcm);
					samplerEncodeSpan(store, s.after[b], s.originAfter[b], s.mapAfter[b], s.rangeLo, end, action->afterPcm);
					keep = action->beforePcm.lr != action->afterPcm.lr || s.oldFrames != s.newFrames;
				}
				else
					keep = false;
			}
			else
				keep = false;
			dropHistSlot(s);
			s.state.store(0);
			if (!keep) {
				delete action;
				continue;
			}
			publishAction(action);
		}
	}

	SamplerEditAction* takeParked() {
		if (parked.empty())
			return 0;
		SamplerEditAction* action = parked.front();
		parked.erase(parked.begin());
		return action;
	}

	int parkedCount() {
		return (int)parked.size();
	}

	void queueQuietTake(int buffer, SamplerTake* take) {
		if (buffer < 0 || buffer > 1 || !take) {
			samplerReleaseTake(take);
			return;
		}
		quietLoadBits.fetch_or(1 << buffer);
		userLoadBits.fetch_and(~(1 << buffer));
		SamplerTake* old = store.loadSlot[buffer].exchange(take);
		if (old)
			samplerReleaseTake(old);
	}

	void queueQuietSamples(int buffer, const std::vector<float>& left, const std::vector<float>& right) {
		SamplerTake* take = samplerTakeFromFrames(buffer, left, right);
		if (take)
			queueQuietTake(buffer, take);
	}

	void onReset(const ResetEvent& e) override {
		bool hadAudio = store.length(0) > 0 || store.length(1) > 0;
		abortOpenEdits();
		int slot = -1;
		if (hadAudio)
			slot = historyOpen(-1, kHistClear, "XFX Sampler clear");
		if (APP && APP->engine)
			Module::onReset(e);
		tab = 0;
		sumMono = false;
		multiplyRatio = 2;
		afterRecord = 0;
		bgRecord = 0;
		dynReleaseMs = 400;
		requestClear = 0;
		autoSwapQuant = 0;
		zoneCount = 0;
		gateStopsAtEnd = false;
		clearZones();
		cvAssign[0] = PLAY_SPEED;
		cvAssign[1] = PLAY_START;
		cvAssign[2] = PLAY_LENGTH;
		cropFlash = 0;
		cropThresholdDb = -60.f;
		fitLength.store(0);
		fitMode.store(0);
		beatLen[0].store(0);
		beatLen[1].store(0);
		store.clear(0);
		store.clear(1);
		resetTransport();
		for (int c = 0; c < kSamplerVoices; c++)
			voices[c].reset();
		for (int i = 0; i < 8; i++)
			setLatch(FN_REC + i, 0.f);
		disarmRecording();
		if (slot >= 0)
			historyClose(slot);
	}

	json_t* dataToJson() override {
		applyPathClears();
		json_t* root = json_object();
		json_object_set_new(root, "version", json_integer(2));
		json_object_set_new(root, "tab", json_integer(tab));
		json_object_set_new(root, "sumMono", json_boolean(sumMono));
		json_object_set_new(root, "cropDb", json_real(cropThresholdDb));
		json_object_set_new(root, "gateStopsAtEnd", json_boolean(gateStopsAtEnd));
		json_object_set_new(root, "interp", json_integer(interp));
		json_object_set_new(root, "zoneCount", json_integer(zoneCount));
		json_t* za = json_array();
		for (int i = 0; i < kSamplerZones; i++) {
			json_t* z = json_object();
			json_object_set_new(z, "on", json_integer(zones[i].enabled));
			json_object_set_new(z, "keyLo", json_integer(zones[i].keyLo));
			json_object_set_new(z, "keyHi", json_integer(zones[i].keyHi));
			json_object_set_new(z, "velLo", json_real(zones[i].velLo));
			json_object_set_new(z, "velHi", json_real(zones[i].velHi));
			json_object_set_new(z, "root", json_integer(zones[i].root));
			json_object_set_new(z, "track", json_integer(zones[i].track));
			json_object_set_new(z, "layerLo", json_real(zones[i].layerLo));
			json_object_set_new(z, "layerHi", json_real(zones[i].layerHi));
			json_object_set_new(z, "layerGain", json_real(zones[i].layerGain));
			json_array_append_new(za, z);
		}
		json_object_set_new(root, "zones", za);
		json_t* c = json_array();
		for (int i = 0; i < kCvCount; i++)
			json_array_append_new(c, json_integer(cvAssign[i]));
		json_object_set_new(root, "cvAssign", c);
		int rate = sampleRateHeld > 0 ? sampleRateHeld : 48000;
		json_t* audio = json_array();
		for (int b = 0; b < 2; b++) {
			json_t* one = samplerBufferToJson(store, b, rate);
			if (!loadedPath[b].empty())
				json_object_set_new(one, "path", json_string(loadedPath[b].c_str()));
			json_object_set_new(one, "beats", json_integer(beatLen[b].load()));
			json_array_append_new(audio, one);
		}
		json_object_set_new(root, "audio", audio);
		json_object_set_new(root, "active", json_integer(store.active));
		json_object_set_new(root, "rev", json_integer(params[FN_REV].getValue() > 0.5f ? 1 : 0));
		json_object_set_new(root, "fitLength", json_integer(fitLength.load()));
		json_object_set_new(root, "fitMode", json_integer(fitMode.load()));
		json_object_set_new(root, "multiplyRatio", json_integer(multiplyRatio));
		json_object_set_new(root, "afterRecord", json_integer(afterRecord));
		json_object_set_new(root, "bgRecord", json_integer(bgRecord));
		json_object_set_new(root, "dynReleaseMs", json_integer(dynReleaseMs));
		if (tempoLive && tempoSpb > 1.0)
			json_object_set_new(root, "syncSpb", json_real(tempoSpb));
		return root;
	}

	// Nearest of 1, 2, 4, 8, 16, 32, and 64. Distance is logarithmic, and a
	// tie keeps the longer count.
	int nearestFitBeats(double beats) const {
		static const int choices[] = {1, 2, 4, 8, 16, 32, 64};
		if (!(beats > 0.0))
			return 1;
		int best = 1;
		double bestD = 1e300;
		for (int i = 0; i < 7; i++) {
			double d = std::fabs(std::log(beats) - std::log((double)choices[i]));
			if (d <= bestD) {
				bestD = d;
				best = choices[i];
			}
		}
		return best;
	}

	int resolvedBeats(int buffer, int length, double spb) const {
		if (buffer < 0 || buffer > 1)
			return 0;
		// Fit length is the beat count of the start-to-end region. A beat
		// count stored on the take does not replace it.
		int choice = fitLength.load();
		if (choice == 0)
			return 0;
		if (choice < 0) {
			if (!(spb > 1.0) || length < 2)
				return 0;
			return nearestFitBeats((double)length / spb);
		}
		if (choice > 8192)
			choice = 8192;
		return choice;
	}

	// Knob plus CV, clamped. End is start plus length as a fraction of what
	// remains, the same fraction the yellow markers draw.
	void regionNorms(float& start, float& end) {
		float startKnob = params[PLAY_START].getValue() + cvOffset(PLAY_START, 1.f);
		float lenKnob = params[PLAY_LENGTH].getValue() + cvOffset(PLAY_LENGTH, 1.f);
		if (startKnob < 0.f)
			startKnob = 0.f;
		if (startKnob > 1.f)
			startKnob = 1.f;
		if (lenKnob < 0.f)
			lenKnob = 0.f;
		if (lenKnob > 1.f)
			lenKnob = 1.f;
		start = startKnob;
		end = startKnob + lenKnob * (1.f - startKnob);
		if (end < start)
			end = start;
		if (end > 1.f)
			end = 1.f;
	}

	void playbackWindow(int len, int& origin, int& win) {
		float startKnob = 0.f;
		float endKnob = 1.f;
		regionNorms(startKnob, endKnob);
		origin = (int)std::floor((double)startKnob * (double)len + 0.5);
		int endFrame = (int)std::floor((double)endKnob * (double)len + 0.5);
		if (origin < 0)
			origin = 0;
		if (origin > len)
			origin = len;
		if (endFrame < origin)
			endFrame = origin;
		if (endFrame > len)
			endFrame = len;
		win = endFrame - origin;
		if (win < 2) {
			origin = 0;
			win = len;
		}
		int sliceCount = (int)(params[PLAY_SLICES].getValue() + 0.5f);
		if (sliceCount < 1)
			sliceCount = 1;
		if (sliceCount > 1 && win >= sliceCount) {
			int sliceIndex = (int)(params[PLAY_SLICE].getValue() + 0.5f);
			if (sliceIndex < 0)
				sliceIndex = 0;
			if (sliceIndex >= sliceCount)
				sliceIndex = sliceCount - 1;
			int sliceLen = win / sliceCount;
			if (sliceLen < 2)
				sliceLen = 2;
			origin += sliceIndex * sliceLen;
			win = sliceLen;
		}
	}

	void scaleBeats(int buffer, int oldLen, int newLen) {
		if (buffer < 0 || buffer > 1 || oldLen <= 0 || newLen <= 0)
			return;
		int b = beatLen[buffer].load();
		if (b <= 0)
			return;
		double scaled = (double)b * (double)newLen / (double)oldLen;
		int n = (int)(scaled + 0.5);
		if (n < 1)
			n = 1;
		if (n > 8192)
			n = 8192;
		beatLen[buffer].store(n);
	}

	void commitRecordedBeats(bool closedOnEdge) {
		if (!recTrackBeats || recBuffer < 0 || recBuffer > 1)
			return;
		recTrackBeats = 0;
		if (!recBeatSync || recBeatEdges <= 0) {
			beatLen[recBuffer].store(0);
			return;
		}
		int n = recBeatEdges;
		if (!closedOnEdge && clockPeriod > 0 && clockTimer > clockPeriod / 2)
			n++;
		if (n < 1)
			n = 1;
		if (n > 8192)
			n = 8192;
		beatLen[recBuffer].store(n);
	}

	// Rack restores params through ParamQuantity, which writes the engine's
	// copy. A raw params[].setValue is what the harness sees, and the engine
	// copy is what a running Rack keeps. Both have to be cleared or a saved
	// Play latch comes back on.
	void setLatch(int paramId, float value) {
		if (APP && APP->engine && paramQuantities[paramId])
			paramQuantities[paramId]->setImmediateValue(value);
		else
			params[paramId].setValue(value);
	}

	// Play, record, overdub, swap, multiply, and insert are actions. A load,
	// reset, paste, or duplicate must not leave them running. Reverse is
	// playback state and is restored separately.
	void disarmRecording() {
		setLatch(FN_REC, 0.f);
		setLatch(FN_PLAY, 0.f);
		setLatch(FN_ODUB, 0.f);
		setLatch(FN_SWAP, 0.f);
		setLatch(FN_LOAD, 0.f);
		setLatch(FN_CROP, 0.f);
		setLatch(FN_UNDO, 0.f);
		setLatch(FN_MULT, 0.f);
		setLatch(FN_INS, 0.f);
		historyAbort(recHist);
		historyAbort(odubHist);
		historyAbort(multHist);
		historyAbort(insHist);
		recHist = -1;
		odubHist = -1;
		multHist = -1;
		insHist = -1;
		recOn = 0;
		recArm = 0;
		recLatched = 0;
		recClosing = 0;
		playOn = 0;
		odubOn = 0;
		odubArm = 0;
		odubLive = 0;
		multOn = 0;
		insOn = 0;
		swapOn = 0;
		swapArmed = 0;
	}

	void fromJson(json_t* rootJ) override {
		Module::fromJson(rootJ);
		// Paste and duplicate copy the param blob after the module is built.
		// fromJson applies that blob, then dataFromJson. Disarm again so a
		// param restore cannot leave Multiply or Insert running.
		disarmRecording();
		json_t* data = json_object_get(rootJ, "data");
		if (data) {
			json_t* rev = json_object_get(data, "rev");
			if (rev)
				params[FN_REV].setValue(json_integer_value(rev) ? 1.f : 0.f);
		}
	}

	void dataFromJson(json_t* root) override {
		json_t* t = json_object_get(root, "tab");
		if (t)
			tab = (int)json_integer_value(t);
		tab = clamp(tab, 0, 2);
		json_t* s = json_object_get(root, "sumMono");
		if (s)
			sumMono = json_is_true(s);
		json_t* gs = json_object_get(root, "gateStopsAtEnd");
		if (gs)
			gateStopsAtEnd = json_is_true(gs);
		json_t* cdb = json_object_get(root, "cropDb");
		if (cdb)
			cropThresholdDb = (float)json_number_value(cdb);
		json_t* ip = json_object_get(root, "interp");
		if (ip)
			interp = json_integer_value(ip) ? 1 : 0;
		clearZones();
		zoneCount = 0;
		json_t* zc = json_object_get(root, "zoneCount");
		json_t* za = json_object_get(root, "zones");
		if (zc)
			zoneCount = clamp((int)json_integer_value(zc), 0, kSamplerZones);
		if (za) {
			int n = (int)json_array_size(za);
			if (n > kSamplerZones)
				n = kSamplerZones;
			for (int i = 0; i < n; i++) {
				json_t* z = json_array_get(za, i);
				if (!z)
					continue;
				json_t* f;
				f = json_object_get(z, "on");
				if (f) zones[i].enabled = json_integer_value(f) ? 1 : 0;
				f = json_object_get(z, "keyLo");
				if (f) zones[i].keyLo = clamp((int)json_integer_value(f), 0, 127);
				f = json_object_get(z, "keyHi");
				if (f) zones[i].keyHi = clamp((int)json_integer_value(f), 0, 127);
				if (zones[i].keyLo > zones[i].keyHi) {
					int swapKeys = zones[i].keyLo;
					zones[i].keyLo = zones[i].keyHi;
					zones[i].keyHi = swapKeys;
				}
				f = json_object_get(z, "velLo");
				if (f) zones[i].velLo = clamp((float)json_number_value(f), 0.f, 10.f);
				f = json_object_get(z, "velHi");
				if (f) zones[i].velHi = clamp((float)json_number_value(f), 0.f, 10.f);
				f = json_object_get(z, "root");
				if (f) zones[i].root = clamp((int)json_integer_value(f), 0, 127);
				f = json_object_get(z, "track");
				if (f) zones[i].track = json_integer_value(f) ? 1 : 0;
				f = json_object_get(z, "layerLo");
				if (f) zones[i].layerLo = (float)json_number_value(f);
				f = json_object_get(z, "layerHi");
				if (f) zones[i].layerHi = (float)json_number_value(f);
				f = json_object_get(z, "layerGain");
				if (f) zones[i].layerGain = clamp((float)json_number_value(f), 0.f, 1.f);
			}
		}
		json_t* cv = json_object_get(root, "cvAssign");
		if (cv) {
			for (int i = 0; i < kCvCount; i++) {
				int v = (int)json_integer_value(json_array_get(cv, i));
				if (v < -1 || (v >= NUM_PARAMS && v != kTargetVelocity && v != kTargetPhasor && v != kTargetRedo && v != kTargetDivide && v != kTargetMultiply))
					v = -1;
				cvAssign[i] = v;
			}
		}
		jsonAudio = 0;
		json_t* audio = json_object_get(root, "audio");
		if (audio) {
			for (int b = 0; b < 2 && b < (int)json_array_size(audio); b++) {
				json_t* one = json_array_get(audio, b);
				if (!one)
					continue;
				std::vector<float> left;
				std::vector<float> right;
				bool queued = false;
				if (samplerBufferFromJson(one, left, right) && !left.empty()) {
					SamplerTake* take = samplerTakeFromFrames(b, left, right);
					if (take) {
						quietLoadBits.fetch_or(1 << b);
						SamplerTake* expected = 0;
						if (store.loadSlot[b].compare_exchange_strong(expected, take))
							queued = true;
						else {
							quietLoadBits.fetch_and(~(1 << b));
							samplerReleaseTake(take);
						}
					}
				}
				json_t* path = json_object_get(one, "path");
				if (path && json_is_string(path))
					setPathChars(b, json_string_value(path));
				if (!queued && path && json_is_string(path)) {
					requestLoad(b, loadedPath[b], false);
					if (loadThread.joinable())
						loadThread.join();
				}
				json_t* beats = json_object_get(one, "beats");
				int nb = beats ? (int)json_integer_value(beats) : 0;
				if (nb < 0)
					nb = 0;
				if (nb > 8192)
					nb = 8192;
				beatLen[b].store(nb);
				jsonAudio |= 1 << b;
			}
		}
		json_t* fitL = json_object_get(root, "fitLength");
		if (fitL)
			fitLength.store((int)json_integer_value(fitL));
		else
			fitLength.store(0);
		json_t* fitM = json_object_get(root, "fitMode");
		if (fitM)
			fitMode.store(json_integer_value(fitM) ? 1 : 0);
		else
			fitMode.store(0);
		json_t* ratioJ = json_object_get(root, "multiplyRatio");
		if (ratioJ) {
			int r = (int)json_integer_value(ratioJ);
			if (r < 2)
				r = 2;
			if (r > 4)
				r = 4;
			multiplyRatio = r;
		}
		else
			multiplyRatio = 2;
		json_t* afterJ = json_object_get(root, "afterRecord");
		if (afterJ) {
			int r = (int)json_integer_value(afterJ);
			if (r < 0)
				r = 0;
			if (r > 2)
				r = 2;
			afterRecord = r;
		}
		else
			afterRecord = 0;
		json_t* bgJ = json_object_get(root, "bgRecord");
		if (bgJ) {
			int r = (int)json_integer_value(bgJ);
			if (r < 0)
				r = 0;
			if (r > 2)
				r = 2;
			bgRecord = r;
		}
		else
			bgRecord = 0;
		json_t* dynJ = json_object_get(root, "dynReleaseMs");
		if (dynJ) {
			int r = (int)json_integer_value(dynJ);
			if (r != 50 && r != 100 && r != 200 && r != 400)
				r = 400;
			dynReleaseMs = r;
		}
		else
			dynReleaseMs = 400;
		json_t* spbJ = json_object_get(root, "syncSpb");
		if (spbJ) {
			double spb = json_number_value(spbJ);
			if (spb > 1.0 && spb < 192000.0 * 2.0) {
				tempoSpb = spb;
				tempoLive = 1;
				int period = (int)(spb + 0.5);
				if (period < 2)
					period = 2;
				clockPeriod = period - 1;
				for (int i = 0; i < 4; i++)
					clockAvg[i] = period;
				clockAvgN = 4;
				clockAvgPos = 0;
				clockTimer = 0;
				fitAvgSeen = -1.0;
				fitMul = 1.0;
				syncPrime = 1;
			}
		}
		disarmRecording();
		json_t* rev = json_object_get(root, "rev");
		if (rev)
			params[FN_REV].setValue(json_integer_value(rev) ? 1.f : 0.f);
		json_t* act = json_object_get(root, "active");
		if (act)
			store.active = json_integer_value(act) ? 1 : 0;
		monitorMix = 0.f;
		recOn = 0;
		playOn = 0;
	}

	int getCvTarget(int which) const {
		if (which < 0 || which >= kCvCount)
			return -1;
		return cvAssign[which].load(std::memory_order_acquire);
	}

	void setCvTarget(int which, int id) {
		if (which < 0 || which >= kCvCount)
			return;
		cvAssign[which].store(id, std::memory_order_release);
		refreshCvPorts();
	}

	std::string cvTargetName(int which) const {
		int a = getCvTarget(which);
		if (a == kTargetVelocity)
			return "Velocity";
		if (a == kTargetPhasor)
			return "Phasor";
		if (a == kTargetDivide)
			return "Divide";
		if (a == kTargetMultiply)
			return "Multiply";
		if (a >= 0 && a < CV_ATTEN1 && paramQuantities[a])
			return paramQuantities[a]->name;
		return "Unassigned";
	}

	void refreshCvPorts() {
		for (int i = 0; i < kCvCount; i++) {
			int id = CV1_INPUT + i;
			std::string name = string::f("CV %d", i + 1);
			std::string desc = "Unassigned";
			int a = getCvTarget(i);
			if (a == kTargetVelocity) {
				desc = "Velocity";
			}
			else if (a == kTargetPhasor) {
				desc = "Playhead position, 0 to 10 V. Trim does not scale this.";
			}
			else if (a == kTargetDivide) {
				desc = "Divide";
			}
			else if (a == kTargetMultiply) {
				desc = "Multiply";
			}
			else if (a >= 0 && a < CV_ATTEN1 && paramQuantities[a]) {
				desc = paramQuantities[a]->name;
			}
			inputInfos[id]->name = name;
			inputInfos[id]->description = desc;
		}
	}

	int recordCap(float sampleRate) const {
		double cap = 120.0 * (double)sampleRate;
		if (cap > (double)kRecordCapFrames)
			cap = (double)kRecordCapFrames;
		int pages = kMaxPages * kPageFrames;
		if (cap > (double)pages)
			cap = (double)pages;
		return (int)cap;
	}

	float cvOffset(int paramId, float span) {
		float add = 0.f;
		for (int i = 0; i < kCvCount; i++) {
			if (cvAssign[i] != paramId || !inputs[CV1_INPUT + i].isConnected())
				continue;
			float volts = inputs[CV1_INPUT + i].getVoltageSum();
			if (!samplerFinite(volts))
				continue;
			add += params[CV_ATTEN1 + i].getValue() * 0.1f * volts * span;
		}
		return add;
	}

	// Knob plus CV, clamped the same way the audio rate is, before the
	// near-1 snap. The waveform caption prints this, including 1.00x.
	float effectiveSpeed() {
		float speed = params[PLAY_SPEED].getValue() + cvOffset(PLAY_SPEED, 4.f);
		if (speed > 8.f)
			speed = 8.f;
		if (speed < -8.f)
			speed = -8.f;
		return speed;
	}

	void beginSwapTo(int target, int fadeFrames) {
		if (target < 0 || target > 1 || target == store.active)
			return;
		int slot = historyOpen(-2, kHistSwap, "XFX Sampler swap");
		swapBuffer = store.active;
		swapLen = store.length(swapBuffer);
		for (int c = 0; c < kSamplerVoices; c++) {
			// Tape's phase is already the next read. Other engines' phase is the
			// time clock, not the sample that was sounding, so hold that sample.
			swapPhase[c] = (swapEngine == 0) ? voices[c].phase : (voices[c].readValid ? voices[c].readPos : voices[c].phase);
			swapHoldL[c] = voices[c].lastL;
			swapHoldR[c] = voices[c].lastR;
		}
		store.active = target;
		if (fadeFrames < 1)
			fadeFrames = 1;
		swapTotal = fadeFrames;
		swapLeft = fadeFrames;
		loopClock = 0.0;
		armSeek = 1;
		for (int c = 0; c < kSamplerVoices; c++)
			voices[c].phase = 0.0;
		historyClose(slot);
	}

	void beginSwap(int fadeFrames) {
		beginSwapTo(store.active ? 0 : 1, fadeFrames);
	}

	void cancelArmedSwap() {
		swapArmed = 0;
		swapOn = 0;
		params[FN_SWAP].setValue(0.f);
	}

	// Keep the note that is still sounding on a free voice and run it through
	// Release. The channel voice is then free to start the new gate.
	int parkRelease(int from, int numChannels) {
		if (from < 0 || from >= kSamplerVoices)
			return -1;
		SamplerVoice& src = voices[from];
		if (src.envStage == 0 || src.env <= 1e-4f)
			return -1;
		if (numChannels >= kSamplerVoices)
			return -1;
		int slot = -1;
		for (int i = kSamplerVoices - 1; i >= numChannels; i--) {
			if (voices[i].envStage == 0) {
				slot = i;
				break;
			}
		}
		if (slot < 0)
			return -1;
		voices[slot] = src;
		voices[slot].envStage = 3;
		voices[slot].seek = 0;
		voices[slot].gateWas = 0;
		voices[slot].tailLeft = 0;
		return slot;
	}

	~XFXSamplerModule() override {
		histAlive = 0;
		for (size_t i = 0; i < liveHist.size(); i++) {
			if (liveHist[i])
				liveHist[i]->owner = NULL;
		}
		liveHist.clear();
		abortOpenEdits();
		for (int i = 0; i < kSamplerHistSlots; i++) {
			int st = hist[i].state.load();
			if (st == 1 || st == 2 || st == 4) {
				dropHistSlot(hist[i]);
				hist[i].state.store(0);
			}
		}
		for (size_t i = 0; i < parked.size(); i++)
			delete parked[i];
		parked.clear();
		ioStop.store(1);
		if (loadThread.joinable())
			loadThread.join();
		if (saveThread.joinable())
			saveThread.join();
	}

	void divideLoop(int denom) {
		int buffer = store.active;
		int len = store.length(buffer);
		requestDivide = 0;
		if (denom < 2)
			denom = 2;
		if (denom > 4)
			denom = 4;
		if (len < denom * 2)
			return;
		int part = len / denom;
		if (part < 2)
			return;
		bufferEdit = 1;
		armSeam(32);
		int slot = historyOpen(buffer, kHistDivide, "XFX Sampler divide");
		int head = (int)loopClock;
		if (head < 0)
			head = 0;
		if (head >= len)
			head = len - 1;
		int slice = head / part;
		if (slice >= denom)
			slice = denom - 1;
		int start = slice * part;
		baseLen = 0;
		if (slot >= 0) {
			hist[slot].cropKeep = part;
			hist[slot].cropFade = 0;
			hist[slot].cropStart = start;
			hist[slot].oldFrames = len;
		}
		if (start > 0) {
			store.setOrigin(buffer, store.origin[buffer] + start);
			loopClock = (double)(head - start);
			if (loopClock < 0.0)
				loopClock = 0.0;
		}
		store.setLength(buffer, part);
		scaleBeats(buffer, len, part);
		if (slot >= 0)
			historyClose(slot);
	}

	// Repeat the current buffer in place. The original prefix is left untouched
	// so undo only has to drop the added frames. Each new copy starts with a
	// short crossfade from the sample that ended the previous copy.
	void multiplyLoop(int times) {
		int buffer = store.active;
		int len = store.length(buffer);
		requestMultiply = 0;
		if (times < 2)
			times = 2;
		if (times > 4)
			times = 4;
		if (len < 2)
			return;
		float rate = sampleRateHeld > 0 ? (float)sampleRateHeld : 48000.f;
		int cap = recordCap(rate);
		while (times > 1 && (long long)len * (long long)times > (long long)cap)
			times--;
		if (times < 2)
			return;
		bufferEdit = 1;
		int fade = (int)(0.008f * rate + 0.5f);
		if (fade < 8)
			fade = 8;
		if (fade > len / 4)
			fade = len / 4;
		if (fade < 1)
			fade = 1;
		armSeam(32);
		int slot = historyOpen(buffer, kHistMultiply, "XFX Sampler multiply");
		std::vector<float> left((size_t)len);
		std::vector<float> right((size_t)len);
		for (int i = 0; i < len; i++)
			store.read(buffer, i, left[(size_t)i], right[(size_t)i]);
		for (int copy = 1; copy < times; copy++) {
			int boundary = copy * len;
			for (int i = 0; i < len; i++) {
				float l = left[(size_t)i];
				float r = right[(size_t)i];
				if (i < fade) {
					float u = (float)i / (float)fade;
					float wTail = std::sqrt(1.f - u);
					float wHead = std::sqrt(u);
					float norm = wTail + wHead;
					int tail = len - 1 - i;
					if (tail < 0)
						tail = 0;
					l = (left[(size_t)tail] * wTail + left[(size_t)i] * wHead) / norm;
					r = (right[(size_t)tail] * wTail + right[(size_t)i] * wHead) / norm;
				}
				store.write(buffer, boundary + i, l, r);
			}
		}
		store.setLength(buffer, len * times);
		scaleBeats(buffer, len, len * times);
		if (slot >= 0)
			historyClose(slot);
	}

	void finishRecording() {
		recLatched = 0;
		recArm = 0;
		recClosing = 0;
		recOn = 0;
		setLatch(FN_REC, 0.f);
		commitRecordedBeats(false);
		if (recHist >= 0) {
			historyClose(recHist);
			recHist = -1;
		}
		followRecord();
		armBackgroundSwap();
	}

	void armBackgroundSwap() {
		if (bgRecord != 1 || !recAway)
			return;
		swapArmed = 1;
		swapOn = 1;
		autoSwapQuant = (params[LOOP_QUANTIZE].getValue() > 0.5f && clockPeriod > 0) ? 1 : 0;
		setLatch(FN_SWAP, 1.f);
	}

	void clearBuffers(int which) {
		// which 1 clears the active slot, 2 clears A and B. Preferences stay.
		int first = which == 2 ? 0 : store.active;
		int last = which == 2 ? 1 : store.active;
		for (int b = first; b <= last; b++) {
			if (store.length(b) < 1)
				continue;
			int slot = historyOpen(b, kHistRecord, b == 0 ? "XFX Sampler clear A" : "XFX Sampler clear B");
			if (slot >= 0)
				hist[slot].cleared = 1;
			store.clear(b);
			beatLen[b].store(0);
			if (slot >= 0)
				historyClose(slot);
		}
		if (which == 2 || first == store.active) {
			loopClock = 0.0;
			armSeek = 1;
			bufferEdit = 1;
		}
	}

	void rebaseAfterCrop(int cut, int newLen, int oldOrigin, int oldWin) {
		if (newLen < 2)
			return;
		double span = (double)(oldWin > 1 ? oldWin : newLen);
		auto shift = [&](double pos) {
			while (pos >= span)
				pos -= span;
			while (pos < 0.0)
				pos += span;
			pos = (double)oldOrigin + pos - (double)cut;
			if (pos < 0.0)
				pos = 0.0;
			while (pos >= (double)newLen)
				pos -= (double)newLen;
			return pos;
		};
		for (int c = 0; c < kSamplerVoices; c++) {
			voices[c].phase = shift(voices[c].phase);
			voices[c].analysis = shift(voices[c].analysis);
			voices[c].stretchOrigin = shift(voices[c].stretchOrigin);
			voices[c].stretchPrevOrigin = shift(voices[c].stretchPrevOrigin);
			voices[c].readPos = shift(voices[c].readPos);
			voices[c].grainScanPos = shift(voices[c].grainScanPos);
			for (int g = 0; g < kSamplerGrains; g++)
				voices[c].grainPos[g] = shift(voices[c].grainPos[g]);
		}
		loopClock = shift(loopClock);
		bufferEdit = 1;
		lastWinOrigin = 0;
		lastWinLen = newLen;
		armSeam(32);
	}

	// A take that was not recorded onto the other slot can start the new
	// audio. Play rises once, so a loop seeks to Start a single time and a
	// one-shot gets one gate rise. Overdub waits for that seek.
	void followRecord() {
		if (recAway || afterRecord <= 0)
			return;
		setLatch(FN_PLAY, 1.f);
		if (afterRecord >= 2)
			setLatch(FN_ODUB, 1.f);
	}

	void finishInsert() {
		int buffer = store.active;
		if (insertAdded < 1 || insertBase < 1 || insertAt < 0 || insertAt > insertBase)
			return;
		int head = insertAt;
		int added = insertAdded;
		int oldLen = insertBase;
		int newLen = oldLen + added;
		int oldOrigin = 0;
		int oldWin = oldLen;
		playbackWindow(oldLen, oldOrigin, oldWin);
		int newOrigin = 0;
		int newWin = newLen;
		playbackWindow(newLen, newOrigin, newWin);
		// The capture grew the store past the loop the voice is still reading.
		// Once those frames are spliced in, a position at or past the join
		// moves forward by the inserted length so the voice stays on the
		// sample it was sounding.
		auto shiftPos = [&](double pos) {
			double span = (double)oldWin;
			if (span < 1.0)
				span = 1.0;
			while (pos >= span)
				pos -= span;
			while (pos < 0.0)
				pos += span;
			double bufPos = (double)oldOrigin + pos;
			if (bufPos >= (double)head)
				bufPos += (double)added;
			double rel = bufPos - (double)newOrigin;
			double nspan = (double)newWin;
			if (nspan < 1.0)
				return rel;
			while (rel >= nspan)
				rel -= nspan;
			while (rel < 0.0)
				rel += nspan;
			return rel;
		};
		for (int c = 0; c < kSamplerVoices; c++) {
			voices[c].phase = shiftPos(voices[c].phase);
			voices[c].analysis = shiftPos(voices[c].analysis);
			voices[c].stretchOrigin = shiftPos(voices[c].stretchOrigin);
			voices[c].stretchPrevOrigin = shiftPos(voices[c].stretchPrevOrigin);
			voices[c].readPos = shiftPos(voices[c].readPos);
			voices[c].grainScanPos = shiftPos(voices[c].grainScanPos);
			for (int g = 0; g < kSamplerGrains; g++)
				voices[c].grainPos[g] = shiftPos(voices[c].grainPos[g]);
		}
		if (loopClock >= (double)head)
			loopClock += (double)added;
		while (loopClock >= (double)newLen)
			loopClock -= (double)newLen;
		while (loopClock < 0.0)
			loopClock += (double)newLen;
		int src = store.origin[buffer] + oldLen;
		int base = store.origin[buffer];
		// setLength bumps the generation. This is the same take, not a restart.
		bufferEdit = 1;
		store.setLength(buffer, newLen);
		scaleBeats(buffer, oldLen, newLen);
		store.armInsert(buffer, head, added, src, base);
		int fade = 0;
		if (added >= 8) {
			float rate = sampleRateHeld > 0 ? (float)sampleRateHeld : 48000.f;
			fade = (int)(0.004f * rate + 0.5f);
			if (fade < 8)
				fade = 8;
			if (fade > added / 4)
				fade = added / 4;
		}
		if (fade >= 1) {
			std::vector<float> insL((size_t)added);
			std::vector<float> insR((size_t)added);
			for (int i = 0; i < added; i++)
				store.read(buffer, head + i, insL[(size_t)i], insR[(size_t)i]);
			auto blend = [&](int logical, float nearL, float nearR, float farL, float farR, float towardFar) {
				float wFar = std::sqrt(towardFar);
				float wNear = std::sqrt(1.f - towardFar);
				float norm = wNear + wFar;
				store.write(buffer, logical, (nearL * wNear + farL * wFar) / norm, (nearR * wNear + farR * wFar) / norm);
			};
			int before = head > 0 ? head - 1 : newLen - 1;
			int after = head + added < newLen ? head + added : 0;
			float beforeL = 0.f, beforeR = 0.f, afterL = 0.f, afterR = 0.f;
			store.read(buffer, before, beforeL, beforeR);
			store.read(buffer, after, afterL, afterR);
			for (int i = 0; i < fade; i++) {
				float u = (float)i / (float)fade;
				blend(head + i, beforeL, beforeR, insL[(size_t)i], insR[(size_t)i], u);
				int j = added - 1 - i;
				blend(head + j, afterL, afterR, insL[(size_t)j], insR[(size_t)j], u);
			}
		}
		baseLen = 0;
	}

	void armSeam(int frames) {
		if (frames < 8)
			frames = 8;
		seamTotal = frames;
		seamBuffer = store.active;
		seamLen = store.length(store.active);
		for (int c = 0; c < kSamplerVoices; c++) {
			seamHoldL[c] = voices[c].lastL;
			seamHoldR[c] = voices[c].lastR;
		}
		int base = lastWinOrigin >= 0 ? lastWinOrigin : 0;
		for (int c = 0; c < kSamplerVoices; c++)
			seamPhase[c] = voices[c].phase + (double)base;
		seamLeft = frames;
	}

	// phase is a count of samples from the start of the window. Moving Start
	// changes that origin, so a held phase would slide through the buffer.
	// With Fit off, keep the absolute sample. A position that lands outside
	// the new window wraps to Start (or End, in reverse) instead of being
	// dragged. Returns whether any voice had to wrap.
	bool holdPlayhead(int oldOrigin, int oldWin, int origin, int win, bool looping, bool reverse, int engine) {
		if (oldWin < 2 || win < 2)
			return false;
		bool wrapped = false;
		for (int c = 0; c < kSamplerVoices; c++) {
			auto norm = [&](double pos, int span) {
				double s = (double)span;
				if (s < 1.0)
					return 0.0;
				while (pos >= s)
					pos -= s;
				while (pos < 0.0)
					pos += s;
				return pos;
			};
			// Tape follows phase. Resample follows its time cursor. Granular
			// follows the scan, which is what the display reads back.
			double oldPhase = voices[c].phase;
			if (engine == 1)
				oldPhase = voices[c].analysis;
			else if (engine == 2)
				oldPhase = voices[c].grainScanPos;
			oldPhase = norm(oldPhase, oldWin);
			double abs = (double)oldOrigin + oldPhase;
			double start = (double)origin;
			double end = start + (double)win;
			double newPhase;
			bool left = false;
			if (abs >= start && abs < end)
				newPhase = abs - start;
			else {
				left = true;
				if (!looping)
					newPhase = abs < start ? 0.0 : (double)win - 1.0;
				else
					newPhase = reverse ? (double)win - 1.0 : 0.0;
			}
			double delta = newPhase - oldPhase;
			auto shift = [&](double pos) {
				pos = norm(pos, oldWin) + delta;
				if (pos < 0.0 || pos >= (double)win)
					pos = newPhase;
				return pos;
			};
			voices[c].phase = newPhase;
			voices[c].analysis = shift(voices[c].analysis);
			voices[c].stretchOrigin = shift(voices[c].stretchOrigin);
			voices[c].stretchPrevOrigin = shift(voices[c].stretchPrevOrigin);
			voices[c].readPos = shift(voices[c].readPos);
			voices[c].grainScanPos = shift(voices[c].grainScanPos);
			for (int g = 0; g < kSamplerGrains; g++)
				voices[c].grainPos[g] = shift(voices[c].grainPos[g]);
			if (!left)
				continue;
			wrapped = true;
			voices[c].stretchHasPrev = 0;
			voices[c].stretchAge = 0;
			voices[c].alignOn = 0;
			voices[c].alignReady = 0;
			for (int g = 0; g < kSamplerGrains; g++)
				voices[c].grainAge[g] = voices[c].grainLen[g];
		}
		return wrapped;
	}

	void ensureSaveThread() {
		if (saveThread.joinable())
			return;
		saveThread = std::thread([this]() {
			while (!ioStop.load()) {
				SamplerSnapshot* snap = store.saveInbox.exchange(0);
				if (!snap) {
					std::this_thread::sleep_for(std::chrono::milliseconds(5));
					continue;
				}
				samplerWriteSnapshot(*snap);
				store.savesFinished.fetch_add(1);
				store.saveRelease.store(snap);
			}
		});
	}

	void requestLoad(int buffer, const std::string& path, bool user = true) {
		if (buffer < 0 || buffer > 1)
			return;
		if (loadBusy.exchange(1))
			return;
		if (loadThread.joinable())
			loadThread.join();
		setPathChars(buffer, path);
		if (user) {
			quietLoadBits.fetch_and(~(1 << buffer));
			userLoadBits.fetch_or(1 << buffer);
		}
		else {
			userLoadBits.fetch_and(~(1 << buffer));
			quietLoadBits.fetch_or(1 << buffer);
		}
		loadThread = std::thread([this, buffer, path]() {
			std::vector<float> left;
			std::vector<float> right;
			int rate = sampleRateHeld > 0 ? sampleRateHeld : 48000;
			if (APP && APP->engine) {
				float engineRate = APP->engine->getSampleRate();
				if (engineRate > 1000.f)
					rate = (int)(engineRate + 0.5f);
			}
			int cap = recordCap((float)rate);
			bool queued = false;
			if (samplerDecodeWav(path.c_str(), rate, cap, left, right)) {
				SamplerTake* take = samplerTakeFromFrames(buffer, left, right);
				if (take) {
					SamplerTake* expected = 0;
					if (store.loadSlot[buffer].compare_exchange_strong(expected, take))
						queued = true;
					else {
						for (int i = 0; i < take->ownedCount; i++) {
							delete[] take->owned[i]->left;
							delete[] take->owned[i]->right;
							delete take->owned[i];
						}
						delete take;
					}
				}
			}
			if (!queued) {
				userLoadBits.fetch_and(~(1 << buffer));
				quietLoadBits.fetch_and(~(1 << buffer));
			}
			loadBusy.store(0);
		});
	}

	void requestSave(int buffer, const std::string& path) {
		{
			std::lock_guard<std::mutex> lock(ioMu);
			armedSaveBuffer = buffer;
			std::snprintf(armedSaveChars, sizeof(armedSaveChars), "%s", path.c_str());
		}
		saveArmed.store(1);
		ensureSaveThread();
	}

	void onSave(const SaveEvent& e) override {
		(void)e;
		std::string dir = patchDir;
		if (dir.empty()) {
			if (!APP || !APP->engine)
				return;
			try {
				dir = createPatchStorageDirectory();
			}
			catch (...) {
				return;
			}
		}
		ensureSaveThread();
		int rate = sampleRateHeld > 0 ? sampleRateHeld : 48000;
		if (APP && APP->engine) {
			float engineRate = APP->engine->getSampleRate();
			if (engineRate > 1000.f)
				rate = (int)(engineRate + 0.5f);
		}
		for (int b = 0; b < 2; b++) {
			if (!store.dirty[b].load() || store.length(b) < 1)
				continue;
			char path[512];
			std::snprintf(path, sizeof(path), "%s/%s", dir.c_str(), b == 0 ? "bufferA.wav" : "bufferB.wav");
			{
				std::lock_guard<std::mutex> lock(ioMu);
				std::snprintf(armedSaveChars, sizeof(armedSaveChars), "%s", path);
				armedSaveBuffer = b;
			}
			saveArmed.store(1);
			int before = store.savesFinished.load();
			for (int spin = 0; spin < 2000 && store.savesFinished.load() == before; spin++) {
				if (!store.inProcess.load())
					store.publishSave(b, rate, path);
				if (store.savesFinished.load() != before)
					break;
				std::this_thread::sleep_for(std::chrono::milliseconds(1));
			}
			saveArmed.store(0);
		}
	}

	void onAdd(const AddEvent& e) override {
		(void)e;
		// fromJson can run before the module is in the engine. Clear the
		// latches again once Rack can store the value. Reverse is left as
		// dataFromJson set it.
		disarmRecording();
		std::string dir = patchDir;
		if (dir.empty()) {
			if (!APP || !APP->engine)
				return;
			try {
				dir = getPatchStorageDirectory();
			}
			catch (...) {
				return;
			}
		}
		if ((jsonAudio & 1) == 0)
			requestLoad(0, dir + "/bufferA.wav", false);
		if (loadThread.joinable())
			loadThread.join();
		if ((jsonAudio & 2) == 0)
			requestLoad(1, dir + "/bufferB.wav", false);
	}

	void onSampleRateChange(const SampleRateChangeEvent& e) override {
		int next = (int)(e.sampleRate + 0.5f);
		if (next > 0 && sampleRateHeld > 0 && next != sampleRateHeld) {
			for (int b = 0; b < 2; b++) {
				int n = store.length(b);
				if (n < 2)
					continue;
				std::vector<float> left((size_t)n);
				std::vector<float> right((size_t)n);
				for (int i = 0; i < n; i++)
					store.read(b, i, left[(size_t)i], right[(size_t)i]);
				samplerResampleVectors(left, right, sampleRateHeld, next);
				int cap = recordCap((float)next);
				if ((int)left.size() > cap) {
					left.resize((size_t)cap);
					right.resize((size_t)cap);
				}
				SamplerTake* take = samplerTakeFromFrames(b, left, right);
				if (!take)
					continue;
				store.skipEditHistory.store(1);
				store.installTake(take);
				store.skipEditHistory.store(0);
			}
		}
		if (next > 0)
			sampleRateHeld = next;
	}

	void process(const ProcessArgs& args) override {
		struct AudioScope {
			SamplerStore* store;
		explicit AudioScope(SamplerStore* s) : store(s) {
			store->inProcess.store(1);
			store->beginAudio();
		}
		~AudioScope() {
			store->endAudio();
			store->inProcess.store(0);
		}
		} audioScope(&store);
		enableFlushToZero();
		int loadHist[2] = {-1, -1};
		bool quietInstalled[2] = {false, false};
		for (int b = 0; b < 2; b++) {
			if (!store.loadSlot[b].load())
				continue;
			bool quiet = quietLoadBits.load() & (1 << b);
			bool user = !quiet && (userLoadBits.load() & (1 << b));
			quietLoadBits.fetch_and(~(1 << b));
			userLoadBits.fetch_and(~(1 << b));
			quietInstalled[b] = quiet || !user;
			if (user)
				beatLen[b].store(0);
			if (user)
				loadHist[b] = historyOpen(b, kHistLoad, "XFX Sampler load");
		}
		store.serviceHandoff();
		for (int b = 0; b < 2; b++) {
			if (loadHist[b] >= 0)
				historyClose(loadHist[b]);
			if (quietInstalled[b])
				store.dirty[b].store(0);
		}
		if (histSuppress.load())
			histSuppress.store(0);
		if (saveArmed.load()) {
			char path[512];
			int buffer = 0;
			{
				std::lock_guard<std::mutex> lock(ioMu);
				std::memcpy(path, armedSaveChars, sizeof(path));
				buffer = armedSaveBuffer;
			}
			path[sizeof(path) - 1] = 0;
			if (path[0])
				store.publishSave(buffer, sampleRateHeld > 0 ? sampleRateHeld : 48000, path);
			if (!store.saveInbox.load())
				saveArmed.store(0);
		}
		if (args.sampleRate > 0.f)
			sampleRateHeld = (int)(args.sampleRate + 0.5f);
		store.envSetRate(args.sampleRate);
		int pitchCh = inputs[VOCT_INPUT].channels;
		int gateCh = inputs[GATE_INPUT].channels;
		int velCh = inputs[VEL_INPUT].channels;
		int numChannels = samplerVoiceCount(samplerVoiceCount(pitchCh, gateCh), velCh);
		if (cropFlash > 0)
			cropFlash--;

		bool inL = inputs[IN_L_INPUT].isConnected();
		bool inR = inputs[IN_R_INPUT].isConnected();
		float L = inL ? inputs[IN_L_INPUT].getVoltageSum() : 0.f;
		float R = inR ? inputs[IN_R_INPUT].getVoltageSum() : 0.f;
		if (inL && !inR)
			R = L;
		if (inR && !inL)
			L = R;
		if (!samplerFinite(L))
			L = 0.f;
		if (!samplerFinite(R))
			R = 0.f;
		float dryL = L;
		float dryR = R;
		float inKnob = params[LOOP_INPUT].getValue();
		if (!inGainValid || inKnob != inGainKnob) {
			inGainKnob = inKnob;
			float inDb = -60.f + 72.f * inKnob;
			inGain = std::pow(10.f, inDb / 20.f);
			inGainValid = 1;
		}
		L *= 0.2f * inGain;
		R *= 0.2f * inGain;

		float sync = inputs[SYNC_INPUT].isConnected() ? inputs[SYNC_INPUT].getVoltage() : 0.f;
		if (!samplerFinite(sync))
			sync = 0.f;
		bool clockEdge = lastSync < 1.f && sync >= 1.f;
		if (clockEdge) {
			int minPeriod = (int)(0.015f * args.sampleRate);
			int maxPeriod = (int)(2.f * args.sampleRate);
			// A restored period is already the tempo. The time since this
			// process() started is not a beat, so the first edge only resets
			// the timer. The next edge is a full interval.
			if (syncPrime) {
				syncPrime = 0;
			}
			else if (clockTimer >= minPeriod && clockTimer <= maxPeriod) {
				clockPeriod = clockTimer;
				// The edge sample is not counted in clockTimer, so a beat is one sample longer.
				int spb = clockTimer + 1;
				clockAvg[clockAvgPos] = spb;
				clockAvgPos = (clockAvgPos + 1) & 3;
				if (clockAvgN < 4)
					clockAvgN++;
				double sum = 0.0;
				for (int i = 0; i < clockAvgN; i++)
					sum += (double)clockAvg[i];
				tempoSpb = sum / (double)clockAvgN;
				tempoLive = 1;
			}
			clockTimer = 0;
			beatCount++;
			loopBeat++;
			if (tempoLive) {
				syncBeat++;
				syncFrac = 0.0;
			}
		}
		else {
			clockTimer++;
			if (tempoLive && tempoSpb > 1.0) {
				syncFrac = (double)clockTimer / tempoSpb;
				if (syncFrac > 0.999)
					syncFrac = 0.999;
			}
		}
		lastSync = sync;

		if (inputs[REC_GATE_INPUT].isConnected()) {
			if (recGate.process(inputs[REC_GATE_INPUT].getVoltage(), 0.1f, 2.f))
				params[FN_REC].setValue(params[FN_REC].getValue() > 0.5f ? 0.f : 1.f);
		}
		int playMode = (int)(params[PLAY_MODE].getValue() + 0.5f);
		if (playMode < 0)
			playMode = 0;
		if (playMode > 3)
			playMode = 3;
		// One gate cable still toggles Loop, matching a mono patch. Several gate
		// channels each start and stop their own voice. Loop gated, not Loop,
		// treats the gate as a level.
		bool multiGate = inputs[GATE_INPUT].isConnected() && inputs[GATE_INPUT].channels > 1;
		bool becameLoop = playMode == kModeLoop && lastPlayMode != kModeLoop;
		if (playMode == kModeLoop && inputs[GATE_INPUT].isConnected() && !multiGate) {
			float gv = inputs[GATE_INPUT].getVoltage();
			if (!samplerFinite(gv))
				gv = 0.f;
			// The Schmitt trigger does not fire when it first sees a gate that is
			// already high. Entering Loop, including the first sample after load,
			// starts playback instead of waiting for a new rising edge.
			bool edge = playGate.process(gv, 0.1f, 2.f);
			if (becameLoop && gv >= 2.f)
				params[FN_PLAY].setValue(1.f);
			else if (edge)
				params[FN_PLAY].setValue(params[FN_PLAY].getValue() > 0.5f ? 0.f : 1.f);
		}

		int quantize = (int)(params[LOOP_QUANTIZE].getValue() + 0.5f);
		int mode = (int)(params[LOOP_REC_MODE].getValue() + 0.5f);
		int bars = (int)(params[LOOP_BARS].getValue() + 0.5f);
		if (bars < 1)
			bars = 1;
		bool recButton = params[FN_REC].getValue() > 0.5f;
		bool barOk = quantize < 2 || (loopBeat % bars) == 0;
		bool boundary = quantize <= 0 || clockPeriod <= 0 || (clockEdge && barOk);
		if (recButton && !recOn)
			recArm = 1;
		bool justLatched = false;
		if (recArm && !recLatched && boundary) {
			recLatched = 1;
			recArm = 0;
			recClosing = 0;
			loopBeat = 0;
			dynamicLive = 0;
			silenceRun = 0;
			punchIn = 0;
			bool playingLoop = playOn && store.length(store.active) >= 2;
			// Same-slot mode records into the buffer that is playing. The
			// default, and auto-swap, record onto the other slot.
			bool background = playingLoop && bgRecord != 2;
			if (background) {
				recBuffer = store.active ? 0 : 1;
				recAway = 1;
				if (recHist >= 0)
					historyAbort(recHist);
				recHist = historyOpen(recBuffer, kHistRecord, "XFX Sampler record");
				if (recHist >= 0)
					hist[recHist].cleared = 1;
				store.clearInsert(recBuffer);
				store.setOrigin(recBuffer, 0);
				store.setLength(recBuffer, 0);
			}
			else {
				recBuffer = store.active;
				recAway = 0;
				if (recHist >= 0)
					historyAbort(recHist);
				recHist = historyOpen(recBuffer, kHistRecord, "XFX Sampler record");
				// A stopped Dynamic take replaces the buffer. Appending onto
				// the old audio is what Fit length then played back as a
				// longer loop. New take already cleared. Punch-in keeps it.
				if (store.length(recBuffer) < 2 || mode == 0 || mode == 2) {
					if (recHist >= 0)
						hist[recHist].cleared = 1;
					store.clearInsert(recBuffer);
					store.setOrigin(recBuffer, 0);
					store.setLength(recBuffer, 0);
					loopClock = 0.0;
				}
			}
			justLatched = true;
		}
		if (justLatched) {
			// A cleared take learns its length from the clock. A punch into an
			// existing loop keeps the beat count it already has.
			bool cleared = recAway || store.length(recBuffer) < 2;
			recTrackBeats = cleared ? 1 : 0;
			recBeatEdges = 0;
			recBeatSync = inputs[SYNC_INPUT].isConnected() ? 1 : 0;
			if (recTrackBeats && recBuffer >= 0 && recBuffer <= 1)
				beatLen[recBuffer].store(0);
		}
		if (recLatched && !justLatched && recTrackBeats && recBeatSync && clockEdge)
			recBeatEdges++;
		if (recHist >= 0 && recLatched == 0 && recClosing == 0) {
			historyClose(recHist);
			recHist = -1;
		}
		if (!recButton && recOn) {
			if (quantize > 0 && clockPeriod > 0)
				recClosing = 1;
			else {
				recLatched = 0;
				recArm = 0;
				if (mode == 1)
					punchOutLeft = 32;
				commitRecordedBeats(false);
				followRecord();
				armBackgroundSwap();
			}
		}
		if (recClosing && boundary) {
			recLatched = 0;
			recClosing = 0;
			recArm = 0;
			if (mode == 1)
				punchOutLeft = 32;
			commitRecordedBeats(clockEdge != 0);
			followRecord();
			armBackgroundSwap();
		}
		if (!recButton && !recClosing)
			recArm = recLatched ? recArm : 0;
		recOn = recButton ? 1 : 0;

		int cap = recordCap(args.sampleRate);
		int len = store.length(store.active);
		int recLen = store.length(recBuffer);
		bool wantRec = recLatched != 0;
		if (wantRec && recBuffer >= 0 && recBuffer <= 1)
			pathClearBits.fetch_or(1 << recBuffer);
		if (mode == 2 && wantRec && !recAway) {
			float level = std::fabs(L) > std::fabs(R) ? std::fabs(L) : std::fabs(R);
			float db = -60.f + 60.f * params[LOOP_THRESHOLD].getValue();
			float thr = std::pow(10.f, db / 20.f);
			preL[prePos] = L;
			preR[prePos] = R;
			prePos++;
			if (prePos >= 960)
				prePos = 0;
			if (!dynamicLive) {
				if (level >= thr) {
					dynamicLive = 1;
					int preroll = (int)(0.02f * args.sampleRate);
					if (preroll > 960)
						preroll = 960;
					for (int i = preroll; i > 0; i--) {
						int idx = prePos - i;
						if (idx < 0)
							idx += 960;
						if (recLen < cap && store.write(recBuffer, recLen, preL[idx], preR[idx])) {
							if (recHist >= 0 && !hist[recHist].cleared)
								noteEditFrame(recHist, recLen);
							recLen++;
						}
					}
				}
			}
			else {
				if (level < thr) {
					silenceRun++;
					int silenceCap = (int)((float)dynReleaseMs * 0.001f * args.sampleRate);
					if (silenceCap < 1)
						silenceCap = 1;
					if (silenceRun > silenceCap)
						dynamicLive = 0;
				}
				else {
					silenceRun = 0;
				}
				if (dynamicLive && recLen < cap && store.write(recBuffer, recLen, L, R)) {
					if (recHist >= 0 && !hist[recHist].cleared)
						noteEditFrame(recHist, recLen);
					recLen++;
				}
			}
		}
		else if (wantRec && (recAway || recLen < 2 || mode == 0)) {
			if (recLen < cap && store.write(recBuffer, recLen, L, R)) {
				if (recHist >= 0 && !hist[recHist].cleared)
					noteEditFrame(recHist, recLen);
				recLen++;
			}
		}
		else if (wantRec && mode == 1 && len >= 2) {
			int at = (int)loopClock;
			if (at < 0)
				at = 0;
			if (at >= len)
				at = len - 1;
			float ol, orr;
			store.read(store.active, at, ol, orr);
			float gain = 1.f;
			if (punchIn < 32)
				gain = (float)punchIn / 32.f;
			if (punchOutLeft > 0) {
				gain = (float)punchOutLeft / 32.f;
				punchOutLeft--;
			}
			store.write(store.active, at, ol * (1.f - gain) + L * gain, orr * (1.f - gain) + R * gain);
			if (recHist >= 0 && !hist[recHist].cleared)
				noteEditFrame(recHist, at);
			if (punchIn < 32)
				punchIn++;
		}
		else if (punchOutLeft > 0 && len >= 2) {
			int at = (int)loopClock;
			if (at < 0)
				at = 0;
			if (at >= len)
				at = 0;
			float ol, orr;
			store.read(store.active, at, ol, orr);
			float gain = (float)punchOutLeft / 32.f;
			store.write(store.active, at, ol, orr);
			if (recHist >= 0 && !hist[recHist].cleared)
				noteEditFrame(recHist, at);
			(void)gain;
			punchOutLeft--;
		}

		// A new take, a dynamic take, and a take recorded onto the other slot
		// all grow the buffer. Punch-in writes inside the loop, so a loop that
		// is already at the cap stays armed. Hitting the cap ends the growing
		// take and turns REC off instead of leaving the button lit.
		bool growing = recAway || mode != 1;
		if (wantRec && recBuffer >= 0 && growing && store.length(recBuffer) >= cap)
			finishRecording();

		bool odub = params[FN_ODUB].getValue() > 0.5f;
		if (odub && !odubOn)
			odubArm = 1;
		if (!odub) {
			odubArm = 0;
			odubLive = 0;
		}
		// A take that just raised PLAY still has the old read position. Wait
		// one sample so the seek lands on Start before the first overdub write.
		bool playRising = params[FN_PLAY].getValue() > 0.5f && !playOn;
		if (odubArm && !odubLive && boundary && len >= 2 && !playRising) {
			if (odubHist >= 0)
				historyAbort(odubHist);
			odubHist = historyOpen(store.active, kHistOverdub, "XFX Sampler overdub");
			odubLive = 1;
			odubArm = 0;
			armSeam(32);
		}
		if (odubHist >= 0 && !odubLive) {
			historyClose(odubHist);
			odubHist = -1;
		}
		odubOn = odub ? 1 : 0;
		float feedback = params[LOOP_FEEDBACK].getValue() + cvOffset(LOOP_FEEDBACK, 1.f);
		if (feedback < 0.f)
			feedback = 0.f;
		if (feedback > 1.f)
			feedback = 1.f;
		if (odubLive && !wantRec && len >= 2) {
			int o = 0;
			int w = len;
			playbackWindow(len, o, w);
			int at = (int)loopClock;
			// Write on the sample that is sounding, not a separate clock that
			// walks the whole buffer from the start.
			if (voices[0].readValid && w >= 2) {
				double pos = voices[0].readPos;
				double span = (double)w;
				while (pos >= span)
					pos -= span;
				while (pos < 0.0)
					pos += span;
				at = o + (int)pos;
			}
			if (at < 0)
				at = 0;
			if (at >= len)
				at = 0;
			bool writeOdub = true;
			if (mode == 2) {
				float level = std::fabs(L) > std::fabs(R) ? std::fabs(L) : std::fabs(R);
				float db = -60.f + 60.f * params[LOOP_THRESHOLD].getValue();
				float thr = std::pow(10.f, db / 20.f);
				if (level >= thr) {
					dynamicLive = 1;
					silenceRun = 0;
				}
				else if (dynamicLive) {
					silenceRun++;
					int silenceCap = (int)((float)dynReleaseMs * 0.001f * args.sampleRate);
					if (silenceCap < 1)
						silenceCap = 1;
					if (silenceRun > silenceCap)
						dynamicLive = 0;
				}
				writeOdub = dynamicLive != 0;
			}
			if (writeOdub) {
				float ol, orr;
				store.read(store.active, at, ol, orr);
				store.write(store.active, at, ol * feedback + L, orr * feedback + R);
				noteEditFrame(odubHist, at);
			}
		}

		bool mult = params[FN_MULT].getValue() > 0.5f;
		if (mult && !multOn && len >= 2) {
			if (multHist >= 0)
				historyAbort(multHist);
			multHist = historyOpen(store.active, kHistMultiply, "XFX Sampler append");
			baseLen = len;
			multPos = len;
			armSeam(32);
		}
		if (mult && (baseLen < 2 || baseLen > len)) {
			baseLen = len;
			multPos = len;
		}
		if (multHist >= 0 && !mult) {
			scaleBeats(store.active, baseLen, store.length(store.active));
			historyClose(multHist);
			multHist = -1;
		}
		multOn = mult ? 1 : 0;
		if (mult && baseLen >= 2 && multPos < cap) {
			int src = multPos % baseLen;
			float ol, orr;
			store.read(store.active, src, ol, orr);
			if (store.write(store.active, multPos, ol * feedback + L, orr * feedback + R))
				multPos++;
			len = store.length(store.active);
		}

		bool ins = params[FN_INS].getValue() > 0.5f;
		if (ins && !insOn && len >= 2) {
			if (insHist >= 0)
				historyAbort(insHist);
			insHist = historyOpen(store.active, kHistInsert, "XFX Sampler insert");
			int o = 0;
			int w = len;
			playbackWindow(len, o, w);
			int at = (int)loopClock;
			// Splice where the loop is sounding. loopClock walks the whole
			// buffer and does not follow RESAMPLE, GRANULAR, or a Start offset.
			if (voices[0].readValid && w >= 2) {
				double pos = voices[0].readPos;
				double span = (double)w;
				while (pos >= span)
					pos -= span;
				while (pos < 0.0)
					pos += span;
				at = o + (int)pos;
			}
			if (at < 0)
				at = 0;
			if (at > len)
				at = len;
			insertAt = at;
			insertBase = len;
			insertAdded = 0;
		}
		if (ins && insertBase >= 1 && insertBase + insertAdded < cap) {
			if (store.write(store.active, insertBase + insertAdded, L, R))
				insertAdded++;
		}
		if (!ins && insOn) {
			if (insertAdded < 1)
				historyAbort(insHist);
			else {
				finishInsert();
				if (insHist >= 0) {
					hist[insHist].rangeLo = insertAt;
					historyClose(insHist);
				}
			}
			insHist = -1;
		}
		insOn = ins ? 1 : 0;

		if (requestDivide)
			divideLoop(requestDivide);
		if (requestMultiply)
			multiplyLoop(requestMultiply);

		for (int i = 0; i < kCvCount; i++) {
			int target = cvAssign[i];
			if (!inputs[CV1_INPUT + i].isConnected())
				continue;
			bool high = inputs[CV1_INPUT + i].getVoltage() >= 1.f;
			bool edge = high && !cvHigh[i];
			cvHigh[i] = high ? 1 : 0;
			if (!edge)
				continue;
			if (target == kTargetDivide)
				requestDivide = 2;
			else if (target == kTargetMultiply) {
				int times = multiplyRatio;
				if (times < 2)
					times = 2;
				if (times > 4)
					times = 4;
				requestMultiply = times;
			}
			else if (target >= FN_REC && target <= FN_SWAP && target != FN_UNDO) {
				if (target == FN_SWAP)
					params[target].setValue(1.f);
				else
					params[target].setValue(params[target].getValue() > 0.5f ? 0.f : 1.f);
			}
		}
		if (requestDivide)
			divideLoop(requestDivide);
		if (requestMultiply)
			multiplyLoop(requestMultiply);

		int play = params[FN_PLAY].getValue() > 0.5f ? 1 : 0;
		bool playStarted = play && !playOn;
		if (playStarted) {
			// A gate rise or PLAY starts at Start. The clock phase keeps
			// counting while the voice is idle, and it is not the read position.
			armSeek = 1;
			loopClock = 0.0;
			pongSign = 1;
		}
		playOn = play;

		len = store.length(store.active);
		// Samples captured for the splice sit past the old end until Insert
		// turns off. Leave them out of the loop so it does not play the
		// half-written tail.
		if (ins && insertBase >= 2 && len > insertBase)
			len = insertBase;
		int origin = 0;
		int win = len;
		if (len >= 2)
			playbackWindow(len, origin, win);
		bool wrapped = false;
		int direction = (int)(params[PLAY_DIRECTION].getValue() + 0.5f);
		// Leaving ping-pong forgets the reverse leg. The next ping-pong starts forward.
		if (direction != 2)
			pongSign = 1;
		int playSign = 1;
		if (params[FN_REV].getValue() > 0.5f)
			playSign = -playSign;
		if (direction == 1)
			playSign = -playSign;
		if (direction == 2)
			playSign *= pongSign;
		// Tempo fit is the choice of patching SYNC. It follows Loop and Loop
		// gated, including the PLAY transport. One-shot notes keep their pitch.
		bool fitLoop = playMode == kModeLoop || playMode == kModeLoopGate;
		int fitBeats = 0;
		bool fitActive = false;
		float fitTime = 1.f;
		if (fitLoop && inputs[SYNC_INPUT].isConnected() && tempoLive && tempoSpb > 1.0 && win >= 2) {
			fitBeats = resolvedBeats(store.active, win, tempoSpb);
			if (fitBeats > 0) {
				// The start-to-end region, not the whole buffer, lasts fitBeats clocks.
				double target = (double)win / ((double)fitBeats * tempoSpb);
				if (target < 1.0 / 64.0)
					target = 1.0 / 64.0;
				if (target > 8.0)
					target = 8.0;
				if (fitAvgSeen < 0.0) {
					fitMul = target;
					fitSlewLeft = 0;
				}
				else if (fitAvgSeen != tempoSpb) {
					fitSlewLeft = (int)(0.02 * args.sampleRate);
					if (fitSlewLeft < 1)
						fitSlewLeft = 1;
				}
				else if (fitSlewLeft > 0) {
					double tau = 0.02 * args.sampleRate;
					if (tau < 1.0)
						tau = 1.0;
					fitMul += (target - fitMul) * (1.0 - std::exp(-1.0 / tau));
					fitSlewLeft--;
					if (fitSlewLeft == 0)
						fitMul = target;
				}
				else {
					fitMul = target;
				}
				fitAvgSeen = tempoSpb;
				fitActive = true;
				fitTime = (float)fitMul;
			}
		}
		if (!fitActive) {
			fitMul = 1.0;
			fitAvgSeen = -1.0;
			fitSlewLeft = 0;
		}
		int loopSpan = len;
		if (fitActive && win >= 2)
			loopSpan = win;
		if (playMode == kModeLoop && play && len >= 2 && !mult) {
			double clockStep = (double)playSign;
			if (fitActive)
				clockStep *= fitMul;
			loopClock += clockStep;
			if (direction == 2) {
				if (loopClock >= (double)loopSpan || loopClock < 0.0) {
					if (loopClock >= (double)loopSpan)
						loopClock = 2.0 * (double)loopSpan - loopClock;
					else
						loopClock = -loopClock;
					if (loopClock < 0.0)
						loopClock = 0.0;
					if (loopClock >= (double)loopSpan)
						loopClock = (double)loopSpan - 1.0;
					pongSign = -pongSign;
					playSign = -playSign;
					wrapped = true;
				}
			}
			else {
				if (loopClock >= (double)loopSpan) {
					loopClock -= (double)loopSpan;
					wrapped = true;
				}
				if (loopClock < 0.0) {
					loopClock += (double)loopSpan;
					wrapped = true;
				}
			}
		}
		if (playSign != transportSign) {
			// A grain or stretch frame built on the old leg would keep playing that way.
			transportSign = playSign;
			for (int c = 0; c < kSamplerVoices; c++) {
				voices[c].stretchHasPrev = 0;
				voices[c].stretchAge = 0;
				voices[c].alignOn = 0;
				voices[c].alignReady = 0;
				for (int g = 0; g < kSamplerGrains; g++)
					voices[c].grainAge[g] = voices[c].grainLen[g];
			}
		}
		if (wrapped)
			trigLeft = (int)(0.005f * args.sampleRate);
		if (trigLeft < 0)
			trigLeft = 0;

		float fadeMs = std::pow(50.f, params[LOOP_FADE].getValue());
		if (fadeMs < 1.f)
			fadeMs = 1.f;
		if (fadeMs > 50.f)
			fadeMs = 50.f;
		int fadeFrames = (int)(fadeMs * 0.001f * args.sampleRate);
		if (fadeFrames < 1)
			fadeFrames = 1;
		int picked = bankPick.exchange(0, std::memory_order_acq_rel);
		if (picked == 1 || picked == 2) {
			int want = picked - 1;
			bool pending = swapArmed != 0 || params[FN_SWAP].getValue() > 0.5f;
			if (pending) {
				cancelArmedSwap();
				if (want != store.active) {
					int quick = (int)(0.015f * args.sampleRate);
					if (quick < 1)
						quick = 1;
					swapEngine = (int)(params[PLAY_ENGINE].getValue() + 0.5f);
					beginSwapTo(want, quick);
					len = store.length(store.active);
				}
			}
		}
		bool swapButton = params[FN_SWAP].getValue() > 0.5f;
		if (swapButton && !swapOn)
			swapArmed = 1;
		// Pressing SWAP again, while it is still waiting, cancels it.
		if (!swapButton && swapArmed)
			swapArmed = 0;
		swapOn = swapButton ? 1 : 0;
		bool sounding = playMode == kModeLoop && play;
		if (!sounding) {
			for (int c = 0; c < kSamplerVoices; c++) {
				if (voices[c].envStage != 0) {
					sounding = true;
					break;
				}
			}
		}
		// Loop waits for the sounding playhead to wrap. One-shot and Loop gated
		// do too, while a note is still running, so a gate does not cut the swap
		// the way a stopped transport does. Nothing playing swaps immediately.
		int useWrap = heardWrap;
		heardWrap = 0;
		bool didSwap = false;
		bool quantHold = autoSwapQuant && quantize > 0 && clockPeriod > 0 && !boundary;
		if (swapArmed && !quantHold && (useWrap || !sounding || len < 2)) {
			autoSwapQuant = 0;
			swapEngine = (int)(params[PLAY_ENGINE].getValue() + 0.5f);
			beginSwap(fadeFrames);
			swapArmed = 0;
			didSwap = true;
			params[FN_SWAP].setValue(0.f);
			swapOn = 0;
			swapPrevValid = 0;
			len = store.length(store.active);
		}
		float speed = params[PLAY_SPEED].getValue() + cvOffset(PLAY_SPEED, 4.f);
		if (std::fabs(speed - 1.f) < 0.02f)
			speed = 1.f;
		speed *= (float)playSign;
		if (speed > 8.f)
			speed = 8.f;
		if (speed < -8.f)
			speed = -8.f;
		float pitchKnob = params[PLAY_PITCH].getValue() + cvOffset(PLAY_PITCH, 48.f);

		float velCable[kSamplerVoices];
		int velChannels = 0;
		bool velAssigned = false;
		for (int i = 0; i < kCvCount; i++) {
			if (cvAssign[i] == kTargetVelocity && inputs[CV1_INPUT + i].isConnected()) {
				velAssigned = true;
				velChannels = inputs[CV1_INPUT + i].channels;
				for (int c = 0; c < kSamplerVoices; c++) {
					float v = channelVoltage(inputs[CV1_INPUT + i], c);
					if (!samplerFinite(v))
						v = 0.f;
					if (v < 0.f)
						v = 0.f;
					if (v > 10.f)
						v = 10.f;
					velCable[c] = v;
				}
			}
		}

		float startKnob = params[PLAY_START].getValue() + cvOffset(PLAY_START, 1.f);
		float lenKnob = params[PLAY_LENGTH].getValue() + cvOffset(PLAY_LENGTH, 1.f);
		if (startKnob < 0.f)
			startKnob = 0.f;
		if (startKnob > 1.f)
			startKnob = 1.f;
		if (lenKnob < 0.f)
			lenKnob = 0.f;
		if (lenKnob > 1.f)
			lenKnob = 1.f;
		int engine = (int)(params[PLAY_ENGINE].getValue() + 0.5f);
		if (engine < 0)
			engine = 0;
		if (engine > 2)
			engine = 2;
		int sliceNow = (int)(params[PLAY_SLICE].getValue() + 0.5f);
		bool sliceJumped = lastSlice >= 0 && sliceNow != lastSlice;
		bool windowMoved = lastWinOrigin >= 0 && lastWinLen >= 2 && (lastWinOrigin != origin || lastWinLen != win);
		// Fit keeps the phase in window units, because the region is the
		// timeline. Fit off keeps the absolute sample, so a moving Start or
		// Length does not drag the sound. A slice change is a real jump.
		if (windowMoved && !sliceJumped && !fitActive && !armSeek && win >= 2) {
			bool reverse = playSign < 0;
			bool looping = playMode == kModeLoop || playMode == kModeLoopGate;
			int oldOrigin = lastWinOrigin;
			double oldAbs[kSamplerVoices];
			for (int c = 0; c < kSamplerVoices; c++) {
				double pos = voices[c].phase;
				double span = (double)lastWinLen;
				while (pos >= span)
					pos -= span;
				while (pos < 0.0)
					pos += span;
				oldAbs[c] = (double)oldOrigin + pos;
			}
			bool wrapped = holdPlayhead(oldOrigin, lastWinLen, origin, win, looping, reverse, engine);
			if (wrapped && play && !wantRec) {
				int fade = (int)(0.008f * args.sampleRate + 0.5f);
				if (fade < 8)
					fade = 8;
				if (fade > win / 4)
					fade = win / 4;
				armSeam(fade);
				for (int c = 0; c < kSamplerVoices; c++)
					seamPhase[c] = oldAbs[c];
			}
		}
		else if ((windowMoved || sliceJumped) && play && !wantRec && lastWinLen >= 2)
			armSeam(32);
		lastWinOrigin = origin;
		lastWinLen = win;
		lastSlice = sliceNow;
		if (engine != lastEngine || playMode != lastPlayMode) {
			armSeek = 1;
			lastEngine = engine;
			lastPlayMode = playMode;
		}
		unsigned genNow = store.gen[store.active].load();
		if (genNow != heardGen) {
			heardGen = genNow;
			// Overdub, multiply, and punch-in write the buffer they are playing.
			// That bumps the edit counter. It is not a new take, so the playhead
			// stays where it is. A load or a clear still restarts.
			bool selfEdit = odubLive || multOn || (wantRec && !recAway) || bufferEdit || ins;
			if (!selfEdit)
				armSeek = 1;
		}
		bufferEdit = 0;
		float blur = params[GRAIN_BLUR].getValue() + cvOffset(GRAIN_BLUR, 1.f);
		if (blur < 0.f)
			blur = 0.f;
		if (blur > 1.f)
			blur = 1.f;
		bool phasorOn = false;
		float phasorVolt[kSamplerVoices];
		for (int c = 0; c < kSamplerVoices; c++)
			phasorVolt[c] = 0.f;
		for (int i = 0; i < kCvCount; i++) {
			if (cvAssign[i] != kTargetPhasor || !inputs[CV1_INPUT + i].isConnected())
				continue;
			phasorOn = true;
			for (int c = 0; c < kSamplerVoices; c++) {
				float v = channelVoltage(inputs[CV1_INPUT + i], c);
				if (!samplerFinite(v))
					v = 0.f;
				if (v < 0.f)
					v = 0.f;
				if (v > 10.f)
					v = 10.f;
				phasorVolt[c] = v;
			}
		}

		if (requestClear) {
			int which = requestClear;
			requestClear = 0;
			clearBuffers(which);
			len = store.length(store.active);
		}
		if (requestCrop) {
			requestCrop = 0;
			bool region = startKnob > 0.001f || lenKnob < 0.999f;
			if (region && len >= 2 && win >= 2 && (origin > 0 || win < len)) {
				int base = store.origin[store.active];
				int keptOrigin = origin;
				int keptWin = win;
				int slot = historyOpen(store.active, kHistCrop, "XFX Sampler crop");
				if (slot >= 0) {
					hist[slot].cropStart = origin;
					hist[slot].cropKeep = win;
					hist[slot].cropFade = 0;
				}
				store.setOrigin(store.active, base + origin);
				store.setLength(store.active, win);
				scaleBeats(store.active, len, win);
				if (slot >= 0) {
					hist[slot].playStart = params[PLAY_START].getValue();
					hist[slot].playLength = params[PLAY_LENGTH].getValue();
				}
				params[PLAY_START].setValue(0.f);
				params[PLAY_LENGTH].setValue(1.f);
				len = win;
				origin = 0;
				historyClose(slot);
				rebaseAfterCrop(keptOrigin, keptWin, keptOrigin, keptWin);
			}
			else if (!region && len >= 2) {
				float thr = std::pow(10.f, cropThresholdDb / 20.f);
				int first = -1;
				int last = -1;
				for (int i = 0; i < len; i++) {
					float sl = 0.f, sr = 0.f;
					store.read(store.active, i, sl, sr);
					float a = std::fabs(sl) > std::fabs(sr) ? std::fabs(sl) : std::fabs(sr);
					if (a >= thr) {
						if (first < 0)
							first = i;
						last = i;
					}
				}
				if (first >= 0) {
					int preroll = (int)(0.005f * args.sampleRate);
					if (preroll < 1)
						preroll = 1;
					int start = first - preroll;
					if (start < 0)
						start = 0;
					int end = last;
					int span = end - start + 1;
					if (span >= 2 && (start > 0 || end < len - 1)) {
						int fadeN = preroll;
						if (fadeN > span / 2)
							fadeN = span / 2;
						if (fadeN < 1)
							fadeN = 1;
						int slot = historyOpen(store.active, kHistCrop, "XFX Sampler crop");
						if (slot >= 0) {
							hist[slot].cropStart = start;
							hist[slot].cropKeep = span;
							hist[slot].cropFade = fadeN;
						}
						if (start > 0) {
							for (int i = 0; i < fadeN; i++) {
								float g = (float)(i + 1) / (float)fadeN;
								float sl = 0.f, sr = 0.f;
								store.read(store.active, start + i, sl, sr);
								store.write(store.active, start + i, sl * g, sr * g);
							}
						}
						if (end < len - 1) {
							for (int i = 0; i < fadeN; i++) {
								float g = (float)(i + 1) / (float)fadeN;
								float sl = 0.f, sr = 0.f;
								store.read(store.active, end - i, sl, sr);
								store.write(store.active, end - i, sl * g, sr * g);
							}
						}
						int base = store.origin[store.active];
						store.setOrigin(store.active, base + start);
						store.setLength(store.active, span);
						scaleBeats(store.active, len, span);
						if (slot >= 0) {
							hist[slot].playStart = params[PLAY_START].getValue();
							hist[slot].playLength = params[PLAY_LENGTH].getValue();
						}
						params[PLAY_START].setValue(0.f);
						params[PLAY_LENGTH].setValue(1.f);
						len = span;
						origin = 0;
						win = span;
						historyClose(slot);
						rebaseAfterCrop(start, span, lastWinOrigin >= 0 ? lastWinOrigin : 0, lastWinLen);
					}
				}
			}
		}

		int rootNote = (int)(params[PLAY_ROOT].getValue() + 0.5f);
		if (rootNote < 0)
			rootNote = 0;
		if (rootNote > 127)
			rootNote = 127;
		float atkP = params[SAMPLE_ATTACK].getValue();
		float relP = params[SAMPLE_RELEASE].getValue();
		if (atkP < 0.f)
			atkP = 0.f;
		if (atkP > 1.f)
			atkP = 1.f;
		if (relP < 0.f)
			relP = 0.f;
		if (relP > 1.f)
			relP = 1.f;
		float atkSec = 0.001f * std::pow(2000.f, atkP);
		float relSec = 0.002f * std::pow(2500.f, relP);
		int atkN = (int)(atkSec * args.sampleRate);
		int relN = (int)(relSec * args.sampleRate);
		if (atkN < 1)
			atkN = 1;
		if (relN < 1)
			relN = 1;
		// A polyphonic Loop release uses the Release knob, and never shorter
		// than the 15 ms declick used by the monitor crossfade.
		int polyRelN = relN;
		int declickN = (int)(0.015f * args.sampleRate + 0.5f);
		if (declickN < 1)
			declickN = 1;
		if (polyRelN < declickN)
			polyRelN = declickN;
		bool polyLoop = playMode == kModeLoop && multiGate;
		float velAmt = params[SAMPLE_VEL].getValue();
		if (velAmt < 0.f)
			velAmt = 0.f;
		if (velAmt > 1.f)
			velAmt = 1.f;

		int voiceLimit = numChannels;
		if (playMode != kModeLoop) {
			for (int c = numChannels; c < kSamplerVoices; c++) {
				if (voices[c].envStage != 0)
					voiceLimit = c + 1;
			}
		}

		float outL[kSamplerVoices];
		float outR[kSamplerVoices];
		float sumL = 0.f;
		float sumR = 0.f;
		bool jobRun[kSamplerVoices];
		bool jobGate[kSamplerVoices];
		float jobRate[kSamplerVoices];
		float jobSpeed[kSamplerVoices];
		float jobTime[kSamplerVoices];
		SamplerRender jobRender[kSamplerVoices];
		float jobL[kSamplerVoices];
		float jobR[kSamplerVoices];
		for (int c = 0; c < kSamplerVoices; c++) {
			outL[c] = 0.f;
			outR[c] = 0.f;
			jobRun[c] = false;
			jobGate[c] = false;
			jobRate[c] = 1.f;
			jobSpeed[c] = 1.f;
			jobTime[c] = 1.f;
			jobL[c] = 0.f;
			jobR[c] = 0.f;
		}
		for (int c = 0; c < voiceLimit; c++) {
			voices[c].readValid = 0;
			float volts = 0.f;
			if (inputs[VOCT_INPUT].isConnected())
				volts = channelVoltage(inputs[VOCT_INPUT], c);
			if (!samplerFinite(volts))
				volts = 0.f;
			int note = rootNote;
			if (inputs[VOCT_INPUT].isConnected())
				note = samplerNote(volts);
			bool gate = false;
			if (playMode != kModeLoop || multiGate) {
				if (c < numChannels && inputs[GATE_INPUT].isConnected()) {
					float gv = channelVoltage(inputs[GATE_INPUT], c);
					if (!samplerFinite(gv))
						gv = 0.f;
					gate = gv >= 1.f;
				}
				else if (c == 0 && !inputs[GATE_INPUT].isConnected() && params[FN_PLAY].getValue() > 0.5f) {
					gate = true;
				}
				bool rising = gate && !voices[c].gateWas;
				bool falling = !gate && voices[c].gateWas;
				voices[c].gateWas = gate ? 1 : 0;
				if (rising) {
					float sampled = 10.f;
					if (inputs[VEL_INPUT].isConnected()) {
						sampled = channelVoltage(inputs[VEL_INPUT], c);
						if (!samplerFinite(sampled))
							sampled = 0.f;
						if (sampled < 0.f)
							sampled = 0.f;
						if (sampled > 10.f)
							sampled = 10.f;
					}
					else if (velAssigned)
						sampled = (c < velChannels) ? velCable[c] : velCable[0];
					voices[c].noteVel = sampled;
				}
				if (rising && win >= 2) {
					int parked = -1;
					if (voices[c].envStage != 0 && voices[c].env > 1e-3f)
						parked = parkRelease(c, numChannels);
					if (parked >= 0) {
						if (parked + 1 > voiceLimit)
							voiceLimit = parked + 1;
						voices[c].tailLeft = 0;
					}
					else if (voices[c].envStage != 0) {
						// No free voice for the release. A short ramp is the
						// fallback so the restart does not click.
						int fade = declickN;
						if (fade < 2)
							fade = 2;
						voices[c].tailN = fade;
						voices[c].tailLeft = fade;
						voices[c].tailL = voices[c].lastL;
						voices[c].tailR = voices[c].lastR;
					}
					voices[c].seek = 1;
					voices[c].played = 0.0;
					voices[c].env = 0.f;
					voices[c].envStage = 1;
				}
				if ((playMode == kModeOneShotGate || playMode == kModeLoopGate) && falling && voices[c].envStage != 0 && voices[c].envStage != 3)
					voices[c].envStage = 3;
				// Polyphonic Loop plays at full level while the gate is held, including
				// a gate that was already high when Loop became active. A falling gate
				// takes the same release ramp as Loop gated, so the voice is not cut.
				if (polyLoop && gate && voices[c].envStage != 3) {
					if (voices[c].envStage == 0) {
						voices[c].seek = 1;
						voices[c].played = 0.0;
					}
					voices[c].env = 1.f;
					voices[c].envStage = 2;
				}
				if (polyLoop && falling && voices[c].envStage != 0) {
					if (voices[c].env < 0.001f)
						voices[c].env = 1.f;
					voices[c].envStage = 3;
				}
			}
			float vel = voices[c].noteVel;
			if (playMode == kModeLoop) {
				vel = 10.f;
				if (inputs[VEL_INPUT].isConnected()) {
					vel = channelVoltage(inputs[VEL_INPUT], c);
					if (!samplerFinite(vel))
						vel = 0.f;
					if (vel < 0.f)
						vel = 0.f;
					if (vel > 10.f)
						vel = 10.f;
				}
				else if (velAssigned)
					vel = (c < velChannels) ? velCable[c] : velCable[0];
			}
			voices[c].level = 1.f;
			voices[c].zone = -1;
			bool audible = true;
			int useRoot = rootNote;
			int semisNote = note;
			if (zoneCount > 0) {
				int z = samplerMatchZone(zones, zoneCount, note, vel);
				voices[c].zone = z;
				if (z < 0) {
					audible = false;
				}
				else {
					useRoot = zones[z].root;
					semisNote = zones[z].track ? note : useRoot;
					voices[c].level = samplerZoneGain(zones[z], vel);
				}
			}
			if (voices[c].ratioNote != semisNote || voices[c].ratioRoot != useRoot || voices[c].ratioPitch != pitchKnob) {
				voices[c].cachedRatio = std::pow(2.f, ((float)(semisNote - useRoot) + pitchKnob) / 12.f);
				voices[c].ratioNote = semisNote;
				voices[c].ratioRoot = useRoot;
				voices[c].ratioPitch = pitchKnob;
			}
			float ratio = voices[c].cachedRatio;
			float velGain = 1.f - velAmt * (1.f - vel / 10.f);
			if (velGain < 0.f)
				velGain = 0.f;
			voices[c].level *= velGain;
			if (!audible && playMode != kModeLoop)
				voices[c].envStage = 0;
			if (!audible && playMode != kModeLoop)
				voices[c].envStage = 0;
			float sampleL = 0.f;
			float sampleR = 0.f;
			float glide = params[PLAY_GLIDE].getValue();
			float follow = 1.f;
			if (glide > 0.001f) {
				float tau = glide * 2.f * args.sampleRate;
				if (tau < 1.f)
					tau = 1.f;
				follow = 1.f - std::exp(-1.f / tau);
			}
			float targetRate = speed * ratio;
			glideRate[c] += (targetRate - glideRate[c]) * follow;
			float usedRate = glide <= 0.001f ? targetRate : glideRate[c];
			float usedSpeed = ratio != 0.f ? usedRate / ratio : usedRate;
			if (glide > 0.001f)
				glidePitch[c] += (ratio - glidePitch[c]) * follow;
			else
				glidePitch[c] = ratio;
			float musical = glidePitch[c];
			float pitched = musical < 0.001f ? 0.001f : musical;
			SamplerRender render;
			render.alignMemo = &alignMemo;
			render.engine = engine;
			// OFF is tape: the read rate is Speed times the musical ratio, so
			// pitch and time move together. RESAMPLE keeps Speed as time and
			// the musical ratio as pitch. GRANULAR uses that same split.
			if (engine == 0) {
				render.timeRate = usedSpeed;
				render.pitchRatio = ratio;
			}
			else if (engine == 1) {
				render.timeRate = speed;
				render.pitchRatio = pitched;
			}
			else {
				render.timeRate = usedSpeed;
				render.pitchRatio = musical;
			}
			if (fitActive) {
				int keepPitch = fitMode.load() == 1;
				if (engine == 1) {
					// Fit changes timing only. Pitch stays the knob and V/Oct.
					render.timeRate = speed * fitTime;
					render.pitchRatio = pitched;
				}
				else if (keepPitch) {
					// OFF and GRANULAR keep-pitch use the RESAMPLE reader.
					render.engine = 1;
					render.timeRate = usedSpeed * fitTime;
					render.pitchRatio = musical;
				}
				else if (engine == 0) {
					render.timeRate = usedSpeed * fitTime;
					render.pitchRatio = ratio;
				}
				else {
					render.timeRate = usedSpeed * fitTime;
					render.pitchRatio = musical * fitTime;
				}
				// A stable clock already lands on the downbeat. A small miss is
				// spread across the next beat so the loop does not click.
				bool plain = std::fabs(ratio - 1.f) < 0.001f && std::fabs(std::fabs(speed) - 1.f) < 0.02f;
				bool whole = origin == 0 && win == len;
				if (!armSeek && !voices[c].seek && !keepPitch && engine == 0 && plain && whole && clockEdge && fitBeats > 0 && (syncBeat % fitBeats) == 0) {
					double err = voices[c].phase;
					if (err > (double)win * 0.5)
						err -= (double)win;
					if (err < -1.0 || err > 1.0) {
						fitCorrect[c] = err;
						int span = (int)tempoSpb;
						if (span < 1)
							span = 1;
						fitCorrectSpan[c] = span;
						fitCorrectLeft[c] = span;
					}
				}
				if (!armSeek && !voices[c].seek && !keepPitch && engine == 0 && plain && fitCorrectLeft[c] > 0 && fitCorrectSpan[c] > 0) {
					float corr = (float)(-fitCorrect[c] / (double)fitCorrectSpan[c]);
					float cap = 0.02f * std::fabs(render.timeRate);
					if (cap < 1e-4f)
						cap = 1e-4f;
					if (corr > cap)
						corr = cap;
					if (corr < -cap)
						corr = -cap;
					render.timeRate += corr;
					fitCorrectLeft[c]--;
				}
			}
			render.interp = interp;
			render.sampleRate = args.sampleRate;
			render.blur = blur;
			render.grainSize = params[GRAIN_SIZE].getValue();
			render.grainDensity = params[GRAIN_DENSITY].getValue();
			render.grainPosition = params[GRAIN_POSITION].getValue();
			render.grainSpray = params[GRAIN_SPRAY].getValue();
			render.grainScan = params[GRAIN_SCAN].getValue() + cvOffset(GRAIN_SCAN, 4.f);
			render.grainShape = params[GRAIN_SHAPE].getValue();
			render.grainDetune = params[GRAIN_DETUNE].getValue();
			render.grainSpread = params[GRAIN_SPREAD].getValue();
			render.holdPhase = 0;
			render.loopFade = 0;
			render.looping = (playMode == kModeLoop || playMode == kModeLoopGate) ? 1 : 0;
			if ((playMode == kModeLoop || playMode == kModeLoopGate) && win > 16) {
				int fade = (int)(0.008f * args.sampleRate + 0.5f);
				if (fade < 8)
					fade = 8;
				if (fade > win / 4)
					fade = win / 4;
				render.loopFade = fade;
			}
			bool didSeek = (voices[c].seek || armSeek) && win >= 2;
			if (didSeek)
				swapPrevValid = 0;
			if (didSeek) {
				// A gate edge already stored the tail. Any other restart of a
				// voice that is still sounding, such as a new window, ramps too.
				if (voices[c].envStage != 0 && voices[c].tailLeft <= 0) {
					int fade = declickN;
					if (fade < 2)
						fade = 2;
					voices[c].tailN = fade;
					voices[c].tailLeft = fade;
					voices[c].tailL = voices[c].lastL;
					voices[c].tailR = voices[c].lastR;
				}
				samplerVoiceSeek(voices[c], win, playSign < 0, (c / 2) * 128);
			}
			// The clock phase keeps counting while the voice is idle. A gate
			// rise or PLAY starts at Start. The fit rate, not that phase,
			// is what makes the region last N clocks.
			if (phasorOn && win >= 2) {
				// 0 V is the start of the region and 10 V is the end. The trim
				// knob is not applied: this is a position, like Velocity.
				double pos = (double)(phasorVolt[c] / 10.f) * (double)win;
				if (pos < 0.0)
					pos = 0.0;
				if (pos >= (double)win)
					pos = (double)win - 1e-4;
				voices[c].phase = pos;
				voices[c].analysis = pos;
				voices[c].grainScanPos = pos;
				voices[c].readPos = pos;
				render.holdPhase = 1;
			}
			bool runVoice = false;
			if (polyLoop)
				runVoice = audible && win >= 2 && ((c < numChannels && gate) || voices[c].envStage == 3);
			else if (playMode == kModeLoop)
				runVoice = play && audible && win >= 2;
			else
				runVoice = voices[c].envStage != 0 && audible && win >= 2;
			jobRun[c] = runVoice;
			jobGate[c] = gate;
			jobRate[c] = usedRate;
			jobSpeed[c] = usedSpeed;
			jobTime[c] = std::fabs(render.timeRate);
			jobRender[c] = render;
		}
		for (int c = 0; c + 1 < voiceLimit; c += 2) {
			if (jobRun[c])
				samplerVoiceRender(voices[c], store, store.active, origin, win, jobRender[c], jobL[c], jobR[c]);
			if (jobRun[c + 1])
				samplerVoiceRender(voices[c + 1], store, store.active, origin, win, jobRender[c + 1], jobL[c + 1], jobR[c + 1]);
		}
		if (voiceLimit % 2 == 1 && jobRun[voiceLimit - 1]) {
			int c = voiceLimit - 1;
			samplerVoiceRender(voices[c], store, store.active, origin, win, jobRender[c], jobL[c], jobR[c]);
		}
		for (int c = 0; c < voiceLimit; c++) {
			float sampleL = jobL[c];
			float sampleR = jobR[c];
			float usedRate = jobRate[c];
			float usedSpeed = jobSpeed[c];
			bool gate = jobGate[c];
			if (swapLeft > 0 && swapLen >= 2) {
				float t = swapTotal > 0 ? (float)swapLeft / (float)swapTotal : 0.f;
				if (t < 0.f)
					t = 0.f;
				if (t > 1.f)
					t = 1.f;
				float fadeOut = std::sqrt(t);
				float fadeIn = std::sqrt(1.f - t);
				float ol, orr;
				if (swapEngine == 0) {
					double pos = swapPhase[c];
					double slen = (double)swapLen;
					while (pos >= slen)
						pos -= slen;
					while (pos < 0.0)
						pos += slen;
					int i0 = (int)pos;
					float frac = (float)(pos - (double)i0);
					if (i0 < 0)
						i0 = 0;
					if (i0 >= swapLen)
						i0 = swapLen - 1;
					int i1 = i0 + 1;
					if (i1 >= swapLen)
						i1 = 0;
					float l0, r0, l1, r1;
					store.read(swapBuffer, i0, l0, r0);
					store.read(swapBuffer, i1, l1, r1);
					ol = (l0 + (l1 - l0) * frac) * voices[c].level;
					orr = (r0 + (r1 - r0) * frac) * voices[c].level;
					swapPhase[c] += (double)speed;
				}
				else {
					ol = swapHoldL[c];
					orr = swapHoldR[c];
				}
				sampleL = ol * fadeOut + sampleL * fadeIn;
				sampleR = orr * fadeOut + sampleR * fadeIn;
			}
			// The seam blends the raw loop point back in. Tape is reading that
			// point; a pitched or stretched voice is not, and the blend clicks.
			if (play && seamLeft > 0 && seamLen >= 2) {
				float ol, orr;
				if (engine == 0) {
					double pos = seamPhase[c];
					double slen = (double)seamLen;
					while (pos >= slen)
						pos -= slen;
					while (pos < 0.0)
						pos += slen;
					store.read(seamBuffer, (int)pos, ol, orr);
					ol *= voices[c].level;
					orr *= voices[c].level;
					seamPhase[c] += (double)speed;
				}
				else {
					// The stretch and grain readers are not at seamPhase.
					// Fade from the sample that was sounding when the seam armed.
					ol = seamHoldL[c];
					orr = seamHoldR[c];
				}
				float denom = seamTotal > 0 ? (float)seamTotal : 32.f;
				float t = (float)seamLeft / denom;
				if (t < 0.f)
					t = 0.f;
				if (t > 1.f)
					t = 1.f;
				float fadeOut = std::sqrt(t);
				float fadeIn = std::sqrt(1.f - t);
				sampleL = ol * fadeOut + sampleL * fadeIn;
				sampleR = orr * fadeOut + sampleR * fadeIn;
			}
			if (playMode != kModeLoop && voices[c].envStage != 0 && win >= 2) {
				// The end point is the rate the reader just used. Keep-pitch plays
				// through the RESAMPLE reader while the engine param stays OFF
				// or GRANULAR, so the param is not the reader. RESAMPLE's rate
				// is Speed, or Speed times the clock fit, and never Pitch.
				int readEngine = jobRender[c].engine;
				float step = readEngine == 1 ? jobTime[c] : (readEngine == 0 ? std::fabs(usedRate) : std::fabs(usedSpeed));
				if (readEngine == 2) {
					// One pass at the scan rate. Pitch is not part of the count,
					// so +24 does not play the region four times.
					float scan = jobRender[c].grainScan;
					if (scan < 0.f)
						scan = -scan;
					step *= scan;
				}
				if (step < 1e-4f)
					step = 1e-4f;
				voices[c].played += (double)step;
				bool loopHeld = playMode == kModeLoopGate && gate && !gateStopsAtEnd;
				// Release can finish on the last sample before `played` lands on `win`.
				bool reachedEnd = voices[c].played >= (double)win - (double)step;
				if (loopHeld)
					reachedEnd = voices[c].played >= (double)win;
				if (reachedEnd) {
					if (voices[c].endTrig <= 0) {
						voices[c].endTrig = (int)(0.005f * args.sampleRate);
						if (voices[c].endTrig < 1)
							voices[c].endTrig = 1;
					}
					if (loopHeld) {
						while (voices[c].played >= (double)win)
							voices[c].played -= (double)win;
					}
					else {
						voices[c].envStage = 3;
					}
				}
				if ((playMode == kModeOneShot || playMode == kModeOneShotGate) && (voices[c].envStage == 1 || voices[c].envStage == 2)) {
					double remain = ((double)win - voices[c].played) / (double)step;
					if (remain <= (double)relN)
						voices[c].envStage = 3;
				}
				if (voices[c].envStage == 1) {
					voices[c].env += 1.f / (float)atkN;
					if (voices[c].env >= 1.f) {
						voices[c].env = 1.f;
						voices[c].envStage = 2;
					}
				}
				else if (voices[c].envStage == 3) {
					voices[c].env -= 1.f / (float)relN;
					if (voices[c].env <= 0.f) {
						voices[c].env = 0.f;
						voices[c].envStage = 0;
						for (int g = 0; g < kSamplerGrains; g++) {
							voices[c].grainLen[g] = 0;
							voices[c].grainAge[g] = 0;
						}
						voices[c].grainTimer = 0;
					}
				}
				sampleL *= voices[c].env;
				sampleR *= voices[c].env;
				if (voices[c].tailLeft > 0) {
					int n = voices[c].tailN > 1 ? voices[c].tailN : 1;
					float u = 1.f - (float)voices[c].tailLeft / (float)n;
					if (u < 0.f)
						u = 0.f;
					if (u > 1.f)
						u = 1.f;
					// Smoothstep, so the ramp leaves and arrives flat.
					float w = u * u * (3.f - 2.f * u);
					sampleL = voices[c].tailL * (1.f - w) + sampleL * w;
					sampleR = voices[c].tailR * (1.f - w) + sampleR * w;
					voices[c].tailLeft--;
				}
			}
			if (polyLoop && voices[c].envStage == 3 && win >= 2) {
				voices[c].env -= 1.f / (float)polyRelN;
				if (voices[c].env <= 0.f) {
					voices[c].env = 0.f;
					voices[c].envStage = 0;
					for (int g = 0; g < kSamplerGrains; g++) {
						voices[c].grainLen[g] = 0;
						voices[c].grainAge[g] = 0;
					}
					voices[c].grainTimer = 0;
				}
				sampleL *= voices[c].env;
				sampleR *= voices[c].env;
			}
			voices[c].lastL = sampleL;
			voices[c].lastR = sampleR;
			if (!samplerFinite(sampleL))
				sampleL = 0.f;
			if (!samplerFinite(sampleR))
				sampleR = 0.f;
			outL[c] = sampleL * 5.f;
			outR[c] = sampleR * 5.f;
			if (outL[c] > 11.f) outL[c] = 11.f;
			if (outL[c] < -11.f) outL[c] = -11.f;
			if (outR[c] > 11.f) outR[c] = 11.f;
			if (outR[c] < -11.f) outR[c] = -11.f;
			sumL += outL[c];
			sumR += outR[c];
		}

		{
			int shown = store.active;
			float primary = -1.f;
			for (int c = 0; c < kSamplerVoices; c++) {
				float norm = -1.f;
				if (c < voiceLimit && voices[c].readValid && win >= 2) {
					double pos = voices[c].readPos;
					double span = (double)win;
					while (pos >= span)
						pos -= span;
					while (pos < 0.0)
						pos += span;
					double total = (double)len;
					if (total > 1.0)
						norm = (float)(((double)origin + pos) / total);
					if (norm < 0.f)
						norm = 0.f;
					else if (norm > 1.f)
						norm = 1.f;
					if (primary < 0.f)
						primary = norm;
				}
				playheadCh[c].store(norm, std::memory_order_relaxed);
			}
			playheadNorm.store(primary, std::memory_order_release);
			// Release after the channel stores so the display's acquire sees them.
			playheadBuffer.store(shown, std::memory_order_release);
			// A wrap is the playhead jumping from the end back to the start, or
			// the other way in reverse. A seek clears swapPrevValid above.
			heardWrap = 0;
			if (swapPrevValid && voices[0].readValid && win >= 2) {
				double pos = voices[0].readPos;
				double span = (double)win;
				while (pos >= span)
					pos -= span;
				while (pos < 0.0)
					pos += span;
				// Forward playback only jumps backward when the region wraps.
				// Reverse only jumps forward. A seek clears the previous sample.
				if (playSign > 0 && swapPrevPos - pos > 1.0)
					heardWrap = 1;
				if (playSign < 0 && pos - swapPrevPos > 1.0)
					heardWrap = 1;
			}
			if (voices[0].readValid && win >= 2) {
				double pos = voices[0].readPos;
				double span = (double)win;
				while (pos >= span)
					pos -= span;
				while (pos < 0.0)
					pos += span;
				swapPrevPos = pos;
				swapPrevValid = 1;
			}
			else {
				swapPrevValid = 0;
			}
		}
		armSeek = 0;
		if (swapLeft > 0)
			swapLeft--;
		if (seamLeft > 0)
			seamLeft--;
		if (store.status[0])
			statusCode.store(5);
		else if (recLatched)
			statusCode.store(1);
		else if (recAway && store.length(recBuffer) >= 2)
			statusCode.store(recBuffer == 0 ? 3 : 4);
		else if (play || (playMode != kModeLoop && voiceLimit > 0 && voices[0].envStage != 0))
			statusCode.store(2);
		else
			statusCode.store(0);
		float trigV = 0.f;
		if (playMode == kModeLoop && trigLeft > 0) {
			trigV = 10.f;
			trigLeft--;
		}
		float mix = params[LOOP_MIX].getValue() + cvOffset(LOOP_MIX, 1.f);
		if (mix < 0.f)
			mix = 0.f;
		if (mix > 1.f)
			mix = 1.f;
		float wetG = playMode == kModeLoop ? std::sqrt(mix) : 1.f;
		float monitorTarget = params[MONITOR_PARAM].getValue() > 0.5f ? 1.f : 0.f;
		float monitorDenom = 0.015f * args.sampleRate;
		float monitorStep = monitorDenom > 1.f ? 1.f / monitorDenom : 1.f;
		if (monitorMix < monitorTarget)
			monitorMix = std::min(monitorTarget, monitorMix + monitorStep);
		else if (monitorMix > monitorTarget)
			monitorMix = std::max(monitorTarget, monitorMix - monitorStep);
		float dryG = monitorMix;
		int outCount = playMode == kModeLoop ? numChannels : voiceLimit;
		if (sumMono) {
			float trigMono = trigV;
			if (playMode != kModeLoop) {
				trigMono = 0.f;
				for (int c = 0; c < outCount; c++) {
					if (voices[c].endTrig > 0)
						trigMono = 10.f;
				}
				for (int c = 0; c < kSamplerVoices; c++) {
					if (voices[c].endTrig > 0)
						voices[c].endTrig--;
				}
			}
			outputs[OUT_L_OUTPUT].setChannels(1);
			outputs[OUT_R_OUTPUT].setChannels(1);
			outputs[TRIG_OUTPUT].setChannels(1);
			outputs[OUT_L_OUTPUT].setVoltage(sumL * wetG + dryL * dryG, 0);
			outputs[OUT_R_OUTPUT].setVoltage(sumR * wetG + dryR * dryG, 0);
			outputs[TRIG_OUTPUT].setVoltage(trigMono, 0);
		}
		else {
			outputs[OUT_L_OUTPUT].setChannels(outCount);
			outputs[OUT_R_OUTPUT].setChannels(outCount);
			outputs[TRIG_OUTPUT].setChannels(outCount);
			for (int c = 0; c < outCount; c++) {
				float dryHere = c == 0 ? dryG : 0.f;
				float chTrig = trigV;
				if (playMode != kModeLoop) {
					chTrig = voices[c].endTrig > 0 ? 10.f : 0.f;
					if (voices[c].endTrig > 0)
						voices[c].endTrig--;
				}
				outputs[OUT_L_OUTPUT].setVoltage(outL[c] * wetG + dryL * dryHere, c);
				outputs[OUT_R_OUTPUT].setVoltage(outR[c] * wetG + dryR * dryHere, c);
				outputs[TRIG_OUTPUT].setVoltage(chTrig, c);
			}
		}
	}
};

void SamplerEditAction::strip() {
	restorable = 0;
	beforePcm.clear();
	afterPcm.clear();
	cropHead.clear();
	cropTail.clear();
	if (name.find("(not undoable)") == std::string::npos)
		name += " (not undoable)";
}

SamplerEditAction::~SamplerEditAction() {
	if (owner && owner->histAlive)
		owner->detachAction(this);
	owner = NULL;
}

static void samplerReadBuffer(XFXSamplerModule* module, int buffer, std::vector<float>& left, std::vector<float>& right) {
	int n = module->store.length(buffer);
	if (n < 0)
		n = 0;
	left.assign((size_t)n, 0.f);
	right.assign((size_t)n, 0.f);
	for (int i = 0; i < n; i++)
		module->store.read(buffer, i, left[(size_t)i], right[(size_t)i]);
}

void SamplerEditAction::applyTo(XFXSamplerModule* module, bool oldState) {
	if (!module || !restorable)
		return;
	if (kind == kHistSwap) {
		module->store.active = oldState ? activeBefore : activeAfter;
		return;
	}
	if (kind == kHistClear) {
		if (oldState) {
			std::vector<float> left, right;
			samplerDecodePcm(beforePcm, left, right);
			module->queueQuietSamples(0, left, right);
			samplerDecodePcm(afterPcm, left, right);
			module->queueQuietSamples(1, left, right);
		}
		else {
			std::vector<float> empty;
			module->queueQuietSamples(0, empty, empty);
			module->queueQuietSamples(1, empty, empty);
		}
		return;
	}
	int b = buffer;
	if (b < 0 || b > 1)
		return;
	if (kind == kHistCrop || kind == kHistDivide) {
		if (!oldState) {
		std::vector<float> curL, curR, left, right;
		samplerReadBuffer(module, b, curL, curR);
		int start = cropStart;
		int keep = cropKeep;
		if (start < 0)
			start = 0;
		if (start > (int)curL.size())
			start = (int)curL.size();
		if (keep < 0)
			keep = 0;
		if (start + keep > (int)curL.size())
			keep = (int)curL.size() - start;
		left.assign(curL.begin() + start, curL.begin() + start + keep);
		right.assign(curR.begin() + start, curR.begin() + start + keep);
		int fadeN = cropFade;
		if (fadeN > keep / 2)
			fadeN = keep / 2;
		for (int i = 0; i < fadeN; i++) {
			float g = (float)(i + 1) / (float)(fadeN > 0 ? fadeN : 1);
			left[(size_t)i] *= g;
			right[(size_t)i] *= g;
			left[(size_t)(keep - 1 - i)] *= g;
			right[(size_t)(keep - 1 - i)] *= g;
		}
		module->queueQuietSamples(b, left, right);
		module->setLatch(XFXSamplerModule::PLAY_START, 0.f);
		module->setLatch(XFXSamplerModule::PLAY_LENGTH, 1.f);
		return;
		}
		std::vector<float> curL, curR, headL, headR, tailL, tailR;
		samplerReadBuffer(module, b, curL, curR);
		samplerDecodePcm(cropHead, headL, headR);
		samplerDecodePcm(cropTail, tailL, tailR);
		int tailStart = cropStart + cropKeep - cropFade;
		if (tailStart < (int)headL.size())
			tailStart = (int)headL.size();
		int oldN = tailStart + (int)tailL.size();
		if (oldN < (int)headL.size())
			oldN = (int)headL.size();
		std::vector<float> left((size_t)oldN, 0.f);
		std::vector<float> right((size_t)oldN, 0.f);
		for (int i = 0; i < (int)headL.size() && i < oldN; i++) {
			left[(size_t)i] = headL[(size_t)i];
			right[(size_t)i] = headR[(size_t)i];
		}
		for (int i = (int)headL.size(); i < tailStart && i < oldN; i++) {
			int at = i - cropStart;
			if (at >= 0 && at < (int)curL.size()) {
				left[(size_t)i] = curL[(size_t)at];
				right[(size_t)i] = curR[(size_t)at];
			}
		}
		for (int i = 0; i < (int)tailL.size(); i++) {
			int at = tailStart + i;
			if (at >= 0 && at < oldN) {
				left[(size_t)at] = tailL[(size_t)i];
				right[(size_t)at] = tailR[(size_t)i];
			}
		}
		module->queueQuietSamples(b, left, right);
		module->setLatch(XFXSamplerModule::PLAY_START, playStart);
		module->setLatch(XFXSamplerModule::PLAY_LENGTH, playLength);
		return;
	}
	if (kind == kHistInsert) {
		std::vector<float> curL, curR, addL, addR, left, right;
		samplerReadBuffer(module, b, curL, curR);
		samplerDecodePcm(afterPcm, addL, addR);
		int at = rangeLo;
		if (at < 0)
			at = 0;
		if (oldState) {
			int cut1 = at + (int)addL.size();
			if (at > (int)curL.size())
				at = (int)curL.size();
			if (cut1 > (int)curL.size())
				cut1 = (int)curL.size();
			left.insert(left.end(), curL.begin(), curL.begin() + at);
			left.insert(left.end(), curL.begin() + cut1, curL.end());
			right.insert(right.end(), curR.begin(), curR.begin() + at);
			right.insert(right.end(), curR.begin() + cut1, curR.end());
		}
		else {
			if (at > (int)curL.size())
				at = (int)curL.size();
			left.insert(left.end(), curL.begin(), curL.begin() + at);
			left.insert(left.end(), addL.begin(), addL.end());
			left.insert(left.end(), curL.begin() + at, curL.end());
			right.insert(right.end(), curR.begin(), curR.begin() + at);
			right.insert(right.end(), addR.begin(), addR.end());
			right.insert(right.end(), curR.begin() + at, curR.end());
		}
		module->queueQuietSamples(b, left, right);
		return;
	}
	if (kind == kHistMultiply) {
		std::vector<float> curL, curR, addL, addR;
		samplerReadBuffer(module, b, curL, curR);
		samplerDecodePcm(afterPcm, addL, addR);
		if (oldState) {
			if ((int)curL.size() > oldLen) {
				curL.resize((size_t)oldLen);
				curR.resize((size_t)oldLen);
			}
		}
		else {
			if ((int)curL.size() < oldLen) {
				curL.resize((size_t)oldLen, 0.f);
				curR.resize((size_t)oldLen, 0.f);
			}
			else {
				curL.resize((size_t)oldLen);
				curR.resize((size_t)oldLen);
			}
			curL.insert(curL.end(), addL.begin(), addL.end());
			curR.insert(curR.end(), addR.begin(), addR.end());
		}
		module->queueQuietSamples(b, curL, curR);
		return;
	}
	const SamplerPcm& pcm = oldState ? beforePcm : afterPcm;
	if (cleared || kind == kHistLoad) {
		std::vector<float> left, right;
		samplerDecodePcm(pcm, left, right);
		if (kind == kHistLoad && oldState)
			module->setPathChars(b, "");
		else if (kind == kHistLoad && !loadPath.empty())
			module->setPathChars(b, loadPath);
		module->queueQuietSamples(b, left, right);
		return;
	}
	std::vector<float> left, right, patchL, patchR;
	samplerReadBuffer(module, b, left, right);
	int n = oldState ? oldLen : newLen;
	if (n < 0)
		n = 0;
	if ((int)left.size() != n) {
		left.resize((size_t)n, 0.f);
		right.resize((size_t)n, 0.f);
	}
	samplerDecodePcm(pcm, patchL, patchR);
	for (int i = 0; i < (int)patchL.size(); i++) {
		int at = rangeLo + i;
		if (at >= 0 && at < n) {
			left[(size_t)at] = patchL[(size_t)i];
			right[(size_t)at] = patchR[(size_t)i];
		}
	}
	module->queueQuietSamples(b, left, right);
}

void SamplerEditAction::undo() {
	if (!restorable)
		return;
	XFXSamplerModule* module = NULL;
	if (APP && APP->engine)
		module = dynamic_cast<XFXSamplerModule*>(APP->engine->getModule(moduleId));
	applyTo(module, true);
}

void SamplerEditAction::redo() {
	if (!restorable)
		return;
	XFXSamplerModule* module = NULL;
	if (APP && APP->engine)
		module = dynamic_cast<XFXSamplerModule*>(APP->engine->getModule(moduleId));
	applyTo(module, false);
}

struct XFXSamplerKnob : SvgKnob {
	XFXSamplerKnob() {
		minAngle = -0.75 * M_PI;
		maxAngle = 0.75 * M_PI;
		box.size = Vec(25.78f, 25.78f);
		setSvg(loadResSvg("res/XFXSamplerKnob.svg"));
	}
};

struct XFXSamplerTrimKnob : SvgKnob {
	XFXSamplerTrimKnob() {
		minAngle = -0.75 * M_PI;
		maxAngle = 0.75 * M_PI;
		setSvg(loadResSvg("res/XFXSamplerTrimKnob.svg"));
	}
};

struct XFXSamplerPort : SvgPort {
	XFXSamplerPort() {
		setSvg(loadResSvg("res/XFXSamplerPort.svg"));
	}
};

struct XFXSamplerSwitch : SvgSwitch {
	XFXSamplerSwitch() {
		addFrame(loadResSvg("res/XFXSamplerSwitch0.svg"));
		addFrame(loadResSvg("res/XFXSamplerSwitch1.svg"));
		shadow->box.size = Vec();
	}
};

// Horizontal 3-position rocker for ENGINE. Click or drag picks a segment.
// The right-click menu is the param quantity's OFF / RESAMPLE / GRANULAR list.
// The art is 31.09 wide. The actuator stops are the same length as before, packed
// with the vertical switches' end inset (1.24) and inter-position gap (0.58).
// Hit splits are the centers of those gaps, so each stop owns the track around it.
struct XFXSamplerEngineSwitch : SvgSwitch {
	float localX = 0.f;
	XFXSamplerEngineSwitch() {
		addFrame(loadResSvg("res/XFXSamplerEngine0.svg"));
		addFrame(loadResSvg("res/XFXSamplerEngine1.svg"));
		addFrame(loadResSvg("res/XFXSamplerEngine2.svg"));
		shadow->box.size = Vec();
	}
	void setFromX(float x) {
		ParamQuantity* q = getParamQuantity();
		if (!q)
			return;
		float w = box.size.x > 1.f ? box.size.x : 1.f;
		float u = x / w;
		float n = 0.f;
		if (u >= 20.41f / 31.09f)
			n = 2.f;
		else if (u >= 10.68f / 31.09f)
			n = 1.f;
		q->setValue(n);
	}
	void onButton(const event::Button& e) override {
		if (e.button == GLFW_MOUSE_BUTTON_LEFT && e.action == GLFW_PRESS) {
			localX = e.pos.x;
			setFromX(localX);
			e.consume(this);
			return;
		}
		ParamWidget::onButton(e);
	}
	void onDragStart(const event::DragStart& e) override {
		if (e.button != GLFW_MOUSE_BUTTON_LEFT)
			return;
	}
	void onDragMove(const event::DragMove& e) override {
		if (e.button != GLFW_MOUSE_BUTTON_LEFT)
			return;
		float zoom = getAbsoluteZoom();
		if (zoom < 1e-6f)
			zoom = 1.f;
		localX += e.mouseDelta.x / zoom;
		setFromX(localX);
	}
};

static const char* kTabTips[] = {
	"Play tab. Shows the Play knobs of this sampler. The same module, not a separate mode.",
	"Loop tab. Shows the Loop knobs of this sampler. The same module, not a separate mode.",
	"Grain tab. Shows the Grain knobs of this sampler. The same module, not a separate mode."
};

struct SamplerTabButton : Widget {
	XFXSamplerModule* module = NULL;
	int index = 0;
	ui::Tooltip* tooltip = NULL;
	void destroyTooltip() {
		if (!tooltip)
			return;
		if (APP && APP->scene)
			APP->scene->removeChild(tooltip);
		delete tooltip;
		tooltip = NULL;
	}
	~SamplerTabButton() { destroyTooltip(); }
	void onEnter(const event::Enter& e) override {
		Widget::onEnter(e);
		if (!settings::tooltips || !APP || !APP->scene)
			return;
		destroyTooltip();
		tooltip = new ui::Tooltip;
		tooltip->text = kTabTips[index];
		APP->scene->addChild(tooltip);
	}
	void onLeave(const event::Leave& e) override {
		Widget::onLeave(e);
		destroyTooltip();
	}
	void onButton(const event::Button& e) override {
		// Consume press and release so Rack does not select or drag the module.
		if (e.button != GLFW_MOUSE_BUTTON_LEFT && e.button != GLFW_MOUSE_BUTTON_RIGHT)
			return;
		if (e.action != GLFW_PRESS && e.action != GLFW_RELEASE)
			return;
		e.consume(this);
		if (e.button == GLFW_MOUSE_BUTTON_LEFT && e.action == GLFW_PRESS && module)
			module->tab = index;
	}
};

struct BankTab : Widget {
	XFXSamplerModule* module = NULL;
	int index = 0;
	void draw(const DrawArgs& args) override {
		bool on = module && module->store.active == index;
		bool recording = module && module->recLatched && module->recBuffer == index;
		bool playing = module && module->playOn && on;
		NVGcolor fill = nvgRGB(0x35, 0x35, 0x35);
		NVGcolor ink = nvgRGB(0xf4, 0xf4, 0xe6);
		if (recording) {
			fill = nvgRGB(0xe0, 0x3c, 0x3c);
			ink = nvgRGB(0xf4, 0xf4, 0xe6);
		}
		else if (playing) {
			fill = nvgRGB(0x3c, 0xc8, 0x6a);
			ink = nvgRGB(0x20, 0x20, 0x20);
		}
		else if (on) {
			fill = nvgRGB(0xa7, 0x8b, 0xfa);
			ink = nvgRGB(0x20, 0x20, 0x20);
		}
		nvgBeginPath(args.vg);
		nvgRoundedRect(args.vg, 0, 0, box.size.x, box.size.y, 3.f);
		nvgFillColor(args.vg, fill);
		nvgFill(args.vg);
		nvgStrokeColor(args.vg, nvgRGB(0xf4, 0xf4, 0xe6));
		nvgStrokeWidth(args.vg, 1.f);
		nvgStroke(args.vg);
		std::shared_ptr<Font> font;
		if (APP && APP->window)
			font = APP->window->loadFont(asset::plugin(pluginInstance, "res/fonts/Barlow-ExtraBold.ttf"));
		nvgFontSize(args.vg, 10.f);
		if (font)
			nvgFontFaceId(args.vg, font->handle);
		nvgFillColor(args.vg, ink);
		nvgTextAlign(args.vg, NVG_ALIGN_CENTER | NVG_ALIGN_MIDDLE);
		nvgText(args.vg, box.size.x * 0.5f, box.size.y * 0.5f + 0.5f, index ? "B" : "A", NULL);
	}
	void onButton(const event::Button& e) override {
		if (e.button != GLFW_MOUSE_BUTTON_LEFT && e.button != GLFW_MOUSE_BUTTON_RIGHT)
			return;
		if (e.action != GLFW_PRESS && e.action != GLFW_RELEASE)
			return;
		e.consume(this);
		if (e.button != GLFW_MOUSE_BUTTON_LEFT || e.action != GLFW_PRESS || !module)
			return;
		bool pending = module->params[XFXSamplerModule::FN_SWAP].getValue() > 0.5f;
		if (pending) {
			// Audio thread performs the switch. The widget only posts the buffer.
			module->bankPick.store(index + 1, std::memory_order_release);
			return;
		}
		if (module->store.active == index)
			return;
		if (APP && APP->engine) {
			ParamQuantity* q = module->paramQuantities[XFXSamplerModule::FN_SWAP];
			if (q)
				q->setValue(1.f);
		}
		else {
			module->params[XFXSamplerModule::FN_SWAP].setValue(1.f);
		}
	}
};

static const char* kCellNames[] = {"REC", "PLAY", "ODUB", "LOAD", "CROP", "REV", "SWAP"};

// Two decimals in the normal range ("1.00x", "0.82x", "-8.00x"). At 10x
// and beyond, one decimal stays compact ("10.0x"). The audio clamp is ±8.
static void samplerSpeedText(float speed, char* buf, int n) {
	if (std::fabs(speed) >= 10.f)
		std::snprintf(buf, n, "%.1fx", speed);
	else
		std::snprintf(buf, n, "%.2fx", speed);
}

struct LcdCell : ParamWidget {
	int index = 0;
	void draw(const DrawArgs& args) override {
		bool on = false;
		if (module && paramId >= 0)
			on = module->params[paramId].getValue() > 0.5f;
		XFXSamplerModule* shown = dynamic_cast<XFXSamplerModule*>(module);
		if (index == 4 && shown && shown->cropFlash > 0)
			on = true;
		NVGcolor col = on ? nvgRGB(0xff, 0xce, 0x3a) : nvgRGB(0xc6, 0xc6, 0xc6);
		if (shown && index == 0 && (shown->recLatched || shown->recOn))
			col = nvgRGB(0xe0, 0x3c, 0x3c);
		else if (shown && index == 0 && shown->odubLive)
			col = nvgRGB(0xff, 0x8a, 0x2a);
		else if (shown && index == 1 && shown->playOn)
			col = nvgRGB(0x3c, 0xc8, 0x6a);
		else if (shown && index == 2 && shown->odubLive)
			col = nvgRGB(0xff, 0x8a, 0x2a);
		// Painted cell is 18 px tall inside the 26 px strip. Width fills the box
		// with a 2 px pad and a 3 px gap, same rules as the eight-cell strip.
		float x = 0.f;
		float y = 4.f;
		float w = samplerLcdCellW();
		float h = 18.f;
		nvgBeginPath(args.vg);
		nvgRoundedRect(args.vg, x, y, w, h, h * 0.25f);
		nvgStrokeColor(args.vg, col);
		nvgStrokeWidth(args.vg, 1.f);
		nvgStroke(args.vg);
		std::shared_ptr<Font> font;
		if (APP && APP->window)
			font = APP->window->loadFont(asset::plugin(pluginInstance, "res/Segment14.ttf"));
		nvgFontSize(args.vg, 9.f);
		if (font)
			nvgFontFaceId(args.vg, font->handle);
		nvgFillColor(args.vg, col);
		nvgTextAlign(args.vg, NVG_ALIGN_CENTER | NVG_ALIGN_MIDDLE);
		nvgText(args.vg, x + w * 0.5f, y + h * 0.5f, kCellNames[index], NULL);
	}
	// Rack 2.6 EventState::handleButton consumes a press by starting a drag
	// (onDragStart) on the widget that consumed it. The click finishes in
	// onDragDrop / onDragEnd on that widget. onButton(RELEASE) is a second
	// hit-test and is not the event Rack's own buttons use.
	void activate(int button, int mods) {
		XFXSamplerModule* sampler = dynamic_cast<XFXSamplerModule*>(module);
		if (button == GLFW_MOUSE_BUTTON_RIGHT)
			return;
		if (button != GLFW_MOUSE_BUTTON_LEFT)
			return;
		if (!sampler)
			return;
		if (index == 3) {
			if (!(APP && APP->window))
				return;
			osdialog_filters* filters = osdialog_filters_parse("WAV:wav");
			char* path = osdialog_file(OSDIALOG_OPEN, NULL, NULL, filters);
			if (path) {
				sampler->requestLoad(sampler->store.active, path);
				std::free(path);
			}
			osdialog_filters_free(filters);
			return;
		}
		if (index == 4) {
			sampler->requestCrop = 1;
			sampler->cropFlash = 12000;
			return;
		}
		// Shift-click SWAP clears the slot that is playing. A plain click still
		// arms or cancels the swap.
		if (index == 6 && (mods & GLFW_MOD_SHIFT)) {
			sampler->requestClear = 1;
			return;
		}
		if (paramId < 0 || !module)
			return;
		float current = module->params[paramId].getValue();
		// SWAP toggles. Pressing it again while it is waiting cancels the swap.
		float next = current > 0.5f ? 0.f : 1.f;
		if (APP && APP->engine) {
			ParamQuantity* q = getParamQuantity();
			if (q)
				q->setValue(next);
		}
		else {
			module->params[paramId].setValue(next);
		}
	}
	void onButton(const event::Button& e) override {
		if (e.button != GLFW_MOUSE_BUTTON_LEFT && e.button != GLFW_MOUSE_BUTTON_RIGHT)
			return;
		if (e.action != GLFW_PRESS && e.action != GLFW_RELEASE)
			return;
		// Swallow press and release so the module cannot drag, shift-select, or open its menu.
		// OpaqueWidget would stop a right-click without consuming it, and ModuleWidget then
		// opens Plugin / Preset / Initialize / Duplicate / Delete.
		e.consume(this);
		if (e.action == GLFW_PRESS && module)
			activate(e.button, e.mods);
	}
	void onDragDrop(const event::DragDrop& e) override {
		// ui::Button fires here. The press already did the work; don't toggle twice.
		if (e.origin != this)
			Widget::onDragDrop(e);
	}
	void onDoubleClick(const event::DoubleClick& e) override {
		// ParamWidget resets the param on double-click. Transport cells must not.
		(void)e;
	}
};

// Recorded modular audio is stored at volts/5, so a healthy take peaks
// well under 1. Scale the overview to the buffer peak, with a floor so
// near-silence stays flat. The peak fills the clear band under the caption.
static float samplerWaveLevel(float columnPeak, float bufferPeak) {
	float denom = bufferPeak > 0.1f ? bufferPeak : 0.1f;
	float e = columnPeak / denom;
	if (e < 0.f)
		e = 0.f;
	if (e > 1.f)
		e = 1.f;
	return e;
}

// Caption sits at y=1 in a 9 px face. Playheads start at y=12. The bottom
// margin stays inside the frame. A 1.0 peak, including the 1.2 px stroke,
// stays between those edges.
static void samplerWaveBand(float height, float& cy, float& amp) {
	float topMargin = 13.f;
	float bottomMargin = 4.f;
	float bottom = height - bottomMargin;
	cy = (topMargin + bottom) * 0.5f;
	amp = (bottom - topMargin) * 0.5f - 0.7f;
	if (amp < 1.f)
		amp = 1.f;
}

struct WaveDisplay : Widget {
	XFXSamplerModule* module = NULL;
	unsigned waveGen = 0;
	int waveBuf = -1;
	int waveFrames = 0;
	float wavePeak = 0.f;
	float waveCol[129];
	void draw(const DrawArgs& args) override {
		float mid = 0.f;
		float amp = 0.f;
		samplerWaveBand(box.size.y, mid, amp);
		int columns = 128;
		int headBuffer = 0;
		float headCh[kSamplerVoices];
		for (int c = 0; c < kSamplerVoices; c++)
			headCh[c] = -1.f;
		if (module) {
			headBuffer = module->playheadBuffer.load(std::memory_order_acquire);
			if (headBuffer < 0 || headBuffer > 1)
				headBuffer = module->store.active;
			for (int c = 0; c < kSamplerVoices; c++)
				headCh[c] = module->playheadCh[c].load(std::memory_order_relaxed);
		}
		int frames = module ? module->store.length(headBuffer) : 0;
		float left = 4.f;
		float right = box.size.x - 4.f;
		nvgBeginPath(args.vg);
		int cols = columns;
		if (cols < 2)
			cols = 2;
		if (cols > 128)
			cols = 128;
		unsigned gen = module ? module->store.gen[headBuffer].load() : 0;
		if (module && frames > 1 && (waveBuf != headBuffer || waveFrames != frames || waveGen != gen)) {
			waveBuf = headBuffer;
			waveFrames = frames;
			waveGen = gen;
			wavePeak = 0.f;
			for (int i = 0; i <= cols; i++) {
				int f0 = (int)((double)i / (double)cols * (double)frames);
				int f1 = (int)((double)(i + 1) / (double)cols * (double)frames);
				if (f0 < 0)
					f0 = 0;
				if (f1 > frames)
					f1 = frames;
				if (f1 <= f0)
					f1 = f0 + 1;
				float peak = 0.f;
				for (int f = f0; f < f1 && f < frames; f++) {
					float l = 0.f, r = 0.f;
					module->store.read(headBuffer, f, l, r);
					float a = std::fabs(l) > std::fabs(r) ? std::fabs(l) : std::fabs(r);
					if (a > peak)
						peak = a;
				}
				waveCol[i] = peak;
				if (peak > wavePeak)
					wavePeak = peak;
			}
		}
		for (int i = 0; i <= cols; i++) {
			float x = left + (right - left) * (float)i / (float)cols;
			float e = 0.f;
			if (frames > 1 && module && waveBuf == headBuffer)
				e = samplerWaveLevel(waveCol[i], wavePeak);
			if (i == 0)
				nvgMoveTo(args.vg, x, mid - amp * e);
			else
				nvgLineTo(args.vg, x, mid - amp * e);
		}
		for (int i = cols; i >= 0; i--) {
			float x = left + (right - left) * (float)i / (float)cols;
			float e = 0.f;
			if (frames > 1 && module && waveBuf == headBuffer)
				e = samplerWaveLevel(waveCol[i], wavePeak);
			nvgLineTo(args.vg, x, mid + amp * e);
		}
		nvgClosePath(args.vg);
		nvgFillColor(args.vg, nvgRGBA(0xa7, 0x8b, 0xfa, 0x66));
		nvgFill(args.vg);
		nvgStrokeColor(args.vg, nvgRGB(0xa7, 0x8b, 0xfa));
		nvgStrokeWidth(args.vg, 1.2f);
		nvgStroke(args.vg);
		if (module && frames > 1) {
			float start = 0.f;
			float end = 1.f;
			module->regionNorms(start, end);
			float x0 = left + (right - left) * start;
			float x1 = left + (right - left) * end;
			nvgStrokeColor(args.vg, nvgRGB(0xff, 0xce, 0x3a));
			nvgBeginPath(args.vg);
			nvgMoveTo(args.vg, x0, 8.f);
			nvgLineTo(args.vg, x0, box.size.y - 4.f);
			nvgMoveTo(args.vg, x1, 8.f);
			nvgLineTo(args.vg, x1, box.size.y - 4.f);
			nvgStroke(args.vg);
			// Channel 1 keeps the original cream playhead. The rest are distinct.
			static const unsigned kHeadRgb[kSamplerVoices] = {
				0xf4f4e6, 0xff5a5a, 0x5ad0ff, 0xffd15a,
				0x7dff6b, 0xff8ae2, 0xffa15a, 0x6b8cff,
				0xc6ff5a, 0xff6bd0, 0x5affd0, 0xff6b8a,
				0xb08cff, 0xffe08a, 0x8affb0, 0xffb08a
			};
			if (frames > 1) {
				for (int c = 0; c < kSamplerVoices; c++) {
					float pos = headCh[c];
					if (pos < 0.f)
						continue;
					if (pos > 1.f)
						pos = 1.f;
					unsigned rgb = kHeadRgb[c];
					nvgStrokeColor(args.vg, nvgRGB((rgb >> 16) & 0xff, (rgb >> 8) & 0xff, rgb & 0xff));
					float x = left + (right - left) * pos;
					nvgBeginPath(args.vg);
					nvgMoveTo(args.vg, x, 12.f);
					nvgLineTo(args.vg, x, box.size.y - 2.f);
					nvgStroke(args.vg);
				}
			}
		}
		if (module) {
			int mode = (int)(module->params[XFXSamplerModule::PLAY_MODE].getValue() + 0.5f);
			if (mode < 0)
				mode = 0;
			if (mode > 3)
				mode = 3;
			static const char* kModeLcd[] = {"ONE-SHOT", "ONE-SHOT GATE", "LOOP", "LOOP GATE"};
			const char* modeName = kModeLcd[mode];
			int engine = (int)(module->params[XFXSamplerModule::PLAY_ENGINE].getValue() + 0.5f);
			if (engine < 0)
				engine = 0;
			if (engine > 2)
				engine = 2;
			static const char* kEngineLcd[] = {"OFF", "RESAMPLE", "GRANULAR"};
			int root = (int)(module->params[XFXSamplerModule::PLAY_ROOT].getValue() + 0.5f);
			char rootText[32];
			std::snprintf(rootText, sizeof(rootText), "%s  ROOT %s", module->store.active ? "B" : "A", samplerNoteName(root));
			char speedText[16];
			samplerSpeedText(module->effectiveSpeed(), speedText, (int)sizeof speedText);
			// Mode, engine, and speed share the amber caption. Root stays grey.
			// All four use one face, size, and top edge, spaced by the ink widths.
			std::shared_ptr<Font> uiFont;
			if (APP && APP->window)
				uiFont = APP->window->loadFont(asset::system("res/fonts/DejaVuSans.ttf"));
			if (uiFont)
				nvgFontFaceId(args.vg, uiFont->handle);
			nvgFontSize(args.vg, 9.f);
			nvgTextAlign(args.vg, NVG_ALIGN_LEFT | NVG_ALIGN_TOP);
			const char* labels[4] = {modeName, kEngineLcd[engine], speedText, rootText};
			NVGcolor colors[4] = {
				nvgRGB(0xff, 0xce, 0x3a),
				nvgRGB(0xff, 0xce, 0x3a),
				nvgRGB(0xff, 0xce, 0x3a),
				nvgRGB(0xc6, 0xc6, 0xc6)
			};
			float inkL[4];
			float inkW[4];
			float sum = 0.f;
			for (int i = 0; i < 4; i++) {
				float b[4];
				nvgTextBounds(args.vg, 0.f, 0.f, labels[i], NULL, b);
				inkL[i] = b[0];
				inkW[i] = b[2] - b[0];
				sum += inkW[i];
			}
			// Five gaps: the two borders and the three spaces between items.
			// Playheads start at y=12, below this 9 px row.
			float gap = (box.size.x - sum) / 5.f;
			float cursor = gap;
			for (int i = 0; i < 4; i++) {
				nvgFillColor(args.vg, colors[i]);
				nvgText(args.vg, cursor - inkL[i], 1.f, labels[i], NULL);
				cursor += inkW[i] + gap;
			}
		}
	}
};

struct KnobSpot { int param; int tab; float cx, cy; };
static const KnobSpot kSamplerKnobs[] = {
	{XFXSamplerModule::PLAY_MODE, 0, 52.f, 131.06f},
	{XFXSamplerModule::PLAY_START, 0, 116.f, 131.06f},
	{XFXSamplerModule::PLAY_LENGTH, 0, 180.f, 131.06f},
	{XFXSamplerModule::PLAY_ROOT, 0, 244.f, 131.06f},
	{XFXSamplerModule::PLAY_PITCH, 0, 308.f, 131.06f},
	{XFXSamplerModule::SAMPLE_ATTACK, 0, 84.f, 175.26f},
	{XFXSamplerModule::SAMPLE_RELEASE, 0, 148.f, 175.26f},
	{XFXSamplerModule::PLAY_SPEED, 0, 212.f, 175.26f},
	{XFXSamplerModule::PLAY_GLIDE, 0, 276.f, 175.26f},
	{XFXSamplerModule::LOOP_INPUT, 1, 52.f, 131.06f},
	{XFXSamplerModule::LOOP_FEEDBACK, 1, 116.f, 131.06f},
	{XFXSamplerModule::LOOP_FADE, 1, 180.f, 131.06f},
	{XFXSamplerModule::LOOP_THRESHOLD, 1, 244.f, 131.06f},
	{XFXSamplerModule::LOOP_MIX, 1, 308.f, 131.06f},
	{XFXSamplerModule::LOOP_QUANTIZE, 1, 116.f, 175.26f},
	{XFXSamplerModule::LOOP_BARS, 1, 180.f, 175.26f},
	{XFXSamplerModule::LOOP_REC_MODE, 1, 244.f, 175.26f},
	{XFXSamplerModule::PLAY_SLICES, -1, 0.f, 0.f},
	{XFXSamplerModule::PLAY_SLICE, -1, 0.f, 0.f},
	{XFXSamplerModule::PLAY_DIRECTION, -1, 0.f, 0.f},
	{XFXSamplerModule::GRAIN_SIZE, 2, 52.f, 175.26f},
	{XFXSamplerModule::GRAIN_DENSITY, 2, 84.f, 131.06f},
	{XFXSamplerModule::GRAIN_POSITION, 2, 148.f, 131.06f},
	{XFXSamplerModule::GRAIN_SPRAY, 2, 212.f, 131.06f},
	{XFXSamplerModule::GRAIN_SCAN, 2, 276.f, 131.06f},
	{XFXSamplerModule::GRAIN_SHAPE, 2, 116.f, 175.26f},
	{XFXSamplerModule::GRAIN_DETUNE, 2, 180.f, 175.26f},
	{XFXSamplerModule::GRAIN_SPREAD, 2, 244.f, 175.26f},
	{XFXSamplerModule::GRAIN_BLUR, 2, 308.f, 175.26f},
};

struct XFXSamplerWidget : ModuleWidget {
	XFXSamplerModule* mod = NULL;
	Widget* knobs[40];
	int knobTab[40];
	int knobCount = 0;
	int shown = -1;
	std::shared_ptr<window::Svg> panels[3];

	explicit XFXSamplerWidget(XFXSamplerModule* module) {
		setModule(module);
		mod = module;
		for (int i = 0; i < 3; i++)
			panels[i] = loadResSvg(string::f("res/XFXSamplerPanel%d.svg", i));
		int initial = module ? module->tab : 0;
		setPanel(panels[initial]);
		shown = initial;
		box.size = Vec(360, 380);
		addChild(createWidget<ScrewSilver>(Vec(RACK_GRID_WIDTH, 0)));
		addChild(createWidget<ScrewSilver>(Vec(box.size.x - 2 * RACK_GRID_WIDTH, 0)));
		addChild(createWidget<ScrewSilver>(Vec(RACK_GRID_WIDTH, RACK_GRID_HEIGHT - RACK_GRID_WIDTH)));
		addChild(createWidget<ScrewSilver>(Vec(box.size.x - 2 * RACK_GRID_WIDTH, RACK_GRID_HEIGHT - RACK_GRID_WIDTH)));

		static const float tabY[] = {52.f, 73.f, 94.f};
		for (int i = 0; i < 3; i++) {
			SamplerTabButton* b = new SamplerTabButton();
			b->module = module;
			b->index = i;
			b->box.pos = Vec(14.f, tabY[i]);
			b->box.size = Vec(42.18f, 17.f);
			addChild(b);
		}

		const int nKnobs = (int)(sizeof(kSamplerKnobs) / sizeof(kSamplerKnobs[0]));
		for (int i = 0; i < nKnobs; i++) {
			XFXSamplerKnob* k = createParamCentered<XFXSamplerKnob>(Vec(kSamplerKnobs[i].cx, kSamplerKnobs[i].cy), module, kSamplerKnobs[i].param);
			k->visible = kSamplerKnobs[i].tab == initial;
			addParam(k);
			knobs[knobCount] = k;
			knobTab[knobCount] = kSamplerKnobs[i].tab;
			knobCount++;
		}
		for (int i = 0; i < knobCount; i++)
			knobs[i]->visible = knobTab[i] == initial;

		addParam(createParamCentered<XFXSamplerEngineSwitch>(Vec(85.05f, 32.5f), module, XFXSamplerModule::PLAY_ENGINE));

		WaveDisplay* wave = new WaveDisplay();
		wave->module = module;
		wave->box.pos = Vec(66.51f, 56.f);
		wave->box.size = Vec(275.82f, 55.f);
		addChild(wave);
		for (int i = 0; i < 2; i++) {
			BankTab* bank = new BankTab();
			bank->module = module;
			bank->index = i;
			bank->box.pos = Vec(294.33f + i * 26.f, 35.f);
			bank->box.size = Vec(22.f, 15.f);
			addChild(bank);
		}

		auto addIn = [&](float cx, float cy, int id) {
			addInput(createInputCentered<XFXSamplerPort>(Vec(cx, cy), module, id));
		};
		auto addOut = [&](float cx, float cy, int id) {
			addOutput(createOutputCentered<XFXSamplerPort>(Vec(cx, cy), module, id));
		};
		addIn(34.73f, 279.3f, XFXSamplerModule::VOCT_INPUT);
		addIn(67.16f, 279.3f, XFXSamplerModule::GATE_INPUT);
		addIn(99.59f, 279.3f, XFXSamplerModule::VEL_INPUT);
		addParam(createParamCentered<XFXSamplerTrimKnob>(Vec(127.59f, 279.3f), module, XFXSamplerModule::SAMPLE_VEL));
		addIn(177.81f, 279.3f, XFXSamplerModule::CV1_INPUT);
		addIn(240.03f, 279.3f, XFXSamplerModule::CV2_INPUT);
		addIn(302.24f, 279.3f, XFXSamplerModule::CV3_INPUT);
		addParam(createParamCentered<XFXSamplerTrimKnob>(Vec(205.81f, 279.3f), module, XFXSamplerModule::CV_ATTEN1));
		addParam(createParamCentered<XFXSamplerTrimKnob>(Vec(268.03f, 279.3f), module, XFXSamplerModule::CV_ATTEN2));
		addParam(createParamCentered<XFXSamplerTrimKnob>(Vec(330.24f, 279.3f), module, XFXSamplerModule::CV_ATTEN3));
		addIn(38.f, 324.7f, XFXSamplerModule::IN_L_INPUT);
		addIn(78.f, 324.7f, XFXSamplerModule::IN_R_INPUT);
		addParam(createParamCentered<XFXSamplerSwitch>(Vec(115.70f, 324.7f), module, XFXSamplerModule::MONITOR_PARAM));
		addIn(163.835f, 324.7f, XFXSamplerModule::SYNC_INPUT);
		addIn(196.265f, 324.7f, XFXSamplerModule::REC_GATE_INPUT);
		addOut(228.695f, 324.7f, XFXSamplerModule::TRIG_OUTPUT);
		addOut(282.f, 324.7f, XFXSamplerModule::OUT_L_OUTPUT);
		addOut(322.f, 324.7f, XFXSamplerModule::OUT_R_OUTPUT);

		// Added last so the strip is the topmost hit target. A click that misses
		// a cell falls through to ModuleWidget::onButton, which opens the module menu.
		for (int i = 0; i < kLcdCells; i++) {
			LcdCell* cell = new LcdCell();
			cell->index = i;
			float x = samplerLcdCellX(i);
			cell->box.pos = Vec(x, kLcdY);
			float next = (i < kLcdCells - 1) ? samplerLcdCellX(i + 1) : (kLcdBoxX + kLcdBoxW);
			cell->box.size = Vec(next - x, kLcdHitH);
			cell->module = module;
			static const int cellParam[] = {
				XFXSamplerModule::FN_REC, XFXSamplerModule::FN_PLAY, XFXSamplerModule::FN_ODUB, XFXSamplerModule::FN_LOAD,
				XFXSamplerModule::FN_CROP, XFXSamplerModule::FN_REV, XFXSamplerModule::FN_SWAP
			};
			cell->paramId = cellParam[i];
			cell->initParamQuantity();
			addParam(cell);
		}
	}

	void applyTab(int tab) {
		if (tab == shown)
			return;
		shown = tab;
		if (mod)
			mod->shownTab = tab;
		if (panels[tab])
			setPanel(panels[tab]);
		for (int i = 0; i < knobCount; i++)
			knobs[i]->visible = knobTab[i] == tab;
	}

	void step() override {
		ModuleWidget::step();
		if (mod) {
			mod->refreshCvPorts();
			mod->applyPathClears();
			mod->drainHistory();
		}
		applyTab(mod ? mod->tab : 0);
	}

	void onPathDrop(const PathDropEvent& e) override {
		if (!mod)
			return;
		for (const std::string& path : e.paths) {
			if (path.size() < 4)
				continue;
			std::string ext = path.substr(path.size() - 4);
			for (size_t i = 0; i < ext.size(); i++) {
				if (ext[i] >= 'A' && ext[i] <= 'Z')
					ext[i] = (char)(ext[i] - 'A' + 'a');
			}
			if (ext == ".wav") {
				mod->requestLoad(mod->store.active, path);
				e.consume(this);
				return;
			}
		}
	}

	void appendContextMenu(Menu* menu) override {
		XFXSamplerModule* m = dynamic_cast<XFXSamplerModule*>(module);
		if (!m)
			return;
		menu->addChild(new MenuSeparator);
		menu->addChild(createBoolPtrMenuItem("Sum outputs to mono", "", &m->sumMono));
		menu->addChild(createSubmenuItem("Key zones", string::f("%d", m->zoneCount), [=](Menu* sub) {
			sub->addChild(createMenuItem("Add zone", "", [=]() {
				if (m->zoneCount < kSamplerZones) {
					int i = m->zoneCount++;
					m->zones[i].enabled = 1;
					m->zones[i].keyLo = 0;
					m->zones[i].keyHi = 127;
					m->zones[i].velLo = 0.f;
					m->zones[i].velHi = 10.f;
					m->zones[i].root = 60;
					m->zones[i].track = 1;
				}
			}));
			sub->addChild(createMenuItem("Clear zones", "", [=]() {
				m->zoneCount = 0;
				m->clearZones();
			}));
			for (int i = 0; i < m->zoneCount; i++) {
				sub->addChild(createSubmenuItem(string::f("Zone %d", i + 1), "", [=](Menu* z) {
					z->addChild(createMenuItem("Key low -", "", [=]() { if (m->zones[i].keyLo > 0) m->zones[i].keyLo--; }));
					z->addChild(createMenuItem("Key low +", "", [=]() { if (m->zones[i].keyLo < 127) m->zones[i].keyLo++; }));
					z->addChild(createMenuItem("Key high -", "", [=]() { if (m->zones[i].keyHi > 0) m->zones[i].keyHi--; }));
					z->addChild(createMenuItem("Key high +", "", [=]() { if (m->zones[i].keyHi < 127) m->zones[i].keyHi++; }));
					z->addChild(createMenuItem("Root -", "", [=]() { if (m->zones[i].root > 0) m->zones[i].root--; }));
					z->addChild(createMenuItem("Root +", "", [=]() { if (m->zones[i].root < 127) m->zones[i].root++; }));
					z->addChild(createMenuItem("Velocity low -", "", [=]() { if (m->zones[i].velLo > 0.f) m->zones[i].velLo -= 1.f; }));
					z->addChild(createMenuItem("Velocity low +", "", [=]() { if (m->zones[i].velLo < 10.f) m->zones[i].velLo += 1.f; }));
					z->addChild(createMenuItem("Velocity high -", "", [=]() { if (m->zones[i].velHi > 0.f) m->zones[i].velHi -= 1.f; }));
					z->addChild(createMenuItem("Velocity high +", "", [=]() { if (m->zones[i].velHi < 10.f) m->zones[i].velHi += 1.f; }));
					z->addChild(createMenuItem(m->zones[i].track ? "Pitch tracking on" : "Pitch tracking off", "", [=]() {
						m->zones[i].track = m->zones[i].track ? 0 : 1;
					}));
				}));
			}
		}));
		for (int which = 0; which < XFXSamplerModule::kCvCount; which++) {
			// Copy the index. The submenu is built later, on hover, and the
			// row's label is refreshed from the module every frame so a click
			// cannot leave the old checkmark on screen.
			const int cv = which;
			struct CvTargetItem : MenuItem {
				XFXSamplerModule* module;
				int which;
				void step() override {
					text = string::f("CV %d target", which + 1);
					rightText = module->cvTargetName(which) + "  " + RIGHT_ARROW;
					MenuItem::step();
				}
				ui::Menu* createChildMenu() override {
					ui::Menu* sub = new ui::Menu;
					auto add = [=](int id, std::string name) {
						sub->addChild(createCheckMenuItem(name, "",
							[=]() { return module->getCvTarget(which) == id; },
							[=]() { module->setCvTarget(which, id); },
							false, true));
					};
					add(-1, "Unassigned");
					add(kTargetVelocity, "Velocity");
					add(kTargetPhasor, "Phasor");
					add(kTargetDivide, "Divide");
					add(kTargetMultiply, "Multiply");
					for (int p = 0; p < XFXSamplerModule::CV_ATTEN1; p++) {
						if (p == XFXSamplerModule::FN_UNDO)
							continue;
						const int id = p;
						std::string name = module->paramQuantities[id] ? module->paramQuantities[id]->name : "Parameter";
						add(id, name);
					}
					return sub;
				}
			};
			CvTargetItem* item = new CvTargetItem;
			item->module = m;
			item->which = cv;
			menu->addChild(item);
		}
		menu->addChild(createSubmenuItem("Playback", "", [=](Menu* sub) {
			sub->addChild(createMenuItem("Append", m->params[XFXSamplerModule::FN_MULT].getValue() > 0.5f ? "✓" : "", [=]() {
				float v = m->params[XFXSamplerModule::FN_MULT].getValue() > 0.5f ? 0.f : 1.f;
				m->params[XFXSamplerModule::FN_MULT].setValue(v);
			}));
			sub->addChild(createSubmenuItem("Multiply", string::f("%dx", m->multiplyRatio), [=](Menu* ratio) {
				auto pick = [=](int times) {
					m->multiplyRatio = times;
					m->requestMultiply = times;
				};
				ratio->addChild(createMenuItem("2x", m->multiplyRatio == 2 ? "✓" : "", [=]() { pick(2); }));
				ratio->addChild(createMenuItem("3x", m->multiplyRatio == 3 ? "✓" : "", [=]() { pick(3); }));
				ratio->addChild(createMenuItem("4x", m->multiplyRatio == 4 ? "✓" : "", [=]() { pick(4); }));
			}));
			const char* afterName = "Stop";
			if (m->afterRecord == 1)
				afterName = "Play";
			else if (m->afterRecord == 2)
				afterName = "Overdub";
			sub->addChild(createSubmenuItem("After record", afterName, [=](Menu* mode) {
				mode->addChild(createMenuItem("Stop", m->afterRecord == 0 ? "✓" : "", [=]() { m->afterRecord = 0; }));
				mode->addChild(createMenuItem("Play", m->afterRecord == 1 ? "✓" : "", [=]() { m->afterRecord = 1; }));
				mode->addChild(createMenuItem("Overdub", m->afterRecord == 2 ? "✓" : "", [=]() { m->afterRecord = 2; }));
			}));
			sub->addChild(createSubmenuItem("Divide", "1/2", [=](Menu* ratio) {
				ratio->addChild(createMenuItem("1/2", "", [=]() { m->requestDivide = 2; }));
				ratio->addChild(createMenuItem("1/3", "", [=]() { m->requestDivide = 3; }));
				ratio->addChild(createMenuItem("1/4", "", [=]() { m->requestDivide = 4; }));
			}));
			auto nudge = [=](int id, int delta, int lo, int hi) {
				int v = (int)(m->params[id].getValue() + 0.5f) + delta;
				if (v < lo)
					v = lo;
				if (v > hi)
					v = hi;
				m->params[id].setValue((float)v);
			};
			sub->addChild(createMenuItem("Slices -", "", [=]() { nudge(XFXSamplerModule::PLAY_SLICES, -1, 0, 63); }));
			sub->addChild(createMenuItem("Slices +", "", [=]() { nudge(XFXSamplerModule::PLAY_SLICES, 1, 0, 63); }));
			sub->addChild(createMenuItem("Slice -", "", [=]() { nudge(XFXSamplerModule::PLAY_SLICE, -1, 0, 63); }));
			sub->addChild(createMenuItem("Slice +", "", [=]() { nudge(XFXSamplerModule::PLAY_SLICE, 1, 0, 63); }));
			sub->addChild(createMenuItem("Direction forward", "", [=]() { m->params[XFXSamplerModule::PLAY_DIRECTION].setValue(0.f); }));
			sub->addChild(createMenuItem("Direction reverse", "", [=]() { m->params[XFXSamplerModule::PLAY_DIRECTION].setValue(1.f); }));
			sub->addChild(createMenuItem("Direction ping-pong", "", [=]() { m->params[XFXSamplerModule::PLAY_DIRECTION].setValue(2.f); }));
		}));
		auto fitLengthLabel = [=]() -> std::string {
			int v = m->fitLength.load();
			if (v == 0)
				return "Off";
			if (v < 0)
				return "Auto";
			return string::f("%d %s", v, v == 1 ? "beat" : "beats");
		};
		menu->addChild(createSubmenuItem("Fit length", fitLengthLabel(), [=](Menu* sub) {
			auto add = [=](int id, const char* name) {
				sub->addChild(createMenuItem(name, m->fitLength.load() == id ? "✓" : "", [=]() {
					m->fitLength.store(id);
				}));
			};
			add(0, "Off");
			add(-1, "Auto");
			add(1, "1 beat");
			add(2, "2 beats");
			add(4, "4 beats");
			add(8, "8 beats");
			add(16, "16 beats");
			add(32, "32 beats");
			add(64, "64 beats");
		}));
		menu->addChild(createSubmenuItem("Fit mode", m->fitMode.load() ? "Keep pitch" : "Varispeed", [=](Menu* sub) {
			sub->addChild(createMenuItem("Varispeed", m->fitMode.load() == 0 ? "✓" : "", [=]() { m->fitMode.store(0); }));
			sub->addChild(createMenuItem("Keep pitch", m->fitMode.load() == 1 ? "✓" : "", [=]() { m->fitMode.store(1); }));
		}));
		menu->addChild(createBoolPtrMenuItem("Gate stops at end", "", &m->gateStopsAtEnd));
		menu->addChild(createSubmenuItem("Crop threshold", string::f("%d dBFS", (int)m->cropThresholdDb), [=](Menu* sub) {
			static const int levels[] = {-72, -60, -48, -36, -24};
			for (int i = 0; i < 5; i++) {
				int db = levels[i];
				sub->addChild(createMenuItem(string::f("%d dBFS", db), (int)m->cropThresholdDb == db ? "✓" : "", [=]() {
					m->cropThresholdDb = (float)db;
				}));
			}
		}));
		menu->addChild(createMenuItem("Clear current slot", "Shift-click SWAP", [=]() {
			m->requestClear = 1;
		}));
		menu->addChild(createMenuItem("Clear all buffers (A & B)", "", [=]() {
			m->requestClear = 2;
		}));
		const char* bgName = "Opposite slot (manual swap)";
		if (m->bgRecord == 1)
			bgName = "Opposite slot (auto-swap on stop)";
		else if (m->bgRecord == 2)
			bgName = "Same slot (no background swap)";
		menu->addChild(createSubmenuItem("Background recording", bgName, [=](Menu* sub) {
			sub->addChild(createMenuItem("Opposite slot (manual swap)", m->bgRecord == 0 ? "✓" : "", [=]() { m->bgRecord = 0; }));
			sub->addChild(createMenuItem("Opposite slot (auto-swap on stop)", m->bgRecord == 1 ? "✓" : "", [=]() { m->bgRecord = 1; }));
			sub->addChild(createMenuItem("Same slot (no background swap)", m->bgRecord == 2 ? "✓" : "", [=]() { m->bgRecord = 2; }));
		}));
		menu->addChild(createSubmenuItem("Dynamic silence release", string::f("%d ms", m->dynReleaseMs), [=](Menu* sub) {
			static const int times[] = {50, 100, 200, 400};
			for (int i = 0; i < 4; i++) {
				int ms = times[i];
				sub->addChild(createMenuItem(ms == 400 ? "400 ms (default)" : string::f("%d ms", ms), m->dynReleaseMs == ms ? "✓" : "", [=]() {
					m->dynReleaseMs = ms;
				}));
			}
		}));
		menu->addChild(createSubmenuItem("Interpolation", m->interp ? "Cubic" : "Linear", [=](Menu* sub) {
			sub->addChild(createMenuItem("Linear", m->interp == 0 ? "✓" : "", [=]() { m->interp = 0; }));
			sub->addChild(createMenuItem("Cubic", m->interp == 1 ? "✓" : "", [=]() { m->interp = 1; }));
		}));
		auto wavMenu = [=](int buffer, bool save) {
			const char* label = save
				? (buffer == 0 ? "Save A as WAV..." : "Save B as WAV...")
				: (buffer == 0 ? "Load WAV into A..." : "Load WAV into B...");
			menu->addChild(createMenuItem(label, "", [=]() {
				osdialog_filters* filters = osdialog_filters_parse("WAV:wav");
				char* path = osdialog_file(save ? OSDIALOG_SAVE : OSDIALOG_OPEN, NULL, save ? "loop.wav" : NULL, filters);
				if (path) {
					if (save)
						m->requestSave(buffer, path);
					else
						m->requestLoad(buffer, path);
					std::free(path);
				}
				osdialog_filters_free(filters);
			}));
		};
		wavMenu(0, false);
		wavMenu(1, false);
		wavMenu(0, true);
		wavMenu(1, true);
	}
};

Model* modelXFXSampler = createModel<XFXSamplerModule, XFXSamplerWidget>("Sampler");

// Harness only. The plugin build leaves this unset, same as CHAIN_SELF_TEST.
#ifdef SAMPLER_SELF_TEST

static int samplerFail(bool ok, const char* msg) {
	if (ok)
		return 0;
	std::fprintf(stderr, "FAIL sampler: %s\n", msg);
	return 1;
}

static void releaseSamplerWidget(XFXSamplerWidget* w) {
	if (!w)
		return;
	// ~PortWidget clears cables through APP->scene when its module is set, and
	// ~ModuleWidget deletes the module through APP->engine. The harness has neither.
	for (Widget* child : w->children) {
		if (auto* port = dynamic_cast<PortWidget*>(child))
			port->module = NULL;
	}
	Module* module = w->module;
	w->module = NULL;
	delete w;
	delete module;
}


int samplerCheckAll(const char* pluginDir) {
	int fails = 0;
	Context* previous = contextGet();
	Context ctx;
	ctx.event = new widget::EventState;
	contextSet(&ctx);
	Plugin* plugin = new Plugin;
	plugin->path = pluginDir ? pluginDir : "";
	pluginInstance = plugin;


	XFXSamplerModule* m = new XFXSamplerModule;
	m->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
	m->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
	fails += samplerFail(modelXFXSampler->slug == "Sampler", "module slug is Sampler");
	fails += samplerFail(std::string(m->outputInfos[XFXSamplerModule::TRIG_OUTPUT]->name) == "End of cycle (loop wrap / one-shot end)", "EOC output name");
	fails += samplerFail(XFXSamplerModule::NUM_PARAMS == 45, "param count");
	auto* mix = m->paramQuantities[XFXSamplerModule::LOOP_MIX];
	mix->setDisplayValue(25.f);
	fails += samplerFail(XFXSamplerModule::NUM_INPUTS == 10, "input id count");
	fails += samplerFail(XFXSamplerModule::NUM_OUTPUTS == 3, "output id count");
	fails += samplerFail(std::fabs(m->params[XFXSamplerModule::PLAY_SPEED].getValue() - 1.f) < 1e-6f, "speed default");
	fails += samplerFail(std::fabs(mix->getDisplayValue() - 25.f) < 1e-3f, "mix display round trip");
	m->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);

	// Record a short loop, then play it on two pitch channels, the Wave way.
	Module::ProcessArgs args;
	args.sampleRate = 48000.f;
	args.sampleTime = 1.f / 48000.f;
	m->params[XFXSamplerModule::FN_REC].setValue(1.f);
	m->inputs[XFXSamplerModule::IN_L_INPUT].channels = 1;
	for (int i = 0; i < 2000; i++) {
		float s = 5.f * std::sin(2.f * 3.14159265f * 220.f * i / 48000.f);
		m->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(s, 0);
		m->process(args);
	}
	m->params[XFXSamplerModule::FN_REC].setValue(0.f);
	m->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
	// A disconnected output stays at 0 channels; pretend cables are attached.
	m->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 16;
	m->outputs[XFXSamplerModule::OUT_R_OUTPUT].channels = 16;
	m->outputs[XFXSamplerModule::TRIG_OUTPUT].channels = 16;
	m->inputs[XFXSamplerModule::VOCT_INPUT].channels = 4;
	for (int c = 0; c < 4; c++)
		m->inputs[XFXSamplerModule::VOCT_INPUT].setVoltage(0.f, c);
	m->inputs[XFXSamplerModule::VOCT_INPUT].setVoltage(1.f, 1);
	m->process(args);
	fails += samplerFail(m->outputs[XFXSamplerModule::OUT_L_OUTPUT].getChannels() == 4, "four pitch channels");
	fails += samplerFail(samplerFinite(m->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0)), "channel 0 finite");
	fails += samplerFail(samplerFinite(m->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(1)), "channel 1 finite");

	float e0 = 0.f, e1 = 0.f;
	for (int i = 0; i < 400; i++) {
		m->process(args);
		e0 += std::fabs(m->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0));
		e1 += std::fabs(m->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(1));
	}
	fails += samplerFail(e0 > 1.f && e1 > 1.f, "both voices play");
	int heads = 0;
	for (int c = 0; c < 4; c++) {
		if (m->playheadCh[c].load(std::memory_order_relaxed) >= 0.f)
			heads++;
	}
	fails += samplerFail(heads == 4, "each pitch channel has a playhead");
	fails += samplerFail(std::fabs(m->playheadCh[0].load() - m->playheadNorm.load()) < 1e-4f, "channel 1 playhead is the primary head");

	// Four one-shot voices, different pitches, and a gate that releases only channel 1.
	{
		XFXSamplerModule* poly = new XFXSamplerModule;
		poly->params[XFXSamplerModule::PLAY_MODE].setValue(0.f);
		poly->params[XFXSamplerModule::PLAY_ENGINE].setValue(0.f);
		poly->params[XFXSamplerModule::SAMPLE_ATTACK].setValue(0.f);
		poly->params[XFXSamplerModule::SAMPLE_RELEASE].setValue(0.35f);
		poly->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 4;
		const int pN = 4800;
		for (int i = 0; i < pN; i++) {
			float s = 0.5f * std::sin(2.f * 3.14159265f * 220.f * (float)i / 48000.f);
			poly->store.write(0, i, s, s);
		}
		poly->inputs[XFXSamplerModule::VOCT_INPUT].channels = 4;
		poly->inputs[XFXSamplerModule::GATE_INPUT].channels = 4;
		for (int c = 0; c < 4; c++) {
			poly->inputs[XFXSamplerModule::VOCT_INPUT].setVoltage(c == 0 ? 0.f : 1.f, c);
			poly->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, c);
		}
		int c0 = 0, c3 = 0;
		float p0 = 0.f, p3 = 0.f;
		const int nHz = 2400;
		for (int i = 0; i < nHz; i++) {
			poly->process(args);
			float y0 = poly->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
			float y3 = poly->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(3);
			if (i > 0 && p0 <= 0.f && y0 > 0.f)
				c0++;
			if (i > 0 && p3 <= 0.f && y3 > 0.f)
				c3++;
			p0 = y0;
			p3 = y3;
		}
		float hz0 = c0 * 48000.f / (float)nHz;
		float hz3 = c3 * 48000.f / (float)nHz;
		std::printf("poly voices ch0 %.1f Hz ch3 %.1f Hz channels %d\n", hz0, hz3, poly->outputs[XFXSamplerModule::OUT_L_OUTPUT].getChannels());
		fails += samplerFail(poly->outputs[XFXSamplerModule::OUT_L_OUTPUT].getChannels() == 4, "one-shot follows four gates");
		fails += samplerFail(hz0 > 180.f && hz0 < 260.f, "channel 0 plays the buffer pitch");
		fails += samplerFail(hz3 > 400.f && hz3 < 500.f, "channel 3 plays an octave higher");
		poly->params[XFXSamplerModule::PLAY_MODE].setValue(3.f);
		for (int c = 0; c < 4; c++)
			poly->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(0.f, c);
		for (int i = 0; i < 2000; i++)
			poly->process(args);
		for (int c = 0; c < 4; c++)
			poly->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, c);
		for (int i = 0; i < 1000; i++)
			poly->process(args);
		poly->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(0.f, 1);
		for (int i = 0; i < 8000; i++)
			poly->process(args);
		double held = 0.0, released = 0.0;
		for (int i = 0; i < 400; i++) {
			poly->process(args);
			held += std::fabs(poly->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0));
			released += std::fabs(poly->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(1));
		}
		std::printf("poly release held %.2f released %.2f\n", held, released);
		fails += samplerFail(held > 5.f, "a held gate keeps its voice");
		fails += samplerFail(released < held * 0.15f, "a released gate silences only that voice");
		delete poly;
	}

	// Polyphonic Loop fades a released voice. A hard cut would jump by about the sample itself.
	{
		XFXSamplerModule* loop = new XFXSamplerModule;
		loop->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		loop->params[XFXSamplerModule::PLAY_ENGINE].setValue(0.f);
		loop->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		loop->params[XFXSamplerModule::SAMPLE_ATTACK].setValue(0.f);
		loop->params[XFXSamplerModule::SAMPLE_RELEASE].setValue(0.f);
		const int nLoop = 4800;
		for (int i = 0; i < nLoop; i++) {
			float s = 0.5f * std::sin(2.f * 3.14159265f * 220.f * (float)i / 48000.f);
			loop->store.write(0, i, s, s);
		}
		loop->inputs[XFXSamplerModule::VOCT_INPUT].channels = 4;
		loop->inputs[XFXSamplerModule::GATE_INPUT].channels = 4;
		for (int c = 0; c < 4; c++) {
			loop->inputs[XFXSamplerModule::VOCT_INPUT].setVoltage(0.f, c);
			loop->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, c);
		}
		for (int i = 0; i < 1000; i++)
			loop->process(args);
		float prev = loop->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(1);
		float steady = 0.f;
		for (int i = 0; i < 2000; i++) {
			loop->process(args);
			float y = loop->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(1);
			float d = std::fabs(y - prev);
			if (d > steady)
				steady = d;
			prev = y;
		}
		loop->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(0.f, 1);
		float released = 0.f;
		float tail = 0.f;
		float held = 0.f;
		for (int i = 0; i < 2000; i++) {
			loop->process(args);
			float y = loop->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(1);
			float d = std::fabs(y - prev);
			if (d > released)
				released = d;
			prev = y;
			held += std::fabs(loop->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0));
			if (i >= 1600)
				tail += std::fabs(y);
		}
		std::printf("poly loop release steady %.4f release %.4f ratio %.3f tail %.3f held %.3f\n", steady, released, steady > 0.f ? released / steady : 0.f, tail, held);
		fails += samplerFail(steady > 0.02f, "poly loop steady slope is audible");
		fails += samplerFail(released <= steady * 1.2f, "poly loop release stays within the signal slope");
		fails += samplerFail(tail < 1.f, "poly loop release reaches silence");
		fails += samplerFail(held > 50.f, "a held poly loop voice keeps playing");
		delete loop;
	}

	// A gate that is already high when Loop becomes active starts on that sample.
	{
		XFXSamplerModule* held = new XFXSamplerModule;
		held->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		held->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		held->params[XFXSamplerModule::FN_PLAY].setValue(0.f);
		for (int i = 0; i < 64; i++)
			held->store.write(0, i, 0.5f, 0.5f);
		held->inputs[XFXSamplerModule::GATE_INPUT].channels = 1;
		held->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
		held->process(args);
		float mono = held->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
		std::printf("loop gate already high mono %.3f play %.0f\n", mono, held->params[XFXSamplerModule::FN_PLAY].getValue());
		fails += samplerFail(held->params[XFXSamplerModule::FN_PLAY].getValue() > 0.5f, "a held gate raises play when loop starts");
		fails += samplerFail(std::fabs(mono) > 1.f, "a held gate starts loop playback within one sample");
		held->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(0.f, 0);
		held->process(args);
		held->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
		held->process(args);
		fails += samplerFail(held->params[XFXSamplerModule::FN_PLAY].getValue() < 0.5f, "the next rising edge still toggles loop play");
		delete held;

		XFXSamplerModule* switched = new XFXSamplerModule;
		switched->params[XFXSamplerModule::PLAY_MODE].setValue(0.f);
		switched->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		for (int i = 0; i < 64; i++)
			switched->store.write(0, i, 0.5f, 0.5f);
		switched->inputs[XFXSamplerModule::GATE_INPUT].channels = 1;
		switched->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
		switched->process(args);
		switched->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		switched->params[XFXSamplerModule::FN_PLAY].setValue(0.f);
		switched->process(args);
		fails += samplerFail(switched->params[XFXSamplerModule::FN_PLAY].getValue() > 0.5f, "switching to loop with a held gate raises play");
		fails += samplerFail(std::fabs(switched->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0)) > 1.f, "switching to loop starts on that sample");
		delete switched;

		XFXSamplerModule* polyHeld = new XFXSamplerModule;
		polyHeld->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		polyHeld->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		polyHeld->params[XFXSamplerModule::FN_PLAY].setValue(0.f);
		for (int i = 0; i < 64; i++)
			polyHeld->store.write(0, i, 0.5f, 0.5f);
		polyHeld->inputs[XFXSamplerModule::GATE_INPUT].channels = 2;
		polyHeld->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
		polyHeld->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 1);
		polyHeld->process(args);
		float a = polyHeld->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
		float b = polyHeld->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(1);
		std::printf("loop gate already high poly %.3f %.3f\n", a, b);
		fails += samplerFail(std::fabs(a) > 1.f && std::fabs(b) > 1.f, "each held poly gate starts its voice within one sample");
		delete polyHeld;
	}

	m->zoneCount = 1;
	m->zones[0].enabled = 1;
	m->zones[0].keyLo = 60;
	m->zones[0].keyHi = 71;
	m->zones[0].velLo = 0.f;
	m->zones[0].velHi = 10.f;
	m->zones[0].root = 60;
	m->zones[0].track = 1;
	float z0 = 0.f, z1 = 0.f;
	for (int i = 0; i < 200; i++) {
		m->process(args);
		z0 += std::fabs(m->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0));
		z1 += std::fabs(m->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(1));
	}
	fails += samplerFail(z0 > 1.f, "zone keeps the root note");
	fails += samplerFail(z1 < 1e-3f, "zone silences a note outside the key range");

	m->sumMono = true;
	m->process(args);
	fails += samplerFail(m->outputs[XFXSamplerModule::OUT_L_OUTPUT].getChannels() == 1, "sum to mono");

	json_t* saved = m->dataToJson();
	XFXSamplerModule* m2 = new XFXSamplerModule;
	m2->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
	m2->dataFromJson(saved);
	json_decref(saved);
	fails += samplerFail(m2->zoneCount == 1, "zone count reloads");
	fails += samplerFail(m2->zones[0].keyLo == 60 && m2->zones[0].keyHi == 71, "zone keys reload");
	fails += samplerFail(m2->params[XFXSamplerModule::FN_PLAY].getValue() == 0.f, "transport loads stopped");
	fails += samplerFail(samplerVoiceCount(0, 0) == 1, "empty pitch and gate is one voice");
	fails += samplerFail(samplerVoiceCount(7, 3) == 7, "voice count follows the wider input");
	fails += samplerFail(samplerVoiceCount(20, 1) == 16, "voice count caps at 16");
	fails += samplerFail(samplerNote(0.f) == 60, "0 V is MIDI 60");
	fails += samplerFail(samplerNote(1.f) == 72, "1 V is MIDI 72");
	fails += samplerFail(samplerNote(-1.f) == 48, "-1 V is MIDI 48");
	fails += samplerFail(m->store.allocsInProcess.load() == 0, "record and play allocate nothing on the audio thread");
	fails += samplerFail(kMaxPages * kPageFrames >= 120 * 96000, "page table covers 120 seconds at 96 kHz");

	{
		SamplerStore pages;
		fails += samplerFail(pages.write(0, 16383, 0.25f, -0.5f), "write the end of a page");
		fails += samplerFail(pages.write(0, 16384, -0.25f, 0.5f), "write the next page");
		float l = 0.f, r = 0.f;
		pages.read(0, 16383, l, r);
		fails += samplerFail(std::fabs(l - 0.25f) < 1e-6f && std::fabs(r + 0.5f) < 1e-6f, "read across a page boundary");
		pages.read(0, 16384, l, r);
		fails += samplerFail(std::fabs(l + 0.25f) < 1e-6f && std::fabs(r - 0.5f) < 1e-6f, "read the second page");
		int before = pages.poolFill.load();
		for (int i = 0; i < 12; i++)
			pages.popSpare();
		bool grew = false;
		for (int i = 0; i < 100 && !grew; i++) {
			std::this_thread::sleep_for(std::chrono::milliseconds(20));
			if (pages.poolFill.load() > before)
				grew = true;
		}
		fails += samplerFail(grew, "worker tops up the spare pool");
	}

	XFXSamplerModule* loop = new XFXSamplerModule;
	loop->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
	loop->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
	Module::ProcessArgs pargs;
	pargs.sampleRate = 48000.f;
	pargs.sampleTime = 1.f / 48000.f;
	loop->inputs[XFXSamplerModule::IN_L_INPUT].channels = 1;
	loop->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 16;
	loop->outputs[XFXSamplerModule::OUT_R_OUTPUT].channels = 16;
	loop->outputs[XFXSamplerModule::TRIG_OUTPUT].channels = 16;
	loop->params[XFXSamplerModule::FN_REC].setValue(1.f);
	for (int i = 0; i < 64; i++) {
		loop->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(2.5f, 0);
		loop->process(pargs);
	}
	loop->params[XFXSamplerModule::FN_REC].setValue(0.f);
	fails += samplerFail(loop->store.length(0) == 64, "first loop is 64 frames");
	float stored = 0.f, storedR = 0.f;
	loop->store.read(0, 0, stored, storedR);
	fails += samplerFail(std::fabs(stored - 0.5f) < 2e-3f, "recorded level is the internal sample");

	loop->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
	loop->params[XFXSamplerModule::FN_ODUB].setValue(1.f);
	loop->params[XFXSamplerModule::LOOP_FEEDBACK].setValue(0.f);
	loop->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(0.f, 0);
	for (int i = 0; i < 64; i++)
		loop->process(pargs);
	loop->store.read(0, 3, stored, storedR);
	fails += samplerFail(std::fabs(stored) < 1e-3f, "overdub with zero feedback replaces the loop");
	loop->params[XFXSamplerModule::FN_ODUB].setValue(0.f);
	loop->params[XFXSamplerModule::FN_PLAY].setValue(0.f);
	loop->process(pargs);
	loop->params[XFXSamplerModule::FN_REC].setValue(1.f);
	for (int i = 0; i < 32; i++) {
		loop->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(2.5f, 0);
		loop->process(pargs);
	}
	loop->params[XFXSamplerModule::FN_REC].setValue(0.f);
	loop->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
	loop->params[XFXSamplerModule::FN_ODUB].setValue(1.f);
	loop->params[XFXSamplerModule::LOOP_FEEDBACK].setValue(1.f);
	loop->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(2.5f, 0);
	for (int i = 0; i < 32; i++)
		loop->process(pargs);
	float mixMax = 0.f;
	int mixN = loop->store.length(0);
	int mixed = 0;
	for (int i = 0; i < mixN; i++) {
		float sl = 0.f, sr = 0.f;
		loop->store.read(0, i, sl, sr);
		if (sl > mixMax)
			mixMax = sl;
		if (sl > 0.7f)
			mixed++;
	}
	fails += samplerFail(mixMax > 0.7f && mixMax < 2.f && mixed > mixN / 2, "overdub with full feedback keeps the old loop and adds the input");
	loop->params[XFXSamplerModule::FN_ODUB].setValue(0.f);
	loop->process(pargs);
	loop->drainHistory();
	SamplerEditAction* odubHist = 0;
	for (;;) {
		SamplerEditAction* parked = loop->takeParked();
		if (!parked)
			break;
		if (parked->name == "XFX Sampler overdub") {
			delete odubHist;
			odubHist = parked;
		}
		else
			delete parked;
	}
	fails += samplerFail(odubHist && odubHist->name == "XFX Sampler overdub", "overdub pushes a Rack history action");
	if (odubHist) {
		odubHist->applyTo(loop, true);
		loop->process(pargs);
		delete odubHist;
	}
	loop->store.read(0, 3, stored, storedR);
	fails += samplerFail(std::fabs(stored - 0.5f) < 1e-3f, "undo restores the overdub");

	loop->onReset({});
	loop->inputs[XFXSamplerModule::IN_L_INPUT].channels = 1;
	loop->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 16;
	loop->outputs[XFXSamplerModule::OUT_R_OUTPUT].channels = 16;
	loop->outputs[XFXSamplerModule::TRIG_OUTPUT].channels = 16;
	loop->params[XFXSamplerModule::FN_REC].setValue(1.f);
	for (int i = 0; i < 40; i++) {
		loop->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(1.f, 0);
		loop->process(pargs);
	}
	loop->params[XFXSamplerModule::FN_REC].setValue(0.f);
	loop->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
	loop->params[XFXSamplerModule::FN_MULT].setValue(1.f);
	loop->params[XFXSamplerModule::LOOP_FEEDBACK].setValue(1.f);
	loop->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(0.f, 0);
	for (int i = 0; i < 40; i++)
		loop->process(pargs);
	loop->params[XFXSamplerModule::FN_MULT].setValue(0.f);
	fails += samplerFail(loop->store.length(loop->store.active) >= 80, "multiply extends the loop by another cycle");

	loop->loopClock = 4.0;
	loop->requestDivide = 1;
	loop->process(pargs);
	fails += samplerFail(loop->store.length(loop->store.active) == 40, "divide keeps the half under the playhead");

	loop->onReset({});
	loop->inputs[XFXSamplerModule::IN_L_INPUT].channels = 1;
	loop->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 16;
	loop->params[XFXSamplerModule::FN_REC].setValue(1.f);
	for (int i = 0; i < 30; i++) {
		loop->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(1.f, 0);
		loop->process(pargs);
	}
	loop->params[XFXSamplerModule::FN_REC].setValue(0.f);
	loop->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
	for (int i = 0; i < 10; i++)
		loop->process(pargs);
	loop->params[XFXSamplerModule::FN_INS].setValue(1.f);
	loop->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(5.f, 0);
	for (int i = 0; i < 4; i++)
		loop->process(pargs);
	loop->params[XFXSamplerModule::FN_INS].setValue(0.f);
	loop->process(pargs);
	fails += samplerFail(loop->store.length(0) == 34, "insert splices the new audio into the loop");
	float inserted = 0.f, insertedR = 0.f;
	loop->store.read(0, 12, inserted, insertedR);
	fails += samplerFail(std::fabs(inserted - 1.f) < 1e-3f, "inserted audio sits at the playhead");

	loop->onReset({});
	loop->inputs[XFXSamplerModule::IN_L_INPUT].channels = 1;
	loop->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 16;
	loop->outputs[XFXSamplerModule::TRIG_OUTPUT].channels = 16;
	loop->params[XFXSamplerModule::LOOP_FADE].setValue(0.f);
	loop->params[XFXSamplerModule::FN_REC].setValue(1.f);
	for (int i = 0; i < 32; i++) {
		loop->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(2.5f, 0);
		loop->process(pargs);
	}
	loop->params[XFXSamplerModule::FN_REC].setValue(0.f);
	loop->store.setLength(1, 32);
	loop->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
	loop->params[XFXSamplerModule::FN_SWAP].setValue(1.f);
	float lastOut = 2.5f;
	float maxStep = 0.f;
	float minOut = 10.f;
	float maxTrig = 0.f;
	for (int i = 0; i < 120; i++) {
		loop->process(pargs);
		float v = loop->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
		float step = std::fabs(v - lastOut);
		if (step > maxStep)
			maxStep = step;
		if (v < minOut)
			minOut = v;
		float trig = loop->outputs[XFXSamplerModule::TRIG_OUTPUT].getVoltage(0);
		if (trig > maxTrig)
			maxTrig = trig;
		lastOut = v;
	}
	fails += samplerFail(minOut < 0.4f, "swap reaches the other buffer");
	fails += samplerFail(maxStep < 1.f, "swap fades instead of clicking");
	fails += samplerFail(maxTrig > 5.f, "TRIG fires a 10 V pulse");

	loop->onReset({});
	loop->inputs[XFXSamplerModule::IN_L_INPUT].channels = 1;
	loop->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 16;
	loop->params[XFXSamplerModule::FN_REC].setValue(1.f);
	for (int i = 0; i < 16; i++) {
		loop->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage((float)i, 0);
		loop->process(pargs);
	}
	loop->params[XFXSamplerModule::FN_REC].setValue(0.f);
	loop->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
	loop->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
	loop->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(0.f, 0);
	loop->cvAssign[0] = kTargetPhasor;
	loop->inputs[XFXSamplerModule::CV1_INPUT].channels = 1;
	loop->inputs[XFXSamplerModule::CV1_INPUT].setVoltage(0.f, 0);
	loop->process(pargs);
	float phasorOut = loop->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
	fails += samplerFail(std::fabs(phasorOut - 0.f) < 0.2f, "phasor at 0 V reads the start of the loop");

	loop->onReset({});
	loop->inputs[XFXSamplerModule::IN_L_INPUT].channels = 1;
	loop->inputs[XFXSamplerModule::SYNC_INPUT].channels = 1;
	loop->params[XFXSamplerModule::LOOP_QUANTIZE].setValue(1.f);
	loop->params[XFXSamplerModule::FN_REC].setValue(1.f);
	for (int i = 0; i < 2200; i++) {
		float clock = ((i % 960) < 2) ? 5.f : 0.f;
		loop->inputs[XFXSamplerModule::SYNC_INPUT].setVoltage(clock, 0);
		loop->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(1.f, 0);
		if (i == 1400)
			loop->params[XFXSamplerModule::FN_REC].setValue(0.f);
		loop->process(pargs);
	}
	fails += samplerFail(loop->store.length(0) >= 1800 && loop->store.length(0) <= 2000, "quantize holds the record until the next beat");

	loop->onReset({});
	loop->inputs[XFXSamplerModule::IN_L_INPUT].channels = 1;
	loop->params[XFXSamplerModule::LOOP_REC_MODE].setValue(2.f);
	loop->params[XFXSamplerModule::LOOP_THRESHOLD].setValue(0.5f);
	loop->params[XFXSamplerModule::FN_REC].setValue(1.f);
	loop->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(0.f, 0);
	for (int i = 0; i < 30; i++)
		loop->process(pargs);
	fails += samplerFail(loop->store.length(0) == 0, "dynamic record stays idle under the threshold");
	loop->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(5.f, 0);
	for (int i = 0; i < 10; i++)
		loop->process(pargs);
	fails += samplerFail(loop->store.length(0) > 0, "dynamic record starts when the input crosses the threshold");

	loop->onReset({});
	loop->params[XFXSamplerModule::LOOP_REC_MODE].setValue(0.f);
	loop->params[XFXSamplerModule::LOOP_QUANTIZE].setValue(0.f);
	loop->params[XFXSamplerModule::LOOP_FEEDBACK].setValue(1.f);
	loop->inputs[XFXSamplerModule::IN_L_INPUT].channels = 1;
	loop->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 16;
	loop->params[XFXSamplerModule::FN_REC].setValue(1.f);
	for (int i = 0; i < 200; i++) {
		float s = 5.f * std::sin(2.f * 3.14159265f * 220.f * (float)i / 48000.f);
		loop->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(s, 0);
		loop->process(pargs);
	}
	loop->params[XFXSamplerModule::FN_REC].setValue(0.f);
	loop->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
	loop->params[XFXSamplerModule::PLAY_ENGINE].setValue(2.f);
	float stretchE = 0.f;
	bool stretchFinite = true;
	for (int i = 0; i < 300; i++) {
		loop->process(pargs);
		float v = loop->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
		stretchE += std::fabs(v);
		if (!samplerFinite(v))
			stretchFinite = false;
	}
	fails += samplerFail(stretchFinite && stretchE > 1.f, "stretch plays the loop");
	loop->params[XFXSamplerModule::PLAY_ENGINE].setValue(3.f);
	float grainE = 0.f;
	bool grainFinite = true;
	for (int i = 0; i < 400; i++) {
		loop->process(pargs);
		float v = loop->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
		grainE += std::fabs(v);
		if (!samplerFinite(v))
			grainFinite = false;
	}
	fails += samplerFail(grainFinite && grainE > 0.5f, "grain plays the loop");
	loop->params[XFXSamplerModule::PLAY_ENGINE].setValue(0.f);
	loop->params[XFXSamplerModule::GRAIN_BLUR].setValue(0.f);
	SamplerVoice dryVoice;
	dryVoice.rng = 1;
	dryVoice.reset();
	dryVoice.phase = 10.0;
	SamplerRender dry;
	dry.engine = 0;
	dry.timeRate = 1.f;
	dry.interp = 0;
	dry.sampleRate = 48000.f;
	dry.pitchRatio = 1.f;
	dry.blur = 0.f;
	dry.holdPhase = 1;
	dry.grainSize = 0.5f;
	dry.grainDensity = 0.5f;
	dry.grainPosition = 0.f;
	dry.grainSpray = 0.f;
	dry.grainScan = 1.f;
	dry.grainShape = 0.f;
	dry.grainDetune = 0.f;
	dry.grainSpread = 0.5f;
	float dryL = 0.f, dryR = 0.f;
	samplerVoiceRender(dryVoice, loop->store, 0, 0, loop->store.length(0), dry, dryL, dryR);
	float fileL = 0.f, fileR = 0.f;
	loop->store.read(0, 10, fileL, fileR);
	fails += samplerFail(std::fabs(dryL - fileL) < 1e-6f && std::fabs(dryR - fileR) < 1e-6f, "blur at zero matches the tape read");
	loop->params[XFXSamplerModule::GRAIN_BLUR].setValue(1.f);
	bool blurFinite = true;
	for (int i = 0; i < 200; i++) {
		loop->process(pargs);
		if (!samplerFinite(loop->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0)))
			blurFinite = false;
	}
	fails += samplerFail(blurFinite, "blur stays finite");
	fails += samplerFail(loop->store.allocsInProcess.load() == 0, "engines allocate nothing on the audio thread");

	float wavIn[8] = {0.1f, -0.2f, 0.3f, -0.4f, 0.5f, -0.6f, 0.7f, -0.8f};
	fails += samplerFail(samplerWavWriteFile(wavIn, 4, 2, 48000, "/tmp/xfx-sampler-test.wav"), "write a wav");
	float wavOut[8] = {};
	int wavFrames = 0, wavCh = 0, wavRate = 0;
	fails += samplerFail(samplerWavReadFile("/tmp/xfx-sampler-test.wav", wavOut, 4, &wavFrames, &wavCh, &wavRate), "read a wav");
	fails += samplerFail(wavFrames == 4 && wavCh == 2 && wavRate == 48000 && std::fabs(wavOut[0] - 0.1f) < 1e-5f, "wav round trip");
	{
		SamplerStore wavStore;
		fails += samplerFail(samplerStoreLoadWav(wavStore, 0, "/tmp/xfx-sampler-test.wav", 48000), "load a wav into a buffer");
		float l = 0.f, r = 0.f;
		wavStore.read(0, 0, l, r);
		fails += samplerFail(std::fabs(l - 0.1f) < 1e-5f && std::fabs(r + 0.2f) < 1e-5f, "loaded wav samples");
		for (int i = 0; i < 100; i++)
			wavStore.write(1, i, 0.5f, -0.25f);
		samplerResample(wavStore, 1, 48000, 96000);
		fails += samplerFail(wavStore.length(1) == 200, "resample doubles the length at double rate");
		wavStore.read(1, 40, l, r);
		fails += samplerFail(std::fabs(l - 0.5f) < 0.05f, "resample keeps a constant level");
	}

	{
		float many[24];
		for (int i = 0; i < 24; i++)
			many[i] = (i % 4 == 0) ? 0.25f : 0.01f * (float)i;
		fails += samplerFail(samplerWavWriteFile(many, 4, 4, 48000, "/tmp/xfx-sampler-4ch.wav"), "write a 4 channel wav");
		SamplerStore wide;
		fails += samplerFail(samplerStoreLoadWav(wide, 0, "/tmp/xfx-sampler-4ch.wav", 48000), "load a 4 channel wav");
		float l = 0.f, r = 0.f;
		wide.read(0, 0, l, r);
		fails += samplerFail(std::fabs(l - 0.25f) < 1e-4f, "4 channel wav keeps the first two channels");
		float six[12];
		for (int i = 0; i < 12; i++)
			six[i] = (i % 6 == 0) ? -0.4f : 0.05f;
		fails += samplerFail(samplerWavWriteFile(six, 2, 6, 44100, "/tmp/xfx-sampler-6ch.wav"), "write a 6 channel wav");
		fails += samplerFail(samplerStoreLoadWav(wide, 1, "/tmp/xfx-sampler-6ch.wav", 44100), "load a 6 channel wav");
		wide.read(1, 0, l, r);
		fails += samplerFail(std::fabs(l + 0.4f) < 1e-4f, "6 channel wav keeps the first channel");
	}

	loop->onReset({});
	loop->inputs[XFXSamplerModule::IN_L_INPUT].channels = 1;
	loop->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 16;
	for (int i = 0; i < 96000; i++)
		loop->store.write(0, i, 0.2f, 0.f);
	loop->loopClock = 48000.0;
	loop->params[XFXSamplerModule::FN_INS].setValue(1.f);
	loop->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(5.f, 0);
	for (int i = 0; i < 8; i++)
		loop->process(pargs);
	loop->params[XFXSamplerModule::FN_INS].setValue(0.f);
	loop->process(pargs);
	{
		float l = 0.f, r = 0.f;
		loop->store.read(0, 48002, l, r);
		fails += samplerFail(loop->store.length(0) > 96000 && std::fabs(l - 1.f) < 0.05f, "insert lands in the middle of a 2 second loop");
		loop->store.read(0, 10, l, r);
		fails += samplerFail(std::fabs(l - 0.2f) < 0.05f, "insert leaves the head of the loop");
	}

	loop->onReset({});
	loop->store.setLength(0, 48000 * 4);
	loop->loopClock = 100000.0;
	loop->requestDivide = 1;
	loop->process(pargs);
	fails += samplerFail(loop->store.length(0) == 48000 * 2, "divide on a 4 second loop keeps 2 seconds");
	fails += samplerFail(loop->store.origin[0] == 48000 * 2, "divide keeps the second half by origin");

	loop->onReset({});
	loop->patchDir = "/tmp/xfx-sampler-patch";
	::mkdir(loop->patchDir.c_str(), 0755);
	loop->inputs[XFXSamplerModule::IN_L_INPUT].channels = 1;
	loop->params[XFXSamplerModule::FN_REC].setValue(1.f);
	for (int i = 0; i < 16; i++) {
		loop->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(1.5f, 0);
		loop->process(pargs);
	}
	loop->params[XFXSamplerModule::FN_REC].setValue(0.f);
	loop->process(pargs);
	loop->onSave({});
	XFXSamplerModule* reloaded = new XFXSamplerModule;
	reloaded->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
	reloaded->patchDir = loop->patchDir;
	reloaded->sampleRateHeld = 48000;
	reloaded->onAdd({});
	reloaded->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 16;
	bool restored = false;
	for (int i = 0; i < 40 && !restored; i++) {
		reloaded->process(pargs);
		std::this_thread::sleep_for(std::chrono::milliseconds(20));
		restored = reloaded->store.length(0) == 16;
	}
	{
		float l = 0.f, r = 0.f;
		reloaded->store.read(0, 4, l, r);
		fails += samplerFail(restored && std::fabs(l - 0.3f) < 0.05f, "patch save and reload keeps the loop");
	}

	loop->onReset({});
	loop->inputs[XFXSamplerModule::IN_L_INPUT].channels = 1;
	loop->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 16;
	loop->params[XFXSamplerModule::LOOP_MIX].setValue(0.f);
	loop->params[XFXSamplerModule::MONITOR_PARAM].setValue(0.f);
	loop->monitorMix = 0.f;
	loop->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(3.f, 0);
	loop->process(pargs);
	fails += samplerFail(std::fabs(loop->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0)) < 0.05f, "monitor off keeps the input out of the output");
	loop->params[XFXSamplerModule::MONITOR_PARAM].setValue(1.f);
	for (int i = 0; i < 1000; i++)
		loop->process(pargs);
	fails += samplerFail(std::fabs(loop->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0) - 3.f) < 0.05f, "monitor on mixes the input in");
	fails += samplerFail(std::fabs(loop->outputs[XFXSamplerModule::OUT_R_OUTPUT].getVoltage(0) - 3.f) < 0.05f, "a left-only input is copied to the right");
	loop->inputs[XFXSamplerModule::IN_L_INPUT].channels = 0;
	loop->inputs[XFXSamplerModule::IN_R_INPUT].channels = 1;
	loop->inputs[XFXSamplerModule::IN_R_INPUT].setVoltage(-2.f, 0);
	for (int i = 0; i < 8; i++)
		loop->process(pargs);
	fails += samplerFail(std::fabs(loop->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0) + 2.f) < 0.05f, "a right-only input is copied to the left");
	loop->params[XFXSamplerModule::MONITOR_PARAM].setValue(0.f);
	loop->inputs[XFXSamplerModule::IN_R_INPUT].channels = 0;

	loop->onReset({});
	loop->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
	loop->inputs[XFXSamplerModule::IN_L_INPUT].channels = 1;
	loop->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 16;
	loop->params[XFXSamplerModule::FN_REC].setValue(1.f);
	for (int i = 0; i < 32; i++) {
		loop->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(1.f, 0);
		loop->process(pargs);
	}
	loop->params[XFXSamplerModule::FN_REC].setValue(0.f);
	loop->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
	for (int i = 0; i < 4; i++)
		loop->process(pargs);
	int keepA = loop->store.length(0);
	loop->params[XFXSamplerModule::FN_REC].setValue(1.f);
	loop->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(4.f, 0);
	for (int i = 0; i < 20; i++)
		loop->process(pargs);
	fails += samplerFail(loop->store.length(0) == keepA && loop->store.length(1) >= 16, "record into B while A plays");
	loop->params[XFXSamplerModule::FN_REC].setValue(0.f);
	loop->process(pargs);
	fails += samplerFail(loop->statusCode.load() == 4, "B READY after recording the inactive buffer");

	loop->onReset({});
	loop->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
	loop->inputs[XFXSamplerModule::IN_L_INPUT].channels = 1;
	loop->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 16;
	loop->params[XFXSamplerModule::FN_REC].setValue(1.f);
	for (int i = 0; i < 64; i++) {
		loop->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(1.f, 0);
		loop->process(pargs);
	}
	loop->params[XFXSamplerModule::FN_REC].setValue(0.f);
	loop->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
	loop->params[XFXSamplerModule::PLAY_ENGINE].setValue(3.f);
	loop->params[XFXSamplerModule::GRAIN_SIZE].setValue(1.f);
	loop->params[XFXSamplerModule::GRAIN_DENSITY].setValue(1.f);
	int grainLen = 0;
	for (int i = 0; i < 2000 && grainLen < 1000; i++) {
		loop->process(pargs);
		grainLen = loop->voices[0].grainLen[0];
	}
	fails += samplerFail(grainLen > 20000 && grainLen < 28000, "grain length at size 1 is about 500 ms");

	auto timeVoices = [&](int voices, int engine, float blur) {
		loop->onReset({});
		loop->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		loop->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
		loop->params[XFXSamplerModule::PLAY_ENGINE].setValue((float)engine);
		loop->params[XFXSamplerModule::GRAIN_BLUR].setValue(blur);
		loop->params[XFXSamplerModule::GRAIN_SIZE].setValue(0.3f);
		loop->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 16;
		loop->outputs[XFXSamplerModule::OUT_R_OUTPUT].channels = 16;
		loop->inputs[XFXSamplerModule::VOCT_INPUT].channels = voices;
		for (int c = 0; c < voices; c++)
			loop->inputs[XFXSamplerModule::VOCT_INPUT].setVoltage(0.f, c);
		for (int i = 0; i < 64; i++)
			loop->store.write(0, i, 0.2f, 0.f);
		int samples = 2048;
		auto t0 = std::chrono::steady_clock::now();
		for (int i = 0; i < samples; i++)
			loop->process(pargs);
		auto t1 = std::chrono::steady_clock::now();
		double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / (double)samples;
		return us;
	};
	double blur1 = timeVoices(1, 0, 1.f);
	double blur16 = timeVoices(16, 0, 1.f);
	double grain1 = timeVoices(1, 3, 0.f);
	double grain16 = timeVoices(16, 3, 0.f);
	std::printf("cpu blur 1 voice %.2f us/sample, 16 voices %.2f us/sample\n", blur1, blur16);
	std::printf("cpu grain 1 voice %.2f us/sample, 16 voices %.2f us/sample\n", grain1, grain16);
	fails += samplerFail(blur16 < 80.0 && grain16 < 80.0, "16 voices stay under 80 us per sample");

	{
		XFXSamplerModule* dir = new XFXSamplerModule;
		dir->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		dir->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		dir->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 16;
		for (int i = 0; i < 32; i++)
			dir->store.write(0, i, 0.05f * (float)i, 0.f);
		dir->params[XFXSamplerModule::PLAY_DIRECTION].setValue(1.f);
		dir->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
		float prev = 0.f;
		bool descending = true;
		for (int i = 0; i < 10; i++) {
			dir->process(pargs);
			float v = dir->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
			if (i >= 3 && !(v < prev - 0.02f))
				descending = false;
			if (i >= 2)
				prev = v;
		}
		fails += samplerFail(descending, "reverse plays a ramp descending");
		dir->onReset({});
		dir->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		dir->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 16;
		for (int i = 0; i < 16; i++)
			dir->store.write(0, i, 0.1f * (float)i, 0.f);
		dir->params[XFXSamplerModule::PLAY_DIRECTION].setValue(2.f);
		dir->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
		float seq[24];
		for (int i = 0; i < 24; i++) {
			dir->process(pargs);
			seq[i] = dir->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
		}
		bool rose = seq[4] > seq[1];
		bool fell = seq[20] < seq[16];
		fails += samplerFail(rose && fell, "ping-pong rises and then bounces back");
		// Switch to forward while the reverse leg is running.
		dir->pongSign = -1;
		dir->transportSign = -1;
		dir->params[XFXSamplerModule::PLAY_DIRECTION].setValue(0.f);
		dir->params[XFXSamplerModule::FN_REV].setValue(0.f);
		float step = -1e9f;
		bool rising = true;
		for (int i = 0; i < 4; i++) {
			dir->process(pargs);
			float v = dir->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
			if (i > 0 && !(v > step + 0.05f))
				rising = false;
			step = v;
		}
		fails += samplerFail(dir->pongSign == 1, "leaving ping-pong clears the reverse leg");
		fails += samplerFail(rising, "forward after ping-pong plays forward with REV off");
		delete dir;
	}

	{
		XFXSamplerModule* edit = new XFXSamplerModule;
		edit->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		edit->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		edit->inputs[XFXSamplerModule::IN_L_INPUT].channels = 1;
		edit->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 16;
		for (int i = 0; i < 4000; i++)
			edit->store.write(0, i, 0.2f, 0.f);
		edit->loopClock = 2000.0;
		edit->params[XFXSamplerModule::FN_INS].setValue(1.f);
		edit->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(5.f, 0);
		for (int i = 0; i < 4; i++)
			edit->process(pargs);
		edit->params[XFXSamplerModule::FN_INS].setValue(0.f);
		edit->process(pargs);
		edit->drainHistory();
		SamplerEditAction* insAct = edit->takeParked();
		int insBytes = insAct ? insAct->pcmBytes() : 0;
		std::printf("insert history stores %d bytes of 16-bit PCM\n", insBytes);
		fails += samplerFail(insAct && insAct->name == "XFX Sampler insert", "insert pushes one history action");
		fails += samplerFail(insBytes == 4 * 4, "insert stores only the spliced frames");
		if (insAct) {
			int withInsert = edit->store.length(0);
			insAct->applyTo(edit, true);
			edit->process(pargs);
			fails += samplerFail(edit->store.length(0) == 4000, "undo of insert removes the splice");
			insAct->applyTo(edit, false);
			edit->process(pargs);
			fails += samplerFail(edit->store.length(0) == withInsert, "redo of insert puts the splice back");
			delete insAct;
		}
		std::this_thread::sleep_for(std::chrono::milliseconds(25));
		edit->params[XFXSamplerModule::FN_REC].setValue(1.f);
		edit->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(2.5f, 0);
		for (int i = 0; i < 1000; i++)
			edit->process(pargs);
		edit->params[XFXSamplerModule::FN_REC].setValue(0.f);
		for (int i = 0; i < 30; i++) {
			edit->process(pargs);
			std::this_thread::sleep_for(std::chrono::milliseconds(5));
		}
		float kept = 0.f, keptR = 0.f;
		edit->store.read(0, 10, kept, keptR);
		fails += samplerFail(edit->store.length(0) < 2000 && std::fabs(kept - 0.5f) < 0.05f, "a recording started 25 ms after insert survives the flatten");
		delete edit;
	}

	{
		XFXSamplerModule* rate = new XFXSamplerModule;
		rate->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		rate->sampleRateHeld = 48000;
		int frames = 48000 * 20;
		rate->store.setLength(0, frames);
		rate->store.write(0, 0, 0.5f, -0.25f);
		rate->store.write(0, frames - 1, 0.25f, 0.5f);
		Module::SampleRateChangeEvent rateEvent;
		rateEvent.sampleRate = 96000.f;
		rateEvent.sampleTime = 1.f / 96000.f;
		rate->onSampleRateChange(rateEvent);
		fails += samplerFail(rate->store.length(0) == frames * 2, "20 seconds at 48 kHz becomes 40 seconds at 96 kHz");
		rate->drainHistory();
		fails += samplerFail(rate->takeParked() == 0, "a sample-rate change does not push a buffer history action");
		float endL = 0.f, endR = 0.f;
		rate->store.read(0, rate->store.length(0) - 1, endL, endR);
		fails += samplerFail(samplerFinite(endL) && samplerFinite(endR), "resampled tail stays finite");
		delete rate;
	}

	{
		// EventState::handleButton calls APP->window, which the harness does not have.
		// This follows the same sequence that function does: onButton, onDragStart on press,
		// then onButton release, onDragDrop, and onDragEnd on the pressed widget.
		widget::EventContext ev;
		auto press = [&](Widget* w, int button, int mods) {
			event::Button e;
			e.context = &ev;
			e.button = button;
			e.action = GLFW_PRESS;
			e.mods = mods;
			ev.consumed = false;
			ev.propagating = true;
			w->onButton(e);
			bool consumed = e.isConsumed();
			event::DragStart start;
			start.button = button;
			w->onDragStart(start);
			return consumed;
		};
		auto release = [&](Widget* w, int button) {
			event::Button e;
			e.context = &ev;
			e.button = button;
			e.action = GLFW_RELEASE;
			ev.consumed = false;
			ev.propagating = true;
			w->onButton(e);
			bool consumed = e.isConsumed();
			event::DragDrop drop;
			drop.button = button;
			drop.origin = w;
			w->onDragDrop(drop);
			event::DragEnd end;
			end.button = button;
			w->onDragEnd(end);
			return consumed;
		};
		LcdCell* play = new LcdCell;
		play->module = m;
		play->index = 1;
		play->paramId = XFXSamplerModule::FN_PLAY;
		m->params[XFXSamplerModule::FN_PLAY].setValue(0.f);
		fails += samplerFail(press(play, GLFW_MOUSE_BUTTON_LEFT, 0), "play press is consumed");
		fails += samplerFail(m->params[XFXSamplerModule::FN_PLAY].getValue() > 0.5f, "play toggles on press");
		fails += samplerFail(release(play, GLFW_MOUSE_BUTTON_LEFT), "play release is consumed");
		fails += samplerFail(m->params[XFXSamplerModule::FN_PLAY].getValue() > 0.5f, "drag end does not toggle play back");
		m->params[XFXSamplerModule::FN_PLAY].setValue(0.f);
		LcdCell* swapCell = new LcdCell;
		swapCell->module = m;
		swapCell->index = 6;
		swapCell->paramId = XFXSamplerModule::FN_SWAP;
		m->params[XFXSamplerModule::FN_SWAP].setValue(0.f);
		fails += samplerFail(press(swapCell, GLFW_MOUSE_BUTTON_RIGHT, 0), "swap right press is consumed");
		fails += samplerFail(m->params[XFXSamplerModule::FN_SWAP].getValue() < 0.5f, "right press on swap does not arm it");
		LcdCell* load = new LcdCell;
		load->module = m;
		load->index = 3;
		load->paramId = XFXSamplerModule::FN_LOAD;
		m->requestDivide = 0;
		m->params[XFXSamplerModule::FN_MULT].setValue(0.f);
		fails += samplerFail(press(load, GLFW_MOUSE_BUTTON_LEFT, GLFW_MOD_SHIFT), "load press is consumed");
		fails += samplerFail(m->requestDivide == 0, "load does not divide");
		fails += samplerFail(m->params[XFXSamplerModule::FN_MULT].getValue() == 0.f, "load does not toggle multiply");
		LcdCell* rec = new LcdCell;
		rec->module = m;
		rec->index = 0;
		rec->paramId = XFXSamplerModule::FN_REC;
		m->params[XFXSamplerModule::FN_REC].setValue(0.f);
		fails += samplerFail(press(rec, GLFW_MOUSE_BUTTON_RIGHT, 0), "right press on rec is consumed");
		fails += samplerFail(m->params[XFXSamplerModule::FN_REC].getValue() == 0.f, "right press on rec does not toggle");
		m->tab = 0;
		SamplerTabButton* tab = new SamplerTabButton;
		tab->module = m;
		tab->index = 2;
		fails += samplerFail(press(tab, GLFW_MOUSE_BUTTON_RIGHT, 0), "tab right press is consumed");
		fails += samplerFail(m->tab == 0, "right press on a tab does not switch");
		fails += samplerFail(press(tab, GLFW_MOUSE_BUTTON_LEFT, 0), "tab left press is consumed");
		fails += samplerFail(m->tab == 2, "left press switches the tab");
		delete play;
		delete swapCell;
		delete load;
		delete rec;
		delete tab;
	}

	m->params[XFXSamplerModule::FN_PLAY].setValue(0.f);
	m->inputs[XFXSamplerModule::GATE_INPUT].channels = 1;
	m->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
	for (int i = 0; i < 200; i++)
		m->process(pargs);
	fails += samplerFail(m->params[XFXSamplerModule::FN_PLAY].getValue() < 0.5f, "a held play gate does not toggle every sample");
	m->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(0.f, 0);
	m->process(pargs);
	m->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
	m->process(pargs);
	fails += samplerFail(m->params[XFXSamplerModule::FN_PLAY].getValue() > 0.5f, "a rising play gate toggles play once");
	for (int i = 0; i < 200; i++)
		m->process(pargs);
	fails += samplerFail(m->params[XFXSamplerModule::FN_PLAY].getValue() > 0.5f, "play stays on while the gate is held");
	m->params[XFXSamplerModule::FN_PLAY].setValue(0.f);
	m->inputs[XFXSamplerModule::GATE_INPUT].channels = 0;

	XFXSamplerWidget* live = new XFXSamplerWidget(m);
	{
		// EventState::handleButton reads APP->window on its first line. The harness has no window,
		// so this walk is the same hit test Widget::recursePositionEvent uses, then the same
		// press / drag-start / release / drag-drop / drag-end sequence handleButton runs.
		struct HitWalk {
			static Widget* find(Widget* w, math::Vec pos) {
				for (auto it = w->children.rbegin(); it != w->children.rend(); ++it) {
					Widget* child = *it;
					if (!child->visible || !child->box.contains(pos))
						continue;
					return find(child, pos.minus(child->box.pos));
				}
				return w;
			}
		};
		auto fire = [&](Widget* w, int button, int mods) {
			widget::EventContext ev;
			event::Button pressEv;
			pressEv.context = &ev;
			pressEv.button = button;
			pressEv.action = GLFW_PRESS;
			pressEv.mods = mods;
			w->onButton(pressEv);
			bool consumed = pressEv.isConsumed();
			event::DragStart start;
			start.button = button;
			w->onDragStart(start);
			event::Button releaseEv;
			releaseEv.context = &ev;
			releaseEv.button = button;
			releaseEv.action = GLFW_RELEASE;
			ev.consumed = false;
			ev.propagating = true;
			w->onButton(releaseEv);
			event::DragDrop drop;
			drop.button = button;
			drop.origin = w;
			w->onDragDrop(drop);
			event::DragEnd end;
			end.button = button;
			w->onDragEnd(end);
			return consumed && releaseEv.isConsumed();
		};
		float cellW = samplerLcdCellW();
		fails += samplerFail(std::fabs(cellW * 7.f + 6.f * kLcdGap + 2.f * kLcdPad - kLcdBoxW) < 0.05f, "seven LCD cells fill the strip");
		fails += samplerFail(std::fabs(kLcdPad - 2.f) < 0.01f && std::fabs(kLcdGap - 3.f) < 0.01f, "LCD pad is 2 px and the gap is 3 px");
		const char* cellName[] = {"REC", "PLAY", "ODUB", "LOAD", "CROP", "REV", "SWAP"};
		bool lcdOk = true;
		for (int i = 0; i < kLcdCells; i++) {
			float x = samplerLcdCellX(i);
			float next = (i < kLcdCells - 1) ? samplerLcdCellX(i + 1) : (kLcdBoxX + kLcdBoxW);
			if (i > 0 && std::fabs((x - (samplerLcdCellX(i - 1) + cellW)) - kLcdGap) > 0.05f)
				lcdOk = false;
			Widget* hit = HitWalk::find(live, Vec(x + cellW * 0.5f, kLcdY + 13.f));
			LcdCell* cell = dynamic_cast<LcdCell*>(hit);
			if (!cell || cell->index != i || cell->parent != live)
				lcdOk = false;
			if (std::fabs(cell ? cell->box.pos.x - x : 99.f) > 0.05f)
				lcdOk = false;
			if (std::fabs(cell ? cell->box.size.x - (next - x) : 99.f) > 0.05f)
				lcdOk = false;
			(void)cellName[i];
		}
		fails += samplerFail(lcdOk, "LCD cells are even, gapped, and hit at their centers");
		float swapX = samplerLcdCellX(6);
		Widget* swapHit = HitWalk::find(live, Vec(swapX + cellW * 0.5f, kLcdY + 13.f));
		LcdCell* swapLive = dynamic_cast<LcdCell*>(swapHit);
		m->params[XFXSamplerModule::FN_SWAP].setValue(0.f);
		fails += samplerFail(swapLive && swapLive->index == 6 && fire(swapLive, GLFW_MOUSE_BUTTON_RIGHT, 0), "swap right click is consumed");
		fails += samplerFail(m->params[XFXSamplerModule::FN_SWAP].getValue() < 0.5f, "swap right click does not arm swap");
		Widget* playHit = HitWalk::find(live, Vec(76.f, 227.f));
		LcdCell* playCell = dynamic_cast<LcdCell*>(playHit);
		m->params[XFXSamplerModule::FN_PLAY].setValue(0.f);
		fails += samplerFail(playCell && playCell->index == 1 && fire(playCell, GLFW_MOUSE_BUTTON_LEFT, 0), "play click is consumed");
		fails += samplerFail(m->params[XFXSamplerModule::FN_PLAY].getValue() > 0.5f, "play click toggles once through the drag sequence");
		m->params[XFXSamplerModule::FN_PLAY].setValue(0.f);
	}
	fails += samplerFail(live->getOutputs().size() == 3, "live outputs");
	for (PortWidget* p : live->getOutputs())
		fails += samplerFail(p->type == engine::Port::OUTPUT, "output type");
	XFXSamplerWidget* preview = new XFXSamplerWidget(nullptr);
	fails += samplerFail(preview->getModule() == nullptr, "preview has no module");
	fails += samplerFail(std::fabs(preview->box.size.x - 360.f) < 0.5f, "24 HP width");
	fails += samplerFail(preview->getOutputs().size() == 3, "three outputs");
	fails += samplerFail(preview->getInputs().size() == (size_t)XFXSamplerModule::NUM_INPUTS, "input count");

	{
		XFXSamplerModule* fresh = new XFXSamplerModule;
		fails += samplerFail(fresh->tab == 0, "new module opens on the PLAY tab");
		fails += samplerFail(fresh->params[XFXSamplerModule::PLAY_MODE].getValue() < 0.5f, "new module defaults to one-shot");
		fails += samplerFail(fresh->params[XFXSamplerModule::MONITOR_PARAM].getValue() < 0.5f, "monitor defaults off");
		fails += samplerFail(fresh->paramQuantities[XFXSamplerModule::MONITOR_PARAM]->name == "Listen", "listen name");
		fails += samplerFail(fresh->paramQuantities[XFXSamplerModule::MONITOR_PARAM]->description == "Passes the input through to the output in all modes.", "listen description");
		auto* engineQ = fresh->paramQuantities[XFXSamplerModule::PLAY_ENGINE];
		auto* engineSwitch = dynamic_cast<SwitchQuantity*>(engineQ);
		fails += samplerFail(engineQ && engineQ->name == "Engine", "engine name");
		fails += samplerFail(engineSwitch && engineSwitch->labels.size() == 3, "engine has three labels");
		fails += samplerFail(engineSwitch && engineSwitch->labels[0] == "OFF" && engineSwitch->labels[1] == "RESAMPLE" && engineSwitch->labels[2] == "GRANULAR", "engine labels are OFF, RESAMPLE, and GRANULAR");
		fails += samplerFail(engineQ && engineQ->description.find("OFF is varispeed") != std::string::npos && engineQ->description.find("RESAMPLE changes pitch") != std::string::npos, "engine description explains the three settings");
		fails += samplerFail(fresh->paramQuantities[XFXSamplerModule::PLAY_SPEED]->description.find("varispeed") != std::string::npos && fresh->paramQuantities[XFXSamplerModule::PLAY_SPEED]->description.find("time only") != std::string::npos, "speed tooltip says varispeed in OFF and time only in RESAMPLE");
		char speedText[16];
		samplerSpeedText(fresh->effectiveSpeed(), speedText, (int)sizeof speedText);
		fails += samplerFail(std::string(speedText) == "1.00x", "speed 1.00x shows 1.00x");
		fresh->params[XFXSamplerModule::PLAY_SPEED].setValue(0.8202f);
		samplerSpeedText(fresh->effectiveSpeed(), speedText, (int)sizeof speedText);
		fails += samplerFail(std::string(speedText) == "0.82x", "speed 0.82 shows 0.82x");
		fresh->params[XFXSamplerModule::PLAY_SPEED].setValue(1.f);
		fresh->params[XFXSamplerModule::CV_ATTEN1].setValue(1.f);
		fresh->inputs[XFXSamplerModule::CV1_INPUT].channels = 1;
		fresh->inputs[XFXSamplerModule::CV1_INPUT].setVoltage(-0.45f, 0);
		samplerSpeedText(fresh->effectiveSpeed(), speedText, (int)sizeof speedText);
		fails += samplerFail(std::string(speedText) == "0.82x", "CV on speed shows the effective value");
		fresh->params[XFXSamplerModule::CV_ATTEN1].setValue(0.f);
		fresh->inputs[XFXSamplerModule::CV1_INPUT].channels = 0;
		fresh->params[XFXSamplerModule::PLAY_SPEED].setValue(1.004f);
		samplerSpeedText(fresh->effectiveSpeed(), speedText, (int)sizeof speedText);
		fails += samplerFail(std::string(speedText) == "1.00x", "speed within 0.005 of 1 still shows 1.00x");
		fresh->params[XFXSamplerModule::PLAY_SPEED].setValue(-8.f);
		samplerSpeedText(fresh->effectiveSpeed(), speedText, (int)sizeof speedText);
		fails += samplerFail(std::string(speedText) == "-8.00x", "speed -8 shows -8.00x");
		samplerSpeedText(10.f, speedText, (int)sizeof speedText);
		fails += samplerFail(std::string(speedText) == "10.0x", "speed 10 shows one decimal");
		fresh->params[XFXSamplerModule::PLAY_SPEED].setValue(1.f);
		auto* grainSize = dynamic_cast<XFXSamplerModule::SamplerQuantity*>(fresh->paramQuantities[XFXSamplerModule::GRAIN_SIZE]);
		fresh->params[XFXSamplerModule::GRAIN_SIZE].setValue(0.f);
		fails += samplerFail(grainSize && std::fabs(grainSize->getDisplayValue() - 5.f) < 0.05f, "grain size starts at 5 ms");
		fresh->params[XFXSamplerModule::GRAIN_SIZE].setValue(1.f);
		fails += samplerFail(grainSize && std::fabs(grainSize->getDisplayValue() - 500.f) < 0.5f, "grain size ends at 500 ms");
		fresh->params[XFXSamplerModule::GRAIN_SIZE].setValue(0.5f);
		auto* grainDetune = dynamic_cast<XFXSamplerModule::SamplerQuantity*>(fresh->paramQuantities[XFXSamplerModule::GRAIN_DETUNE]);
		fresh->params[XFXSamplerModule::GRAIN_DETUNE].setValue(1.f);
		float peakCents = 1200.f * std::log2(1.05f);
		fails += samplerFail(grainDetune && std::fabs(grainDetune->getDisplayValue() - peakCents) < 0.2f, "full detune is the cents of a 5 percent rate change");
		fails += samplerFail(fresh->paramQuantities[XFXSamplerModule::GRAIN_SCAN]->name == "Scan speed", "scan name");
		fails += samplerFail(fresh->paramQuantities[XFXSamplerModule::GRAIN_BLUR]->description.find("512") != std::string::npos, "blur description names the fft");
		fails += samplerFail(fresh->cvAssign[0] == XFXSamplerModule::PLAY_SPEED, "CV 1 defaults to speed");
		fails += samplerFail(fresh->cvAssign[1] == XFXSamplerModule::PLAY_START && fresh->cvAssign[2] == XFXSamplerModule::PLAY_LENGTH, "CV 2 and CV 3 default to start and length");
		fails += samplerFail(XFXSamplerModule::VOCT_INPUT == 0 && XFXSamplerModule::GATE_INPUT == 1 && XFXSamplerModule::VEL_INPUT == 2, "v/oct, gate, and vel lead the input ids");
		fails += samplerFail(XFXSamplerModule::CV1_INPUT == 3 && XFXSamplerModule::REC_GATE_INPUT == XFXSamplerModule::NUM_INPUTS - 1, "input ids follow the jacks");
		fresh->params[XFXSamplerModule::FN_MULT].setValue(1.f);
		fresh->params[XFXSamplerModule::FN_INS].setValue(1.f);
		json_t* old = json_object();
		fresh->dataFromJson(old);
		fails += samplerFail(fresh->params[XFXSamplerModule::PLAY_MODE].getValue() < 0.5f, "loading does not force loop mode");
		fails += samplerFail(fresh->params[XFXSamplerModule::FN_MULT].getValue() < 0.5f && fresh->params[XFXSamplerModule::FN_INS].getValue() < 0.5f, "loading turns multiply and insert off");
		json_decref(old);
		json_t* saved = fresh->dataToJson();
		json_t* ver = json_object_get(saved, "version");
		fails += samplerFail(ver && json_integer_value(ver) == 2, "patches save as version 2");
		json_decref(saved);
		delete fresh;
	}
	{
		XFXSamplerModule* shot = new XFXSamplerModule;
		shot->params[XFXSamplerModule::PLAY_MODE].setValue(0.f);
		shot->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		shot->inputs[XFXSamplerModule::IN_L_INPUT].channels = 1;
		shot->params[XFXSamplerModule::FN_REC].setValue(1.f);
		for (int i = 0; i < 200; i++) {
			shot->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(2.5f, 0);
			shot->process(pargs);
		}
		shot->params[XFXSamplerModule::FN_REC].setValue(0.f);
		shot->process(pargs);
		fails += samplerFail(shot->store.length(0) == 200, "one-shot buffer recorded");
		shot->inputs[XFXSamplerModule::GATE_INPUT].channels = 1;
		shot->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
		for (int i = 0; i < 8; i++)
			shot->process(pargs);
		shot->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(0.f, 0);
		shot->process(pargs);
		fails += samplerFail(shot->voices[0].envStage != 0 && shot->voices[0].envStage != 3, "one-shot ignores gate low");
		int heard = 0;
		bool trig = false;
		bool early = false;
		for (int i = 0; i < 800; i++) {
			shot->process(pargs);
			float v = shot->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
			float t = shot->outputs[XFXSamplerModule::TRIG_OUTPUT].getVoltage(0);
			if (i < 20 && t > 5.f)
				early = true;
			if (std::fabs(v) > 0.05f)
				heard++;
			if (t > 5.f)
				trig = true;
		}
		fails += samplerFail(!early, "trigger waits for the end of the sample");
		fails += samplerFail(trig, "trigger fires at the end of a one-shot");
		fails += samplerFail(heard > 10, "one-shot produces audio");
		fails += samplerFail(shot->voices[0].envStage == 0, "one-shot stops after the sample");
		float tail = 0.f;
		for (int i = 0; i < 100; i++) {
			shot->process(pargs);
			tail = std::max(tail, std::fabs(shot->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0)));
		}
		fails += samplerFail(tail < 0.02f, "one-shot stays silent after it stops");
		delete shot;
	}
	{
		XFXSamplerModule* ph = new XFXSamplerModule;
		ph->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		ph->params[XFXSamplerModule::PLAY_START].setValue(0.25f);
		ph->params[XFXSamplerModule::PLAY_LENGTH].setValue(1.f);
		ph->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		ph->params[XFXSamplerModule::PLAY_SPEED].setValue(1.f);
		ph->params[XFXSamplerModule::PLAY_PITCH].setValue(0.f);
		ph->store.setLength(0, 2000);
		for (int i = 0; i < 2000; i++)
			ph->store.write(0, i, 0.2f, 0.2f);
		ph->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
		ph->params[XFXSamplerModule::GRAIN_SIZE].setValue(0.f);
		ph->params[XFXSamplerModule::GRAIN_DENSITY].setValue(1.f);
		const char* engName[] = {"OFF", "RESAMPLE", "STRETCH", "GRANULAR"};
		for (int engine = 0; engine < 4; engine++) {
			ph->params[XFXSamplerModule::PLAY_ENGINE].setValue((float)engine);
			ph->voices[0].phase = 0.0;
			ph->voices[0].analysis = 0.0;
			ph->voices[0].stretchAge = kStretchHop;
			ph->voices[0].readValid = 0;
			for (int i = 0; i < 80; i++)
				ph->process(pargs);
			float n = ph->playheadNorm.load(std::memory_order_acquire);
			double pos = ph->voices[0].readPos;
			double span = 1500.0;
			while (pos >= span)
				pos -= span;
			while (pos < 0.0)
				pos += span;
			double expect = (500.0 + pos) / 2000.0;
			char msg[96];
			std::snprintf(msg, sizeof msg, "%s playhead matches the read index", engName[engine]);
			fails += samplerFail(n >= 0.f && std::fabs((double)n - expect) < 0.003, msg);
			fails += samplerFail(ph->playheadBuffer.load() == 0, "playhead buffer is the one being read");
		}
		ph->params[XFXSamplerModule::PLAY_MODE].setValue(0.f);
		ph->params[XFXSamplerModule::PLAY_ENGINE].setValue(0.f);
		ph->inputs[XFXSamplerModule::GATE_INPUT].channels = 1;
		ph->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
		ph->voices[0].phase = 0.0;
		ph->voices[0].envStage = 0;
		for (int i = 0; i < 40; i++)
			ph->process(pargs);
		float shotN = ph->playheadNorm.load(std::memory_order_acquire);
		double shotPos = ph->voices[0].readPos;
		while (shotPos >= 1500.0)
			shotPos -= 1500.0;
		while (shotPos < 0.0)
			shotPos += 1500.0;
		fails += samplerFail(std::fabs((double)shotN - (500.0 + shotPos) / 2000.0) < 0.003, "one-shot playhead matches the read index");
		delete ph;
	}
	{
		XFXSamplerModule* sw = new XFXSamplerModule;
		sw->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		sw->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		sw->store.setLength(0, 8000);
		sw->store.setLength(1, 4000);
		for (int i = 0; i < 8000; i++)
			sw->store.write(0, i, 0.3f, 0.3f);
		for (int i = 0; i < 4000; i++)
			sw->store.write(1, i, -0.3f, -0.3f);
		sw->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
		for (int i = 0; i < 20; i++)
			sw->process(pargs);
		sw->params[XFXSamplerModule::FN_SWAP].setValue(1.f);
		sw->process(pargs);
		fails += samplerFail(sw->swapArmed == 1 && sw->store.active == 0, "swap waits for the wrap");
		BankTab* other = new BankTab;
		other->module = sw;
		other->index = 1;
		widget::EventContext ev;
		event::Button click;
		click.context = &ev;
		click.button = GLFW_MOUSE_BUTTON_LEFT;
		click.action = GLFW_PRESS;
		other->onButton(click);
		fails += samplerFail(sw->bankPick.load() == 2, "other tab posts buffer B");
		sw->process(pargs);
		fails += samplerFail(sw->store.active == 1, "armed swap switches on the other tab now");
		fails += samplerFail(sw->params[XFXSamplerModule::FN_SWAP].getValue() < 0.5f, "other tab clears SWAP");
		fails += samplerFail(sw->swapArmed == 0, "other tab clears the armed swap");
		fails += samplerFail(sw->swapLeft > 0, "immediate switch crossfades");
		for (int i = 0; i < 1200; i++)
			sw->process(pargs);
		sw->params[XFXSamplerModule::FN_SWAP].setValue(1.f);
		sw->process(pargs);
		fails += samplerFail(sw->swapArmed == 1 && sw->store.active == 1, "swap can arm again on B");
		other->index = 1;
		click.context = &ev;
		other->onButton(click);
		sw->process(pargs);
		fails += samplerFail(sw->store.active == 1, "current tab does not switch buffers");
		fails += samplerFail(sw->params[XFXSamplerModule::FN_SWAP].getValue() < 0.5f && sw->swapArmed == 0, "current tab cancels the armed swap");
		delete other;
		delete sw;
	}
	{
		XFXSamplerModule* gate = new XFXSamplerModule;
		gate->params[XFXSamplerModule::PLAY_MODE].setValue(3.f);
		gate->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		gate->inputs[XFXSamplerModule::IN_L_INPUT].channels = 1;
		gate->params[XFXSamplerModule::FN_REC].setValue(1.f);
		for (int i = 0; i < 800; i++) {
			gate->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(2.5f, 0);
			gate->process(pargs);
		}
		gate->params[XFXSamplerModule::FN_REC].setValue(0.f);
		gate->process(pargs);
		gate->inputs[XFXSamplerModule::GATE_INPUT].channels = 1;
		gate->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
		for (int i = 0; i < 80; i++)
			gate->process(pargs);
		float held = std::fabs(gate->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0));
		fails += samplerFail(held > 0.05f, "gate mode sounds while the gate is high");
		fails += samplerFail(gate->voices[0].envStage != 0 && gate->voices[0].envStage != 3, "gate mode stays open while held");
		gate->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(0.f, 0);
		for (int i = 0; i < 40; i++)
			gate->process(pargs);
		fails += samplerFail(gate->voices[0].envStage == 3, "gate low starts the release envelope");
		float released = 1.f;
		for (int i = 0; i < 400; i++) {
			gate->process(pargs);
			released = std::fabs(gate->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0));
		}
		fails += samplerFail(gate->voices[0].envStage == 0 && released < 0.02f, "gate mode is silent after the release");
		delete gate;
	}
	{
		XFXSamplerModule* gated = new XFXSamplerModule;
		gated->params[XFXSamplerModule::PLAY_MODE].setValue(1.f);
		gated->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		gated->params[XFXSamplerModule::SAMPLE_RELEASE].setValue(0.f);
		gated->store.setLength(0, 4000);
		for (int i = 0; i < 4000; i++)
			gated->store.write(0, i, 0.4f, 0.4f);
		gated->inputs[XFXSamplerModule::GATE_INPUT].channels = 1;
		gated->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
		for (int i = 0; i < 40; i++)
			gated->process(pargs);
		fails += samplerFail(gated->voices[0].envStage != 0 && gated->voices[0].envStage != 3, "one-shot gated stays open while held");
		gated->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(0.f, 0);
		gated->process(pargs);
		fails += samplerFail(gated->voices[0].envStage == 3, "one-shot gated releases on gate low");
		float after = 1.f;
		for (int i = 0; i < 800; i++) {
			gated->process(pargs);
			after = std::fabs(gated->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0));
		}
		fails += samplerFail(gated->voices[0].envStage == 0 && after < 0.02f, "one-shot gated does not loop after the release");
		delete gated;
	}
	{
		XFXSamplerModule* poly = new XFXSamplerModule;
		poly->params[XFXSamplerModule::PLAY_MODE].setValue(0.f);
		poly->params[XFXSamplerModule::PLAY_ROOT].setValue(60.f);
		poly->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		poly->store.setLength(0, 4000);
		for (int i = 0; i < 4000; i++)
			poly->store.write(0, i, 0.5f, 0.5f);
		poly->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
		poly->outputs[XFXSamplerModule::OUT_R_OUTPUT].channels = 1;
		poly->outputs[XFXSamplerModule::TRIG_OUTPUT].channels = 1;
		poly->inputs[XFXSamplerModule::GATE_INPUT].channels = 16;
		poly->inputs[XFXSamplerModule::VOCT_INPUT].channels = 16;
		for (int c = 0; c < 16; c++) {
			poly->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, c);
			poly->inputs[XFXSamplerModule::VOCT_INPUT].setVoltage(c == 15 ? 1.f : 0.f, c);
		}
		for (int i = 0; i < 80; i++)
			poly->process(pargs);
		fails += samplerFail(poly->outputs[XFXSamplerModule::OUT_L_OUTPUT].getChannels() == 16, "sixteen voices from the poly gate");
		fails += samplerFail(std::fabs(poly->voices[0].phase - 80.0) < 4.0, "root voice plays at the root pitch");
		fails += samplerFail(std::fabs(poly->voices[15].phase - 160.0) < 8.0, "one octave above root plays twice as fast");
		poly->params[XFXSamplerModule::PLAY_ROOT].setValue(72.f);
		for (int c = 0; c < 16; c++) {
			poly->voices[c].phase = 0.0;
			poly->voices[c].played = 0.0;
			poly->voices[c].ratioNote = -999;
			poly->inputs[XFXSamplerModule::VOCT_INPUT].setVoltage(0.f, c);
		}
		for (int i = 0; i < 80; i++)
			poly->process(pargs);
		fails += samplerFail(std::fabs(poly->voices[0].phase - 40.0) < 4.0, "pitch is relative to the root note");
		delete poly;
	}
	{
		XFXSamplerModule* velm = new XFXSamplerModule;
		velm->params[XFXSamplerModule::PLAY_MODE].setValue(0.f);
		velm->params[XFXSamplerModule::SAMPLE_VEL].setValue(1.f);
		velm->inputs[XFXSamplerModule::IN_L_INPUT].channels = 1;
		velm->params[XFXSamplerModule::FN_REC].setValue(1.f);
		for (int i = 0; i < 300; i++) {
			velm->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(2.5f, 0);
			velm->process(pargs);
		}
		velm->params[XFXSamplerModule::FN_REC].setValue(0.f);
		velm->process(pargs);
		velm->inputs[XFXSamplerModule::GATE_INPUT].channels = 1;
		velm->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
		for (int i = 0; i < 120; i++)
			velm->process(pargs);
		float full = std::fabs(velm->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0));
		velm->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(0.f, 0);
		for (int i = 0; i < 400; i++)
			velm->process(pargs);
		velm->inputs[XFXSamplerModule::VEL_INPUT].channels = 1;
		velm->inputs[XFXSamplerModule::VEL_INPUT].setVoltage(0.f, 0);
		velm->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
		float quiet = 0.f;
		for (int i = 0; i < 120; i++) {
			velm->process(pargs);
			quiet = std::max(quiet, std::fabs(velm->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0)));
		}
		fails += samplerFail(full > 0.2f && quiet < full * 0.15f, "zero velocity scales the note down");
		velm->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(0.f, 0);
		for (int i = 0; i < 400; i++)
			velm->process(pargs);
		velm->inputs[XFXSamplerModule::VEL_INPUT].setVoltage(10.f, 0);
		velm->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
		float again = 0.f;
		for (int i = 0; i < 120; i++) {
			velm->process(pargs);
			again = std::max(again, std::fabs(velm->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0)));
		}
		fails += samplerFail(again > full * 0.5f, "full velocity restores the note");
		velm->inputs[XFXSamplerModule::VEL_INPUT].channels = 0;
		velm->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(0.f, 0);
		for (int i = 0; i < 400; i++)
			velm->process(pargs);
		velm->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
		float bare = 0.f;
		for (int i = 0; i < 120; i++) {
			velm->process(pargs);
			bare = std::max(bare, std::fabs(velm->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0)));
		}
		fails += samplerFail(bare > full * 0.5f, "an unpatched VEL jack plays at full volume");
		delete velm;
	}
	{
		XFXSamplerModule* crop = new XFXSamplerModule;
		crop->params[XFXSamplerModule::PLAY_START].setValue(0.f);
		crop->params[XFXSamplerModule::PLAY_LENGTH].setValue(1.f);
		for (int i = 0; i < 4800; i++) {
			float s = (i >= 2000 && i < 2800) ? 0.5f : 0.f;
			crop->store.write(0, i, s, s);
		}
		int before = crop->store.length(0);
		crop->requestCrop = 1;
		crop->process(pargs);
		int after = crop->store.length(0);
		float mid = 0.f, midR = 0.f;
		crop->store.read(0, 240 + 400, mid, midR);
		fails += samplerFail(after < before - 1000 && after > 800, "crop removes leading and trailing silence");
		fails += samplerFail(std::fabs(mid - 0.5f) < 0.05f, "crop keeps the recorded audio");
		crop->id = 42;
		crop->drainHistory();
		SamplerEditAction* cropHist = crop->takeParked();
		fails += samplerFail(cropHist && cropHist->name == "XFX Sampler crop", "crop pushes a Rack history action");
		int cropBytes = cropHist ? cropHist->pcmBytes() : 0;
		std::printf("crop history stores %d bytes of 16-bit PCM\n", cropBytes);
		fails += samplerFail(cropHist && cropHist->moduleId == 42, "history action stores the module id");
		fails += samplerFail(cropBytes > 0 && cropBytes < 4 * (before + after), "crop history stores only the removed edges");
		if (cropHist)
			cropHist->undo();
		fails += samplerFail(crop->store.length(0) == after, "undo with no engine leaves the live module alone");
		if (cropHist) {
			cropHist->applyTo(crop, true);
			crop->process(pargs);
			delete cropHist;
		}
		fails += samplerFail(crop->store.length(0) == before, "undo restores the uncropped buffer");
		delete crop;

		XFXSamplerModule* regionCrop = new XFXSamplerModule;
		for (int i = 0; i < 1000; i++)
			regionCrop->store.write(0, i, 0.1f, 0.f);
		regionCrop->params[XFXSamplerModule::PLAY_START].setValue(0.2f);
		regionCrop->params[XFXSamplerModule::PLAY_LENGTH].setValue(0.5f);
		regionCrop->requestCrop = 1;
		regionCrop->process(pargs);
		fails += samplerFail(std::fabs(regionCrop->params[XFXSamplerModule::PLAY_START].getValue()) < 1e-4f && std::fabs(regionCrop->params[XFXSamplerModule::PLAY_LENGTH].getValue() - 1.f) < 1e-4f, "crop resets start and length");
		regionCrop->drainHistory();
		SamplerEditAction* regionAct = regionCrop->takeParked();
		fails += samplerFail(regionAct && regionAct->name == "XFX Sampler crop", "region crop pushes history");
		if (regionAct) {
			regionAct->applyTo(regionCrop, true);
			regionCrop->process(pargs);
			delete regionAct;
		}
		fails += samplerFail(std::fabs(regionCrop->params[XFXSamplerModule::PLAY_START].getValue() - 0.2f) < 1e-4f && std::fabs(regionCrop->params[XFXSamplerModule::PLAY_LENGTH].getValue() - 0.5f) < 1e-4f, "undo of crop restores start and length");
		delete regionCrop;

		XFXSamplerModule* mark = new XFXSamplerModule;
		mark->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		mark->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		mark->params[XFXSamplerModule::PLAY_START].setValue(0.2f);
		mark->params[XFXSamplerModule::PLAY_LENGTH].setValue(0.5f);
		mark->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
		for (int i = 0; i < 1000; i++)
			mark->store.write(0, i, 0.f, 0.f);
		mark->store.write(0, 199, 1.f, 0.f);
		mark->store.write(0, 200, 0.4f, 0.f);
		mark->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
		bool heardBefore = false;
		bool heardStart = false;
		for (int i = 0; i < 800; i++) {
			mark->process(pargs);
			float v = mark->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
			if (v > 3.f)
				heardBefore = true;
			if (v > 1.2f && v < 3.f)
				heardStart = true;
		}
		fails += samplerFail(!heardBefore, "playback does not include audio before the start marker");
		fails += samplerFail(heardStart, "playback includes the sample at the start marker");
		delete mark;
	}
	{
		// Delete and Rack's undo of that delete rebuild the module from its JSON.
		// Save and reopen use the same JSON. Both must bring the buffers back.
		XFXSamplerModule* src = new XFXSamplerModule;
		for (int i = 0; i < 1000; i++)
			src->store.write(0, i, (i == 10) ? 0.25f : 0.f, (i == 10) ? -0.5f : 0.f);
		src->loadedPath[0] = "bufferA.wav";
		json_t* saved = src->dataToJson();
		delete src;
		XFXSamplerModule* restored = new XFXSamplerModule;
		restored->dataFromJson(saved);
		for (int i = 0; i < 8; i++)
			restored->process(pargs);
		restored->drainHistory();
		fails += samplerFail(restored->takeParked() == 0, "undo of delete does not push a load action");
		float l = 0.f, r = 0.f;
		restored->store.read(0, 10, l, r);
		fails += samplerFail(restored->store.length(0) == 1000, "deleting and restoring the module brings the buffer length back");
		fails += samplerFail(std::fabs(l - 0.25f) < 1e-3f && std::fabs(r + 0.5f) < 1e-3f, "deleting and restoring the module brings the samples back");
		json_t* again = restored->dataToJson();
		json_decref(saved);
		XFXSamplerModule* reopened = new XFXSamplerModule;
		reopened->dataFromJson(again);
		json_decref(again);
		for (int i = 0; i < 8; i++)
			reopened->process(pargs);
		reopened->drainHistory();
		fails += samplerFail(reopened->takeParked() == 0, "dataFromJson does not push history");
		reopened->store.read(0, 10, l, r);
		fails += samplerFail(reopened->store.length(0) == 1000 && std::fabs(l - 0.25f) < 1e-3f && std::fabs(r + 0.5f) < 1e-3f, "saving and reopening the patch restores the buffer");
		delete restored;
		delete reopened;
	}
	{
		XFXSamplerModule* rec = new XFXSamplerModule;
		rec->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		rec->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		rec->inputs[XFXSamplerModule::IN_L_INPUT].channels = 1;
		rec->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(2.5f, 0);
		rec->params[XFXSamplerModule::FN_REC].setValue(1.f);
		for (int i = 0; i < 16; i++)
			rec->process(pargs);
		rec->params[XFXSamplerModule::FN_REC].setValue(0.f);
		for (int i = 0; i < 2; i++)
			rec->process(pargs);
		rec->drainHistory();
		SamplerEditAction* recAct = rec->takeParked();
		fails += samplerFail(recAct && recAct->name == "XFX Sampler record", "record end pushes one history action");
		int recBytes = recAct ? recAct->pcmBytes() : 0;
		std::printf("record history stores %d bytes of 16-bit PCM\n", recBytes);
		fails += samplerFail(recAct && recBytes == 16 * 4, "record into silence stores only the new frames");
		if (recAct) {
			recAct->applyTo(rec, true);
			rec->process(pargs);
			fails += samplerFail(rec->store.length(0) == 0, "undo of record clears the new take");
			recAct->applyTo(rec, false);
			rec->process(pargs);
			float s = 0.f, sr = 0.f;
			rec->store.read(0, 0, s, sr);
			fails += samplerFail(rec->store.length(0) == 16 && std::fabs(s - 0.5f) < 1e-3f, "redo of record restores the take");
			delete recAct;
		}
		for (int i = 0; i < 200; i++)
			rec->store.write(0, i, 0.25f, 0.f);
		rec->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
		rec->params[XFXSamplerModule::FN_ODUB].setValue(1.f);
		rec->params[XFXSamplerModule::LOOP_FEEDBACK].setValue(0.f);
		rec->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(0.f, 0);
		for (int i = 0; i < 4; i++)
			rec->process(pargs);
		rec->params[XFXSamplerModule::FN_ODUB].setValue(0.f);
		rec->process(pargs);
		rec->drainHistory();
		SamplerEditAction* odubAct = 0;
		for (;;) {
			SamplerEditAction* parked = rec->takeParked();
			if (!parked)
				break;
			if (parked->name == "XFX Sampler overdub")
				odubAct = parked;
			else
				delete parked;
		}
		int odubBytes = odubAct ? odubAct->pcmBytes() : 0;
		std::printf("overdub history stores %d bytes of 16-bit PCM\n", odubBytes);
		fails += samplerFail(odubAct && odubBytes > 0 && odubBytes <= 8 * 4 * 2, "overdub stores only the frames it wrote");
		if (odubAct) {
			odubAct->applyTo(rec, true);
			rec->process(pargs);
			float s = 0.f, sr = 0.f;
			rec->store.read(0, 0, s, sr);
			fails += samplerFail(std::fabs(s - 0.25f) < 1e-3f, "undo of overdub restores the overwritten frames");
			delete odubAct;
		}
		float prevL[4] = {0.2f, 0.2f, 0.2f, 0.2f};
		std::vector<float> wavL(8, 0.4f), wavR(8, -0.4f);
		std::vector<float> interleaved(16);
		for (int i = 0; i < 8; i++) {
			interleaved[(size_t)i * 2] = wavL[(size_t)i];
			interleaved[(size_t)i * 2 + 1] = wavR[(size_t)i];
		}
		fails += samplerFail(samplerWavWriteFile(interleaved.data(), 8, 2, 48000, "/tmp/xfx-sampler-hist-load.wav"), "write the load-history wav");
		XFXSamplerModule* load = new XFXSamplerModule;
		for (int i = 0; i < 4; i++)
			load->store.write(0, i, prevL[i], prevL[i]);
		load->requestLoad(0, "/tmp/xfx-sampler-hist-load.wav", true);
		if (load->loadThread.joinable())
			load->loadThread.join();
		for (int i = 0; i < 8; i++)
			load->process(pargs);
		load->drainHistory();
		int loadCount = 0;
		SamplerEditAction* loadAct = 0;
		for (;;) {
			SamplerEditAction* parked = load->takeParked();
			if (!parked)
				break;
			if (parked->name == "XFX Sampler load") {
				loadCount++;
				loadAct = parked;
			}
			else
				delete parked;
		}
		int loadBytes = loadAct ? loadAct->pcmBytes() : 0;
		std::printf("load history stores %d bytes of 16-bit PCM\n", loadBytes);
		fails += samplerFail(loadCount == 1, "a file load pushes exactly one history action");
		fails += samplerFail(loadAct && loadBytes == 4 * 4 + 8 * 4, "load stores the previous buffer and the loaded audio");
		if (loadAct) {
			loadAct->applyTo(load, true);
			load->process(pargs);
			float s = 0.f, sr = 0.f;
			load->store.read(0, 0, s, sr);
			fails += samplerFail(load->store.length(0) == 4 && std::fabs(s - 0.2f) < 1e-3f, "undo of load restores the previous buffer");
			std::remove("/tmp/xfx-sampler-hist-load.wav");
			loadAct->applyTo(load, false);
			load->process(pargs);
			load->store.read(0, 0, s, sr);
			fails += samplerFail(load->store.length(0) == 8 && std::fabs(s - 0.4f) < 1e-3f, "redo of load restores the audio without the file");
			delete loadAct;
		}
		load->store.write(1, 0, -0.7f, -0.7f);
		load->beginSwapTo(1, 8);
		load->drainHistory();
		SamplerEditAction* swapAct = load->takeParked();
		fails += samplerFail(swapAct && swapAct->name == "XFX Sampler swap" && swapAct->pcmBytes() == 0, "swap stores only the buffer index");
		fails += samplerFail(load->store.active == 1, "swap selects buffer B");
		if (swapAct) {
			swapAct->applyTo(load, true);
			fails += samplerFail(load->store.active == 0, "undo of swap selects buffer A");
			swapAct->applyTo(load, false);
			fails += samplerFail(load->store.active == 1, "redo of swap selects buffer B");
			delete swapAct;
		}
		delete load;
		delete rec;
	}
	{
		XFXSamplerModule* edit = new XFXSamplerModule;
		edit->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		for (int i = 0; i < 8; i++)
			edit->store.write(0, i, 0.3f, 0.f);
		edit->params[XFXSamplerModule::FN_MULT].setValue(1.f);
		edit->inputs[XFXSamplerModule::IN_L_INPUT].channels = 1;
		edit->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(0.f, 0);
		edit->params[XFXSamplerModule::LOOP_FEEDBACK].setValue(1.f);
		for (int i = 0; i < 3; i++)
			edit->process(pargs);
		edit->params[XFXSamplerModule::FN_MULT].setValue(0.f);
		edit->process(pargs);
		edit->drainHistory();
		SamplerEditAction* multAct = edit->takeParked();
		int multBytes = multAct ? multAct->pcmBytes() : 0;
		std::printf("multiply history stores %d bytes of 16-bit PCM\n", multBytes);
		fails += samplerFail(multAct && multAct->name == "XFX Sampler append", "append pushes one history action");
		fails += samplerFail(multBytes == 3 * 4, "multiply stores only the appended frames");
		if (multAct) {
			multAct->applyTo(edit, true);
			edit->process(pargs);
			float s = 0.f, sr = 0.f;
			edit->store.read(0, 0, s, sr);
			fails += samplerFail(edit->store.length(0) == 8 && std::fabs(s - 0.3f) < 1e-3f, "undo of multiply drops the appended frames");
			multAct->applyTo(edit, false);
			edit->process(pargs);
			fails += samplerFail(edit->store.length(0) == 11, "redo of multiply appends those frames again");
			delete multAct;
		}
		edit->store.setLength(0, 0);
		for (int i = 0; i < 8; i++)
			edit->store.write(0, i, 0.1f * (float)(i + 1), 0.f);
		edit->loopClock = 0.0;
		edit->requestDivide = 1;
		edit->process(pargs);
		edit->drainHistory();
		SamplerEditAction* divAct = edit->takeParked();
		int divBytes = divAct ? divAct->pcmBytes() : 0;
		std::printf("divide history stores %d bytes of 16-bit PCM\n", divBytes);
		fails += samplerFail(divAct && divAct->name == "XFX Sampler divide", "divide pushes one history action");
		fails += samplerFail(edit->store.length(0) == 4, "divide keeps half the loop");
		fails += samplerFail(divBytes == 4 * 4, "divide stores only the discarded half");
		if (divAct) {
			divAct->applyTo(edit, true);
			edit->process(pargs);
			float s = 0.f, sr = 0.f;
			edit->store.read(0, 6, s, sr);
			fails += samplerFail(edit->store.length(0) == 8 && std::fabs(s - 0.7f) < 1e-3f, "undo of divide restores the discarded half");
			divAct->applyTo(edit, false);
			edit->process(pargs);
			fails += samplerFail(edit->store.length(0) == 4, "redo of divide keeps half again");
			delete divAct;
		}
		for (int i = 0; i < 6; i++)
			edit->store.write(0, i, 0.6f, 0.f);
		for (int i = 0; i < 2; i++)
			edit->store.write(1, i, 0.1f, 0.f);
		edit->onReset({});
		edit->drainHistory();
		SamplerEditAction* clearAct = edit->takeParked();
		int clearBytes = clearAct ? clearAct->pcmBytes() : 0;
		std::printf("clear history stores %d bytes of 16-bit PCM\n", clearBytes);
		fails += samplerFail(clearAct && clearAct->name == "XFX Sampler clear", "clear pushes one history action");
		fails += samplerFail(clearBytes == 6 * 4 + 2 * 4, "clear stores both buffers that were wiped");
		fails += samplerFail(edit->store.length(0) == 0 && edit->store.length(1) == 0, "reset clears both buffers");
		if (clearAct) {
			clearAct->applyTo(edit, true);
			edit->process(pargs);
			float s = 0.f, sr = 0.f;
			edit->store.read(0, 0, s, sr);
			fails += samplerFail(edit->store.length(0) == 6 && std::fabs(s - 0.6f) < 1e-3f && edit->store.length(1) == 2, "undo of clear restores both buffers");
			clearAct->applyTo(edit, false);
			edit->process(pargs);
			fails += samplerFail(edit->store.length(0) == 0 && edit->store.length(1) == 0, "redo of clear wipes both buffers");
			delete clearAct;
		}
		edit->store.active = 1;
		edit->params[XFXSamplerModule::FN_REV].setValue(1.f);
		edit->params[XFXSamplerModule::FN_MULT].setValue(1.f);
		edit->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
		edit->params[XFXSamplerModule::FN_REC].setValue(1.f);
		json_t* saved = edit->dataToJson();
		XFXSamplerModule* back = new XFXSamplerModule;
		back->params[XFXSamplerModule::FN_REV].setValue(0.f);
		back->dataFromJson(saved);
		json_decref(saved);
		fails += samplerFail(back->store.active == 1, "the patch restores the active buffer");
		fails += samplerFail(back->params[XFXSamplerModule::FN_REV].getValue() > 0.5f, "the patch restores the reverse latch");
		fails += samplerFail(back->params[XFXSamplerModule::FN_MULT].getValue() < 0.5f, "the patch does not restore multiply");
		fails += samplerFail(back->params[XFXSamplerModule::FN_PLAY].getValue() < 0.5f, "play stays off when a patch loads");
		fails += samplerFail(back->params[XFXSamplerModule::FN_REC].getValue() < 0.5f, "record stays off when a patch loads");
		delete back;
		delete edit;
	}
	{
		// Multiply and Insert must not survive a reload. Rack restores params
		// before dataFromJson, which is also what duplicate and paste do.
		XFXSamplerModule* src = new XFXSamplerModule;
		src->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		src->params[XFXSamplerModule::LOOP_FEEDBACK].setValue(1.f);
		const int n = 32;
		for (int i = 0; i < n; i++)
			src->store.write(0, i, 0.15f * (float)((i % 5) + 1), -0.05f);
		src->params[XFXSamplerModule::FN_MULT].setValue(1.f);
		src->params[XFXSamplerModule::FN_INS].setValue(1.f);
		src->params[XFXSamplerModule::FN_REV].setValue(1.f);
		src->store.active = 1;
		json_t* data = src->dataToJson();
		XFXSamplerModule* dst = new XFXSamplerModule;
		// Rack applies the param blob, including Multiply and Insert, before dataFromJson.
		for (int i = 0; i < XFXSamplerModule::NUM_PARAMS; i++)
			dst->params[i].setValue(src->params[i].getValue());
		dst->dataFromJson(data);
		json_decref(data);
		fails += samplerFail(dst->params[XFXSamplerModule::FN_MULT].getValue() < 0.5f && dst->params[XFXSamplerModule::FN_INS].getValue() < 0.5f, "paste turns multiply and insert off");
		fails += samplerFail(dst->params[XFXSamplerModule::FN_REV].getValue() > 0.5f, "paste keeps reverse");
		fails += samplerFail(dst->store.active == 1, "paste keeps the active buffer");
		dst->params[XFXSamplerModule::FN_MULT].setValue(1.f);
		dst->params[XFXSamplerModule::FN_INS].setValue(1.f);
		json_t* again = src->dataToJson();
		dst->dataFromJson(again);
		json_decref(again);
		dst->inputs[XFXSamplerModule::IN_L_INPUT].channels = 1;
		dst->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(5.f, 0);
		dst->params[XFXSamplerModule::LOOP_FEEDBACK].setValue(1.f);
		for (int i = 0; i < 4; i++)
			dst->process(pargs);
		int loadedN = dst->store.length(0);
		std::vector<float> holdL((size_t)loadedN), holdR((size_t)loadedN);
		for (int i = 0; i < loadedN; i++)
			dst->store.read(0, i, holdL[(size_t)i], holdR[(size_t)i]);
		for (int i = 0; i < 200; i++)
			dst->process(pargs);
		dst->drainHistory();
		bool same = dst->store.length(0) == loadedN && loadedN == n;
		for (int i = 0; same && i < loadedN; i++) {
			float dl = 0.f, dr = 0.f;
			dst->store.read(0, i, dl, dr);
			if (dl != holdL[(size_t)i] || dr != holdR[(size_t)i])
				same = false;
		}
		fails += samplerFail(same, "reloading with multiply and insert on leaves the buffer bit-identical");
		fails += samplerFail(dst->takeParked() == 0, "reloading with multiply and insert on pushes no history");
		fails += samplerFail(dst->params[XFXSamplerModule::FN_MULT].getValue() < 0.5f && dst->params[XFXSamplerModule::FN_INS].getValue() < 0.5f, "reload leaves multiply and insert off");
		dst->params[XFXSamplerModule::FN_MULT].setValue(1.f);
		dst->params[XFXSamplerModule::FN_INS].setValue(1.f);
		dst->onReset({});
		fails += samplerFail(dst->params[XFXSamplerModule::FN_MULT].getValue() < 0.5f && dst->params[XFXSamplerModule::FN_INS].getValue() < 0.5f, "reset turns multiply and insert off");
		delete dst;
		delete src;
	}
	{
		XFXSamplerModule* rt = new XFXSamplerModule;
		rt->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		rt->params[XFXSamplerModule::PLAY_SPEED].setValue(1.f);
		rt->params[XFXSamplerModule::PLAY_PITCH].setValue(0.f);
		rt->params[XFXSamplerModule::PLAY_START].setValue(0.f);
		rt->params[XFXSamplerModule::PLAY_LENGTH].setValue(1.f);
		rt->params[XFXSamplerModule::GRAIN_POSITION].setValue(0.f);
		rt->params[XFXSamplerModule::GRAIN_SPRAY].setValue(0.f);
		rt->params[XFXSamplerModule::GRAIN_SHAPE].setValue(1.f);
		rt->params[XFXSamplerModule::GRAIN_SIZE].setValue(0.25f);
		rt->params[XFXSamplerModule::GRAIN_DENSITY].setValue(0.5f);
		rt->params[XFXSamplerModule::GRAIN_SCAN].setValue(1.f);
		rt->params[XFXSamplerModule::GRAIN_BLUR].setValue(0.f);
		rt->params[XFXSamplerModule::SAMPLE_VEL].setValue(0.f);
		rt->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
		const int nBuf = 2000;
		for (int i = 0; i < nBuf; i++)
			rt->store.write(0, i, i < 100 ? 0.25f : -0.35f, 0.f);
		const char* engines[] = {"OFF", "RESAMPLE", "STRETCH", "GRANULAR"};
		const char* modes[] = {"one-shot", "one-shot gated", "loop", "loop gated"};
		for (int eng = 0; eng < 4; eng++) {
			for (int mode = 0; mode < 4; mode++) {
				rt->resetTransport();
				for (int c = 0; c < kSamplerVoices; c++)
					rt->voices[c].reset();
				rt->params[XFXSamplerModule::PLAY_ENGINE].setValue((float)eng);
				rt->params[XFXSamplerModule::PLAY_MODE].setValue((float)mode);
				rt->params[XFXSamplerModule::FN_PLAY].setValue(0.f);
				rt->inputs[XFXSamplerModule::GATE_INPUT].channels = 1;
				rt->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(0.f, 0);
				if (mode == 2) {
					rt->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
					for (int i = 0; i < 500; i++)
						rt->process(pargs);
					rt->params[XFXSamplerModule::FN_PLAY].setValue(0.f);
					rt->process(pargs);
					rt->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
				}
				else {
					rt->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
					for (int i = 0; i < 500; i++)
						rt->process(pargs);
					rt->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(0.f, 0);
					rt->process(pargs);
					rt->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
				}
				rt->process(pargs);
				float head = rt->playheadNorm.load(std::memory_order_acquire);
				for (int i = 0; i < 40; i++)
					rt->process(pargs);
				float y = rt->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
				char msg[160];
				std::snprintf(msg, sizeof msg, "%s %s restarts at the slice start (head %.3f out %.3f)", engines[eng], modes[mode], head, y);
				bool headOk = head >= 0.f && head < 0.04f;
				bool levelOk = y > 0.4f;
				fails += samplerFail(headOk && levelOk, msg);
			}
		}
		rt->params[XFXSamplerModule::PLAY_DIRECTION].setValue(1.f);
		rt->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		for (int eng = 0; eng < 4; eng++) {
			rt->resetTransport();
			for (int c = 0; c < kSamplerVoices; c++)
				rt->voices[c].reset();
			rt->params[XFXSamplerModule::PLAY_ENGINE].setValue((float)eng);
			rt->params[XFXSamplerModule::FN_PLAY].setValue(0.f);
			rt->process(pargs);
			rt->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
			rt->process(pargs);
			float head = rt->playheadNorm.load(std::memory_order_acquire);
			char msg[120];
			std::snprintf(msg, sizeof msg, "%s reverse starts at the end of the slice (head %.3f)", engines[eng], head);
			fails += samplerFail(head > 0.9f, msg);
		}
		delete rt;
	}
	{
		XFXSamplerModule* lv = new XFXSamplerModule;
		lv->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		lv->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		lv->params[XFXSamplerModule::PLAY_SPEED].setValue(1.f);
		lv->params[XFXSamplerModule::PLAY_START].setValue(0.f);
		lv->params[XFXSamplerModule::PLAY_LENGTH].setValue(1.f);
		lv->params[XFXSamplerModule::SAMPLE_VEL].setValue(0.f);
		lv->params[XFXSamplerModule::GRAIN_POSITION].setValue(0.f);
		lv->params[XFXSamplerModule::GRAIN_SPRAY].setValue(0.f);
		lv->params[XFXSamplerModule::GRAIN_SCAN].setValue(1.f);
		lv->params[XFXSamplerModule::GRAIN_DETUNE].setValue(0.f);
		lv->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
		lv->outputs[XFXSamplerModule::OUT_R_OUTPUT].channels = 1;
		const int nSine = 4800;
		for (int i = 0; i < nSine; i++)
			lv->store.write(0, i, 0.5f, 0.5f);
		auto measure = [&](int engine, float pitch, float blur, float size, float density, float shape, float spread, int n, float& peakOut) {
			lv->resetTransport();
			for (int c = 0; c < kSamplerVoices; c++)
				lv->voices[c].reset();
			lv->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
			lv->params[XFXSamplerModule::PLAY_ENGINE].setValue((float)engine);
			lv->params[XFXSamplerModule::PLAY_PITCH].setValue(pitch);
			lv->params[XFXSamplerModule::GRAIN_BLUR].setValue(blur);
			lv->params[XFXSamplerModule::GRAIN_SIZE].setValue(size);
			lv->params[XFXSamplerModule::GRAIN_DENSITY].setValue(density);
			lv->params[XFXSamplerModule::GRAIN_SHAPE].setValue(shape);
			lv->params[XFXSamplerModule::GRAIN_SPREAD].setValue(spread);
			double acc = 0.0;
			float peak = 0.f;
			int count = 0;
			for (int i = 0; i < n; i++) {
				lv->process(pargs);
				if (i < n / 5)
					continue;
				float l = lv->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
				float r = lv->outputs[XFXSamplerModule::OUT_R_OUTPUT].getVoltage(0);
				acc += 0.5 * ((double)l * l + (double)r * r);
				peak = std::max(peak, std::max(std::fabs(l), std::fabs(r)));
				count++;
			}
			float rms = count ? (float)std::sqrt(acc / (double)count) : 0.f;
			peakOut = peak;
			return rms;
		};
		float offPeak = 0.f;
		float offRms = measure(0, 0.f, 0.f, 0.3f, 0.4f, 0.f, 0.f, 3000, offPeak);
		std::printf("level OFF rms %.3f peak %.3f\n", offRms, offPeak);
		const char* engName[] = {"OFF", "RESAMPLE", "STRETCH", "GRANULAR"};
		for (int eng = 1; eng <= 3; eng++) {
			float sizes[] = {0.f, 0.5f, 1.f};
			float dens[] = {0.f, 0.5f, 1.f};
			float shapes[] = {0.f, 1.f};
			float spreads[] = {0.f, 1.f};
			int nSize = eng == 3 ? 3 : 1;
			int nDen = eng == 3 ? 3 : 1;
			int nShape = eng == 3 ? 2 : 1;
			int nSpread = eng == 3 ? 2 : 1;
			for (int is = 0; is < nSize; is++) {
				for (int id = 0; id < nDen; id++) {
					for (int ih = 0; ih < nShape; ih++) {
						for (int ip = 0; ip < nSpread; ip++) {
							float peak = 0.f;
							float rms = measure(eng, 0.f, 0.f, sizes[is], dens[id], shapes[ih], spreads[ip], 2500, peak);
							float db = 20.f * std::log10(std::max(rms, 1e-8f) / std::max(offRms, 1e-8f));
							std::printf("level %s size %.1f dens %.1f shape %.0f spread %.0f rms %.3f peak %.3f (%+.2f dB)\n",
								engName[eng], sizes[is], dens[id], shapes[ih], spreads[ip], rms, peak, db);
							char msg[160];
							std::snprintf(msg, sizeof msg, "%s level within 1.5 dB", engName[eng]);
							fails += samplerFail(std::fabs(db) <= 1.5f && peak < 3.4f, msg);
						}
					}
				}
			}
		}
		for (int i = 0; i < nSine; i++) {
			float s = 0.5f * std::sin(2.f * 3.14159265f * 440.f * (float)i / 48000.f);
			lv->store.write(0, i, s, s);
		}
		float sinePeak = 0.f;
		float sineRms = measure(0, 0.f, 0.f, 0.3f, 0.4f, 0.f, 0.f, 3000, sinePeak);
		std::printf("level OFF sine rms %.3f peak %.3f\n", sineRms, sinePeak);
		for (int eng : {2, 3}) {
			for (float blur : {0.f, 0.5f, 1.f}) {
				float peak = 0.f;
				float rms = measure(eng, 0.f, blur, 0.3f, 0.35f, 0.f, 0.f, 4000, peak);
				float db = 20.f * std::log10(std::max(rms, 1e-8f) / std::max(sineRms, 1e-8f));
				std::printf("blur %s %.0f%% rms %.3f peak %.3f (%+.2f dB)\n", engName[eng], blur * 100.f, rms, peak, db);
				char msg[120];
				std::snprintf(msg, sizeof msg, "%s blur %.0f%% keeps the level", engName[eng], blur * 100.f);
				fails += samplerFail(std::fabs(db) <= 1.5f, msg);
			}
		}
		auto durationOf = [&](int engine, float pitch) {
			lv->resetTransport();
			for (int c = 0; c < kSamplerVoices; c++)
				lv->voices[c].reset();
			lv->params[XFXSamplerModule::PLAY_MODE].setValue(0.f);
			lv->params[XFXSamplerModule::PLAY_ENGINE].setValue((float)engine);
			lv->params[XFXSamplerModule::PLAY_PITCH].setValue(pitch);
			lv->params[XFXSamplerModule::GRAIN_BLUR].setValue(0.f);
			lv->params[XFXSamplerModule::FN_PLAY].setValue(0.f);
			lv->inputs[XFXSamplerModule::GATE_INPUT].channels = 1;
			lv->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(0.f, 0);
			lv->process(pargs);
			lv->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
			int heard = 0;
			int total = 0;
			for (int i = 0; i < 20000; i++) {
				lv->process(pargs);
				total++;
				float y = lv->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
				if (std::fabs(y) > 0.02f)
					heard = total;
				if (heard > 100 && lv->voices[0].envStage == 0 && total > heard + 200)
					break;
			}
			return heard;
		};
		int offDur = durationOf(0, 0.f);
		int upDur = durationOf(1, 12.f);
		int downDur = durationOf(1, -12.f);
		std::printf("resample duration off0 %d up12 %d down12 %d\n", offDur, upDur, downDur);
		fails += samplerFail(std::abs(upDur - offDur) < 1024 && std::abs(downDur - offDur) < 1024, "resample duration matches unity pitch");
		auto centsOf = [](float hz, float expect) {
			return (float)(1200.0 * std::log(std::max(hz, 1e-6f) / expect) / std::log(2.0));
		};
		const int nTone = 24576;
		const int skipTone = 1024;
		auto renderTone = [&](int engine, float semis, float speed, std::vector<float>& y) {
			lv->resetTransport();
			for (int c = 0; c < kSamplerVoices; c++)
				lv->voices[c].reset();
			lv->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
			lv->params[XFXSamplerModule::PLAY_ENGINE].setValue((float)engine);
			lv->params[XFXSamplerModule::PLAY_PITCH].setValue(semis);
			lv->params[XFXSamplerModule::PLAY_SPEED].setValue(speed);
			lv->params[XFXSamplerModule::GRAIN_BLUR].setValue(0.f);
			lv->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
			y.assign(nTone, 0.f);
			for (int i = 0; i < nTone; i++) {
				lv->process(pargs);
				y[i] = lv->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
			}
		};
		auto checkTone = [&](int engine, float semis, float speed, float f0, const char* name) {
			std::vector<float> y;
			renderTone(engine, semis, speed, y);
			const int n = nTone;
			const int skip = skipTone;
			float expectHz = f0 * std::pow(2.f, (engine == 2 ? 0.f : semis) / 12.f);
			std::vector<float> cycleCents;
			double sumPeriod = 0.0;
			double prevT = -1.0;
			for (int i = skip + 1; i < n; i++) {
				if (y[i - 1] <= 0.f && y[i] > 0.f) {
					float den = y[i] - y[i - 1];
					double t = (double)(i - 1);
					if (den != 0.f)
						t += (double)(-y[i - 1] / den);
					if (prevT >= 0.0) {
						double dt = t - prevT;
						sumPeriod += dt;
						float hz = dt > 1.0 ? (float)(48000.0 / dt) : 0.f;
						cycleCents.push_back(centsOf(hz, expectHz));
					}
					prevT = t;
				}
			}
			float meanHz = 0.f;
			float meanCents = 0.f;
			float p95 = 999.f;
			if (cycleCents.size() >= 8 && sumPeriod > 0.0) {
				meanHz = (float)(48000.0 / (sumPeriod / (double)cycleCents.size()));
				meanCents = centsOf(meanHz, expectHz);
				std::vector<float> absC = cycleCents;
				for (size_t i = 0; i < absC.size(); i++)
					absC[i] = std::fabs(absC[i]);
				std::sort(absC.begin(), absC.end());
				p95 = absC[(size_t)(0.95 * (double)(absC.size() - 1))];
			}
			float maxStep = 0.f;
			for (int i = skip + 1; i < n; i++) {
				float d = std::fabs(y[i] - y[i - 1]);
				if (d > maxStep)
					maxStep = d;
			}
			float amp = 2.5f;
			float cleanStep = 2.f * amp * std::fabs(std::sin(3.14159265f * expectHz / 48000.f));
			const int fftN = 8192;
			std::vector<double> re(fftN), im(fftN);
			for (int i = 0; i < fftN; i++) {
				double p = (double)i / (double)fftN;
				double w = 0.35875 - 0.48829 * std::cos(2.0 * 3.141592653589793 * p) + 0.14128 * std::cos(4.0 * 3.141592653589793 * p) - 0.01168 * std::cos(6.0 * 3.141592653589793 * p);
				re[i] = (double)y[skip + i] * w;
				im[i] = 0.0;
			}
			for (int i = 1, j = 0; i < fftN; i++) {
				int bit = fftN >> 1;
				for (; j & bit; bit >>= 1)
					j ^= bit;
				j ^= bit;
				if (i < j) {
					std::swap(re[i], re[j]);
					std::swap(im[i], im[j]);
				}
			}
			for (int len = 2; len <= fftN; len <<= 1) {
				double ang = -2.0 * 3.141592653589793 / (double)len;
				double wRe = std::cos(ang);
				double wIm = std::sin(ang);
				for (int i = 0; i < fftN; i += len) {
					double curRe = 1.0;
					double curIm = 0.0;
					int half = len >> 1;
					for (int k = 0; k < half; k++) {
						int a = i + k;
						int b = a + half;
						double vr = re[b] * curRe - im[b] * curIm;
						double vi = re[b] * curIm + im[b] * curRe;
						re[b] = re[a] - vr;
						im[b] = im[a] - vi;
						re[a] += vr;
						im[a] += vi;
						double nextRe = curRe * wRe - curIm * wIm;
						curIm = curRe * wIm + curIm * wRe;
						curRe = nextRe;
					}
				}
			}
			auto magAt = [&](int bin) {
				return std::sqrt(re[bin] * re[bin] + im[bin] * im[bin]);
			};
			int fundBin = 1;
			double fundMag = 0.0;
			for (int bin = 1; bin < fftN / 2; bin++) {
				double m = magAt(bin);
				if (m > fundMag) {
					fundMag = m;
					fundBin = bin;
				}
			}
			double otherMag = 0.0;
			int otherBin = 0;
			for (int bin = 2; bin < fftN / 2; bin++) {
				bool harmonic = false;
				for (int h = 1; h < 24; h++) {
					int center = (int)(h * fundBin + 0.5);
					if (center >= fftN / 2)
						break;
					if (std::abs(bin - center) <= 5) {
						harmonic = true;
						break;
					}
				}
				if (harmonic)
					continue;
				double m = magAt(bin);
				if (m > otherMag) {
					otherMag = m;
					otherBin = bin;
				}
			}
			float sideDb = fundMag > 0.0 ? (float)(20.0 * std::log10(std::max(otherMag, 1e-12) / fundMag)) : 0.f;
			float otherHz = 48000.f * (float)otherBin / (float)fftN;
			float sideLimit = (engine == 1 && std::fabs(semis + 24.f) < 0.1f) ? -30.f : -40.f;
			const int envWin = 4800;
			float envLo = 1e9f;
			float envHi = 0.f;
			for (int s0 = skip; s0 + envWin <= n; s0 += envWin / 2) {
				double acc = 0.0;
				for (int i = 0; i < envWin; i++)
					acc += (double)y[s0 + i] * y[s0 + i];
				float r = (float)std::sqrt(acc / (double)envWin);
				if (r < envLo)
					envLo = r;
				if (r > envHi)
					envHi = r;
			}
			float ripple = (envLo > 1e-8f) ? (float)(20.0 * std::log10(envHi / envLo)) : 99.f;
			std::printf("%s f0 %.0f %.2f Hz mean %+.2f cents, p95 %.1f cents, step %.3f/%.3f, side %.1f dB at %.0f Hz, ripple %.2f dB\n",
				name, f0, meanHz, meanCents, p95, maxStep, 2.f * cleanStep, sideDb, otherHz, ripple);
			char msg[140];
			std::snprintf(msg, sizeof msg, "%s mean pitch within 5 cents", name);
			fails += samplerFail(std::fabs(meanCents) <= 5.f, msg);
			std::snprintf(msg, sizeof msg, "%s 95th percentile cycle within 30 cents", name);
			fails += samplerFail(p95 <= 30.f, msg);
			std::snprintf(msg, sizeof msg, "%s sample step stays near the sine", name);
			fails += samplerFail(cleanStep > 0.f && maxStep <= 2.f * cleanStep, msg);
			std::snprintf(msg, sizeof msg, "%s sidebands stay %.0f dB down", name, -sideLimit);
			fails += samplerFail(sideDb <= sideLimit, msg);
			std::snprintf(msg, sizeof msg, "%s RMS envelope ripple under 1 dB", name);
			fails += samplerFail(ripple < 1.f, msg);
		};
		const float toneHz[] = {110.f, 220.f, 440.f, 880.f};
		const int nSineLoop = 4800;
		for (float f0 : toneHz) {
			for (int i = 0; i < nSineLoop; i++) {
				float s = 0.5f * std::sin(2.f * 3.14159265f * f0 * (float)i / 48000.f);
				lv->store.write(0, i, s, s);
			}
			std::vector<float> off, resampled, stretched;
			renderTone(0, 0.f, 1.f, off);
			renderTone(1, 0.f, 1.f, resampled);
			renderTone(2, 0.f, 1.f, stretched);
			float diffR = 0.f;
			float diffS = 0.f;
			for (int i = 0; i < nTone; i++) {
				diffR = std::max(diffR, std::fabs(resampled[i] - off[i]));
				diffS = std::max(diffS, std::fabs(stretched[i] - off[i]));
			}
			std::printf("unity f0 %.0f resample-off %.3e stretch-off %.3e\n", f0, diffR, diffS);
			char msg[80];
			std::snprintf(msg, sizeof msg, "resample unity matches OFF at %.0f Hz", f0);
			fails += samplerFail(diffR < 1e-4f, msg);
			std::snprintf(msg, sizeof msg, "stretch 1x matches OFF at %.0f Hz", f0);
			fails += samplerFail(diffS < 1e-4f, msg);
			const float semis[] = {0.f, 12.f, -12.f, 24.f, -24.f};
			for (float s : semis) {
				char name[64];
				std::snprintf(name, sizeof name, "resample %+.0f", s);
				checkTone(1, s, 1.f, f0, name);
			}
			const float speeds[] = {0.5f, 1.f, 2.f};
			for (float sp : speeds) {
				char name[64];
				std::snprintf(name, sizeof name, "stretch %.1fx", sp);
				checkTone(2, 0.f, sp, f0, name);
			}
		}
		lv->params[XFXSamplerModule::PLAY_SPEED].setValue(1.f);
		lv->params[XFXSamplerModule::PLAY_PITCH].setValue(0.f);
		delete lv;
	}
	{
		// RESAMPLE crackle. The splice used to walk off the timeline and snap
		// back a fraction of a period, which is a click on every hop outside
		// about -12..0 semitones. CCRMA does the pitch change; the overlap is
		// folded onto one source period so the snap is gone.
		XFXSamplerModule* cr = new XFXSamplerModule;
		cr->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		cr->params[XFXSamplerModule::PLAY_ENGINE].setValue(1.f);
		cr->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
		cr->params[XFXSamplerModule::GRAIN_BLUR].setValue(0.f);
		const int nBuf = 48000;
		const int nOut = 16384;
		const int skip = 2048;
		const float baseHz = 220.f;
		auto renderWave = [&](bool saw, int buffer, float semis, float speed, int voices, std::vector<float>& y) {
			for (int i = 0; i < nBuf; i++) {
				float p = baseHz * (float)i / 48000.f;
				float s;
				if (saw) {
					float frac = p - std::floor(p);
					s = (frac * 2.f - 1.f) * 0.45f;
				}
				else
					s = 0.45f * std::sin(2.f * 3.14159265f * p);
				cr->store.write(buffer, i, s, s);
			}
			cr->store.active = buffer;
			cr->resetTransport();
			for (int c = 0; c < kSamplerVoices; c++)
				cr->voices[c].reset();
			cr->params[XFXSamplerModule::PLAY_PITCH].setValue(semis);
			cr->params[XFXSamplerModule::PLAY_SPEED].setValue(speed);
			cr->params[XFXSamplerModule::PLAY_ENGINE].setValue(1.f);
			cr->inputs[XFXSamplerModule::VOCT_INPUT].channels = voices;
			for (int c = 0; c < voices; c++)
				cr->inputs[XFXSamplerModule::VOCT_INPUT].setVoltage(0.f, c);
			cr->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = voices;
			y.assign((size_t)nOut, 0.f);
			for (int i = 0; i < nOut; i++) {
				cr->process(pargs);
				y[i] = cr->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
			}
		};
		auto report = [&](const char* wave, float semis, float speed, const std::vector<float>& y) {
			float ratio = std::pow(2.f, semis / 12.f);
			float expectHz = baseHz * ratio;
			double sumPeriod = 0.0;
			double prevT = -1.0;
			int cycles = 0;
			for (int i = skip + 1; i < nOut; i++) {
				if (y[i - 1] <= 0.f && y[i] > 0.f) {
					float den = y[i] - y[i - 1];
					double t = (double)(i - 1);
					if (den != 0.f)
						t += (double)(-y[i - 1] / den);
					if (prevT >= 0.0) {
						sumPeriod += t - prevT;
						cycles++;
					}
					prevT = t;
				}
			}
			float meanHz = (cycles > 4 && sumPeriod > 0.0) ? (float)(48000.0 / (sumPeriod / (double)cycles)) : 0.f;
			float cents = meanHz > 1.f ? (float)(1200.0 * std::log(meanHz / expectHz) / std::log(2.0)) : 999.f;
			float amp = 0.45f * 5.f;
			float cleanStep = 2.f * amp * std::fabs(std::sin(3.14159265f * expectHz / 48000.f));
			if (cleanStep < 1e-4f)
				cleanStep = 1e-4f;
			float maxStep = 0.f;
			int spikes = 0;
			double d2 = 0.0;
			int nStep = 0;
			for (int i = skip + 2; i < nOut; i++) {
				float d = std::fabs(y[i] - y[i - 1]);
				if (d > maxStep)
					maxStep = d;
				if (d > 2.5f * cleanStep)
					spikes++;
				float sd = y[i] - 2.f * y[i - 1] + y[i - 2];
				d2 += (double)sd * sd;
				nStep++;
			}
			float d2rms = nStep > 0 ? (float)std::sqrt(d2 / (double)nStep) : 0.f;
			float expectD2 = amp * std::pow(2.f * 3.14159265f * expectHz / 48000.f, 2.f);
			float rough = expectD2 > 1e-8f ? d2rms / expectD2 : 0.f;
			std::printf("crackle %s %+.0f speed %.2f  %.2f Hz %+.2f cents  step %.3f/%.3f spikes %d rough %.2f\n",
				wave, semis, speed, meanHz, cents, maxStep, cleanStep, spikes, rough);
			return cents;
		};
		const float pitches[] = {-24.f, -18.f, -12.f, -7.f, 0.f, 1.f, 7.f, 12.f, 18.f, 24.f};
		for (int si = 0; si < 10; si++) {
			std::vector<float> y;
			renderWave(false, 0, pitches[si], 1.f, 1, y);
			float cents = report("sine", pitches[si], 1.f, y);
			float ratio = std::pow(2.f, pitches[si] / 12.f);
			float expectHz = baseHz * ratio;
			float amp = 0.45f * 5.f;
			float cleanStep = 2.f * amp * std::fabs(std::sin(3.14159265f * expectHz / 48000.f));
			float maxStep = 0.f;
			int spikes = 0;
			for (int i = skip + 1; i < nOut; i++) {
				float d = std::fabs(y[i] - y[i - 1]);
				if (d > maxStep)
					maxStep = d;
				if (d > 2.5f * cleanStep)
					spikes++;
			}
			char msg[96];
			std::snprintf(msg, sizeof msg, "resample sine %+.0f semitones is in tune", pitches[si]);
			fails += samplerFail(std::fabs(cents) < 8.f, msg);
			std::snprintf(msg, sizeof msg, "resample sine %+.0f has no step spikes", pitches[si]);
			fails += samplerFail(spikes == 0 && maxStep < 2.5f * cleanStep, msg);
			renderWave(true, 0, pitches[si], 1.f, 1, y);
			float sawCents = report("saw", pitches[si], 1.f, y);
			int jumps = 0;
			int cycles = 0;
			double prevT = -1.0;
			bool inJump = false;
			for (int i = skip + 1; i < nOut; i++) {
				if (y[i - 1] <= 0.f && y[i] > 0.f) {
					if (prevT >= 0.0)
						cycles++;
					prevT = (double)i;
				}
				bool big = std::fabs(y[i] - y[i - 1]) > 1.5f;
				if (big && !inJump)
					jumps++;
				inJump = big;
			}
			std::snprintf(msg, sizeof msg, "resample saw %+.0f semitones is in tune", pitches[si]);
			fails += samplerFail(std::fabs(sawCents) < 15.f, msg);
			std::printf("crackle saw-runs %+.0f cycles %d jump-runs %d\n", pitches[si], cycles, jumps);
			std::snprintf(msg, sizeof msg, "resample saw %+.0f has no extra jumps", pitches[si]);
			fails += samplerFail(jumps <= cycles + 4, msg);
		}
		std::vector<float> y;
		renderWave(false, 0, 7.f, 0.5f, 1, y);
		fails += samplerFail(std::fabs(report("sine", 7.f, 0.5f, y)) < 8.f, "resample +7 at half speed is in tune");
		renderWave(false, 0, -7.f, 2.f, 1, y);
		fails += samplerFail(std::fabs(report("sine", -7.f, 2.f, y)) < 8.f, "resample -7 at double speed is in tune");
		renderWave(false, 1, 12.f, 1.f, 1, y);
		fails += samplerFail(std::fabs(report("sineB", 12.f, 1.f, y)) < 8.f, "resample +12 on buffer B is in tune");
		renderWave(false, 0, 12.f, 1.f, 4, y);
		fails += samplerFail(std::fabs(report("sine4", 12.f, 1.f, y)) < 8.f, "resample +12 with 4 voices is in tune");
		cr->params[XFXSamplerModule::PLAY_PITCH].setValue(12.f);
		cr->params[XFXSamplerModule::PLAY_SPEED].setValue(1.f);
		cr->inputs[XFXSamplerModule::VOCT_INPUT].channels = 1;
		auto t0 = std::chrono::steady_clock::now();
		for (int i = 0; i < 2048; i++)
			cr->process(pargs);
		auto t1 = std::chrono::steady_clock::now();
		cr->inputs[XFXSamplerModule::VOCT_INPUT].channels = 16;
		for (int c = 0; c < 16; c++)
			cr->inputs[XFXSamplerModule::VOCT_INPUT].setVoltage(0.f, c);
		cr->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 16;
		for (int i = 0; i < 256; i++)
			cr->process(pargs);
		auto t2 = std::chrono::steady_clock::now();
		for (int i = 0; i < 2048; i++)
			cr->process(pargs);
		auto t3 = std::chrono::steady_clock::now();
		double us1 = std::chrono::duration<double, std::micro>(t1 - t0).count() / 2048.0;
		double us16 = std::chrono::duration<double, std::micro>(t3 - t2).count() / 2048.0;
		std::printf("cpu resample +12  1 voice %.2f us/sample, 16 voices %.2f us/sample\n", us1, us16);
		auto sideDb = [&](const std::vector<float>& y, float toneHz) {
			const int fftN = 8192;
			auto powerAt = [&](float hz) {
				double w = 2.0 * 3.141592653589793 * (double)hz / 48000.0;
				double coeff = 2.0 * std::cos(w);
				double s1 = 0.0;
				double s2 = 0.0;
				for (int i = 0; i < fftN; i++) {
					double p = (double)i / (double)fftN;
					double win = 0.35875 - 0.48829 * std::cos(2.0 * 3.141592653589793 * p) + 0.14128 * std::cos(4.0 * 3.141592653589793 * p) - 0.01168 * std::cos(6.0 * 3.141592653589793 * p);
					double s0 = (double)y[skip + i] * win + coeff * s1 - s2;
					s2 = s1;
					s1 = s0;
				}
				return s1 * s1 + s2 * s2 - coeff * s1 * s2;
			};
			double carrier = powerAt(toneHz);
			if (carrier < 1e-18)
				return 0.f;
			float worst = -200.f;
			const float offsets[] = {46.875f, 93.75f};
			for (int oi = 0; oi < 2; oi++) {
				for (int sign = -1; sign <= 1; sign += 2) {
					float hz = toneHz + (float)sign * offsets[oi];
					if (hz < 20.f || hz > 20000.f)
						continue;
					float db = (float)(10.0 * std::log10(std::max(powerAt(hz), 1e-18) / carrier));
					if (db > worst)
						worst = db;
				}
			}
			return worst;
		};
		const float hfHz[] = {3500.f, 4000.f, 6000.f, 10000.f};
		const float hfSt[] = {-12.f, -7.f, -3.f, 3.f, 7.f, 12.f};
		for (int hi = 0; hi < 4; hi++) {
			for (int si = 0; si < 6; si++) {
				const int nBuf = 48000;
				for (int i = 0; i < nBuf; i++) {
					float s = 0.45f * std::sin(2.f * 3.14159265f * hfHz[hi] * (float)i / 48000.f);
					cr->store.write(0, i, s, s);
				}
				cr->store.active = 0;
				cr->resetTransport();
				for (int c = 0; c < kSamplerVoices; c++)
					cr->voices[c].reset();
				cr->params[XFXSamplerModule::PLAY_PITCH].setValue(hfSt[si]);
				cr->params[XFXSamplerModule::PLAY_SPEED].setValue(1.f);
				cr->params[XFXSamplerModule::PLAY_ENGINE].setValue(1.f);
				cr->inputs[XFXSamplerModule::VOCT_INPUT].channels = 1;
				cr->inputs[XFXSamplerModule::VOCT_INPUT].setVoltage(0.f, 0);
				cr->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
				std::vector<float> hf((size_t)nOut, 0.f);
				for (int i = 0; i < nOut; i++) {
					cr->process(pargs);
					hf[i] = cr->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
				}
				float outHz = hfHz[hi] * std::pow(2.f, hfSt[si] / 12.f);
				float db = sideDb(hf, outHz);
				float dbHop = -200.f;
				float dbHalf = -200.f;
				{
					auto one = [&](float hz) {
						if (hz < 20.f || hz > 20000.f)
							return -200.f;
						const int fftN = 8192;
						double w = 2.0 * 3.141592653589793 * (double)hz / 48000.0;
						double coeff = 2.0 * std::cos(w);
						double s1 = 0.0, s2 = 0.0;
						for (int i = 0; i < fftN; i++) {
							double p = (double)i / (double)fftN;
							double win = 0.35875 - 0.48829 * std::cos(2.0 * 3.141592653589793 * p) + 0.14128 * std::cos(4.0 * 3.141592653589793 * p) - 0.01168 * std::cos(6.0 * 3.141592653589793 * p);
							double s0 = (double)hf[skip + i] * win + coeff * s1 - s2;
							s2 = s1;
							s1 = s0;
						}
						double pow = s1 * s1 + s2 * s2 - coeff * s1 * s2;
						double w0 = 2.0 * 3.141592653589793 * (double)outHz / 48000.0;
						double c0 = 2.0 * std::cos(w0);
						double a1 = 0.0, a2 = 0.0;
						for (int i = 0; i < fftN; i++) {
							double p = (double)i / (double)fftN;
							double win = 0.35875 - 0.48829 * std::cos(2.0 * 3.141592653589793 * p) + 0.14128 * std::cos(4.0 * 3.141592653589793 * p) - 0.01168 * std::cos(6.0 * 3.141592653589793 * p);
							double s0 = (double)hf[skip + i] * win + c0 * a1 - a2;
							a2 = a1;
							a1 = s0;
						}
						double car = a1 * a1 + a2 * a2 - c0 * a1 * a2;
						return (float)(10.0 * std::log10(std::max(pow, 1e-18) / std::max(car, 1e-18)));
					};
					dbHop = std::max(one(outHz + 93.75f), one(outHz - 93.75f));
					dbHalf = std::max(one(outHz + 46.875f), one(outHz - 46.875f));
				}
				float envLo = 1e9f;
				float envHi = 0.f;
				for (int s0 = skip; s0 + 64 <= nOut; s0 += 64) {
					double acc = 0.0;
					for (int i = 0; i < 64; i++)
						acc += (double)hf[s0 + i] * hf[s0 + i];
					float r = (float)std::sqrt(acc / 64.0);
					if (r < envLo)
						envLo = r;
					if (r > envHi)
						envHi = r;
				}
				float envDb = (envLo > 1e-8f) ? (float)(20.0 * std::log10(envHi / envLo)) : 99.f;
				std::printf("hf flutter %.0f Hz %+.0f st  side %.1f dB  hop %.1f half %.1f  envelope %.2f dB\n", hfHz[hi], hfSt[si], db, dbHop, dbHalf, envDb);
				char msg[96];
				std::snprintf(msg, sizeof msg, "resample %.0f Hz %+.0f st hop sidebands stay under -80 dB", hfHz[hi], hfSt[si]);
				fails += samplerFail(db < -80.f, msg);
				std::snprintf(msg, sizeof msg, "resample %.0f Hz %+.0f st envelope stays flat", hfHz[hi], hfSt[si]);
				fails += samplerFail(envDb < 1.f, msg);
			}
		}
		auto worstBlockMs = [&](float semis) {
			cr->resetTransport();
			for (int c = 0; c < kSamplerVoices; c++)
				cr->voices[c].reset();
			cr->params[XFXSamplerModule::PLAY_PITCH].setValue(semis);
			cr->params[XFXSamplerModule::PLAY_SPEED].setValue(1.f);
			cr->params[XFXSamplerModule::PLAY_ENGINE].setValue(1.f);
			cr->inputs[XFXSamplerModule::VOCT_INPUT].channels = 16;
			for (int c = 0; c < 16; c++)
				cr->inputs[XFXSamplerModule::VOCT_INPUT].setVoltage(0.f, c);
			cr->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 16;
			cr->outputs[XFXSamplerModule::OUT_R_OUTPUT].channels = 16;
			double worst = 0.0;
			for (int b = 0; b < 40; b++) {
				struct timespec tb0;
				struct timespec tb1;
				clock_gettime(CLOCK_THREAD_CPUTIME_ID, &tb0);
				for (int i = 0; i < 256; i++)
					cr->process(pargs);
				clock_gettime(CLOCK_THREAD_CPUTIME_ID, &tb1);
				double ms = (double)(tb1.tv_sec - tb0.tv_sec) * 1000.0 + (double)(tb1.tv_nsec - tb0.tv_nsec) / 1.0e6;
				if (ms > worst)
					worst = ms;
			}
			return worst;
		};
		for (int st = -24; st <= 24; st++) {
			double reps[3];
			for (int r = 0; r < 3; r++)
				reps[r] = worstBlockMs((float)st);
			if (reps[0] > reps[1]) {
				double t = reps[0];
				reps[0] = reps[1];
				reps[1] = t;
			}
			if (reps[1] > reps[2]) {
				double t = reps[1];
				reps[1] = reps[2];
				reps[2] = t;
			}
			if (reps[0] > reps[1]) {
				double t = reps[0];
				reps[0] = reps[1];
				reps[1] = t;
			}
			double med = reps[1];
			std::printf("cpu worst 256-block 16 voices %+d st  median %.2f ms  repeats %.2f %.2f %.2f (budget 5.33, half 2.67)\n", st, med, reps[0], reps[1], reps[2]);
			if (med >= 2.67)
				std::printf("WARNING sampler: 16-voice resample %+d st median %.2f ms is over half the block budget\n", st, med);
			char msg[96];
			std::snprintf(msg, sizeof msg, "16-voice resample %+d st worst block stays inside the block budget", st);
			fails += samplerFail(med < 5.33, msg);
		}
		auto nyquistCase = [&](float hz, float semis, float volts) {
			const int nBuf = 48000;
			for (int i = 0; i < nBuf; i++) {
				float s = 0.45f * std::sin(2.f * 3.14159265f * hz * (float)i / 48000.f);
				cr->store.write(0, i, s, s);
			}
			cr->store.active = 0;
			cr->resetTransport();
			for (int c = 0; c < kSamplerVoices; c++)
				cr->voices[c].reset();
			cr->params[XFXSamplerModule::PLAY_PITCH].setValue(semis);
			cr->params[XFXSamplerModule::PLAY_SPEED].setValue(1.f);
			cr->params[XFXSamplerModule::PLAY_ENGINE].setValue(1.f);
			cr->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
			cr->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
			cr->inputs[XFXSamplerModule::VOCT_INPUT].channels = 16;
			for (int c = 0; c < 16; c++)
				cr->inputs[XFXSamplerModule::VOCT_INPUT].setVoltage(volts, c);
			cr->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 16;
			cr->outputs[XFXSamplerModule::OUT_R_OUTPUT].channels = 16;
			int bad = 0;
			for (int i = 0; i < 2048; i++) {
				cr->process(pargs);
				for (int c = 0; c < 16; c++) {
					float l = cr->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(c);
					float r = cr->outputs[XFXSamplerModule::OUT_R_OUTPUT].getVoltage(c);
					if (!std::isfinite(l) || !std::isfinite(r) || l > 12.f || l < -12.f || r > 12.f || r < -12.f)
						bad++;
				}
			}
			std::printf("nyquist resample %.0f Hz pitch %+.0f V/Oct %+.0f  non-finite %d\n", hz, semis, volts, bad);
			char msg[120];
			std::snprintf(msg, sizeof msg, "resample %.0f Hz pitch %+.0f V/Oct %+.0f stays finite", hz, semis, volts);
			fails += samplerFail(bad == 0, msg);
		};
		const float nyHz[] = {10000.f, 15000.f};
		for (int i = 0; i < 2; i++) {
			nyquistCase(nyHz[i], 24.f, 0.f);
			nyquistCase(nyHz[i], 0.f, 10.f);
			nyquistCase(nyHz[i], 24.f, 10.f);
		}
		// One-shot must not wrap. A 0.2 s silence then a 0.3 s burst is one
		// event on the SPEED timeline, for every pitch.
		{
			const int sr = 48000;
			const int silenceN = (int)(0.2f * sr);
			const int burstN = (int)(0.3f * sr);
			const int totalN = silenceN + burstN;
			const int renderN = sr * 2;
			for (int i = 0; i < totalN; i++) {
				float s = 0.f;
				if (i >= silenceN)
					s = 0.5f * std::sin(2.f * 3.14159265f * 440.f * (float)(i - silenceN) / (float)sr);
				cr->store.write(0, i, s, s);
			}
			cr->store.setLength(0, totalN);
			cr->store.active = 0;
			auto playBurst = [&](int mode, int engine, float semis, float speed, int& bursts, int& onset, int& dur, std::vector<float>* rec) {
				cr->resetTransport();
				for (int c = 0; c < kSamplerVoices; c++)
					cr->voices[c].reset();
				cr->params[XFXSamplerModule::PLAY_MODE].setValue((float)mode);
				cr->params[XFXSamplerModule::PLAY_ENGINE].setValue((float)engine);
				cr->params[XFXSamplerModule::PLAY_PITCH].setValue(semis);
				cr->params[XFXSamplerModule::PLAY_SPEED].setValue(speed);
				cr->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
				cr->params[XFXSamplerModule::SAMPLE_ATTACK].setValue(0.f);
				cr->params[XFXSamplerModule::SAMPLE_RELEASE].setValue(0.f);
				cr->inputs[XFXSamplerModule::VOCT_INPUT].channels = 1;
				cr->inputs[XFXSamplerModule::VOCT_INPUT].setVoltage(0.f, 0);
				if (mode == 1) {
					cr->inputs[XFXSamplerModule::GATE_INPUT].channels = 1;
					cr->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
				}
				else
					cr->inputs[XFXSamplerModule::GATE_INPUT].channels = 0;
				cr->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
				const float thresh = 0.15f;
				int gapLimit = (int)(0.010f * sr);
				int inBurst = 0;
				int gap = 0;
				int burstCount = 0;
				int firstOn = -1;
				int firstEnd = -1;
				int runOn = -1;
				if (rec)
					rec->assign((size_t)renderN, 0.f);
				for (int i = 0; i < renderN; i++) {
					cr->process(pargs);
					float v = cr->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
					if (rec)
						(*rec)[(size_t)i] = v;
					bool hot = std::fabs(v) > thresh;
					if (hot) {
						if (!inBurst) {
							if (burstCount == 0 || gap > gapLimit) {
								burstCount++;
								runOn = i;
							}
							inBurst = 1;
						}
						gap = 0;
						if (burstCount == 1)
							firstEnd = i;
						if (firstOn < 0)
							firstOn = runOn;
					}
					else if (inBurst) {
						gap++;
						if (gap > gapLimit)
							inBurst = 0;
					}
				}
				bursts = burstCount;
				onset = firstOn < 0 ? 0 : firstOn;
				dur = (firstOn < 0 || firstEnd < firstOn) ? 0 : (firstEnd - firstOn + 1);
			};
			const float shotSpeeds[] = {1.f, 0.82f};
			int offOnset[2];
			int offDur[2];
			for (int si = 0; si < 2; si++) {
				int bursts = 0, onset = 0, dur = 0;
				playBurst(0, 0, 0.f, shotSpeeds[si], bursts, onset, dur, NULL);
				offOnset[si] = onset;
				offDur[si] = dur;
				std::printf("oneshot OFF speed %.2f  bursts %d onset %d dur %d\n", shotSpeeds[si], bursts, onset, dur);
				fails += samplerFail(bursts == 1, "one-shot OFF reference is a single burst");
			}
			const float shotSt[] = {-24.f, -12.f, -7.f, 0.f, 5.f, 7.f, 12.f, 24.f};
			const int shotModes[] = {0, 1};
			const int fftN = 8192;
			auto spectrum = [&](const std::vector<float>& y, int start, std::vector<double>& mag) {
				mag.assign((size_t)fftN, 0.0);
				std::vector<double> re((size_t)fftN), im((size_t)fftN);
				for (int i = 0; i < fftN; i++) {
					double p = ((double)i + 0.5) / (double)fftN;
					double w = 0.35875 - 0.48829 * std::cos(2.0 * 3.141592653589793 * p) + 0.14128 * std::cos(4.0 * 3.141592653589793 * p) - 0.01168 * std::cos(6.0 * 3.141592653589793 * p);
					int idx = start + i;
					re[(size_t)i] = (idx >= 0 && idx < (int)y.size()) ? (double)y[(size_t)idx] * w : 0.0;
					im[(size_t)i] = 0.0;
				}
				for (int i = 1, j = 0; i < fftN; i++) {
					int bit = fftN >> 1;
					for (; j & bit; bit >>= 1)
						j ^= bit;
					j ^= bit;
					if (i < j) {
						std::swap(re[(size_t)i], re[(size_t)j]);
						std::swap(im[(size_t)i], im[(size_t)j]);
					}
				}
				for (int len = 2; len <= fftN; len <<= 1) {
					double ang = -2.0 * 3.141592653589793 / (double)len;
					double wRe = std::cos(ang);
					double wIm = std::sin(ang);
					for (int i = 0; i < fftN; i += len) {
						double cRe = 1.0, cIm = 0.0;
						for (int k = 0; k < len / 2; k++) {
							int a = i + k;
							int b = a + len / 2;
							double tRe = cRe * re[(size_t)b] - cIm * im[(size_t)b];
							double tIm = cRe * im[(size_t)b] + cIm * re[(size_t)b];
							re[(size_t)b] = re[(size_t)a] - tRe;
							im[(size_t)b] = im[(size_t)a] - tIm;
							re[(size_t)a] += tRe;
							im[(size_t)a] += tIm;
							double nRe = cRe * wRe - cIm * wIm;
							cIm = cRe * wIm + cIm * wRe;
							cRe = nRe;
						}
					}
				}
				for (int i = 0; i < fftN; i++)
					mag[(size_t)i] = std::sqrt(re[(size_t)i] * re[(size_t)i] + im[(size_t)i] * im[(size_t)i]);
			};
			auto toneOf = [&](const std::vector<float>& y, int onset, int dur, float& hz, float& spurDb, float& spurHz, float& spur2Hz, float& spur2Db) {
				hz = 0.f;
				spurDb = 0.f;
				spurHz = 0.f;
				spur2Hz = 0.f;
				spur2Db = -200.f;
				if (dur < fftN + 64)
					return;
				int start = onset + (dur - fftN) / 2;
				std::vector<double> mag;
				spectrum(y, start, mag);
				int peak = 1;
				for (int i = 2; i < fftN / 2; i++) {
					if (mag[(size_t)i] > mag[(size_t)peak])
						peak = i;
				}
				double denom = mag[(size_t)(peak - 1)] - 2.0 * mag[(size_t)peak] + mag[(size_t)(peak + 1)];
				double delta = 0.0;
				if (std::fabs(denom) > 1e-18)
					delta = 0.5 * (mag[(size_t)(peak - 1)] - mag[(size_t)(peak + 1)]) / denom;
				if (delta > 0.5)
					delta = 0.5;
				if (delta < -0.5)
					delta = -0.5;
				hz = (float)((peak + delta) * (double)sr / (double)fftN);
				double fund = mag[(size_t)peak];
				double binHz = (double)sr / (double)fftN;
				double worst = 0.0;
				double second = 0.0;
				int worstBin = 0;
				int secondBin = 0;
				for (int i = 2; i < fftN / 2 - 1; i++) {
					if (mag[(size_t)i] < mag[(size_t)(i - 1)] || mag[(size_t)i] < mag[(size_t)(i + 1)])
						continue;
					double f = (double)i * binHz;
					if (f < 20.0 || f > 20000.0)
						continue;
					bool harmonic = false;
					for (int h = 1; h < 64; h++) {
						double hf = (double)h * (double)hz;
						if (hf - 12.0 * binHz > 20000.0)
							break;
						if (std::fabs(f - hf) <= 8.0 * binHz)
							harmonic = true;
					}
					if (!harmonic && mag[(size_t)i] > worst) {
						second = worst;
						secondBin = worstBin;
						worst = mag[(size_t)i];
						worstBin = i;
					}
					else if (!harmonic && mag[(size_t)i] > second) {
						second = mag[(size_t)i];
						secondBin = i;
					}
				}
				spurHz = (float)(worstBin * binHz);
				spur2Hz = (float)(secondBin * binHz);
				spurDb = fund > 0.0 ? (float)(20.0 * std::log10(std::max(worst, 1e-18) / fund)) : 0.f;
				spur2Db = fund > 0.0 ? (float)(20.0 * std::log10(std::max(second, 1e-18) / fund)) : 0.f;
			};
			float loopSpur[8][2];
			for (int si = 0; si < 2; si++) {
				for (int pi = 0; pi < 8; pi++) {
					const int toneN = 48000;
					for (int i = 0; i < toneN; i++) {
						float s = 0.5f * std::sin(2.f * 3.14159265f * 440.f * (float)i / (float)sr);
						cr->store.write(0, i, s, s);
					}
					cr->store.setLength(0, toneN);
					std::vector<float> loopY;
					int bursts = 0, onset = 0, dur = 0;
					playBurst(2, 1, shotSt[pi], shotSpeeds[si], bursts, onset, dur, &loopY);
					float hz = 0.f, spur = 0.f, spurHz = 0.f, spur2Hz = 0.f, spur2Db = 0.f;
					toneOf(loopY, 4096, fftN + 128, hz, spur, spurHz, spur2Hz, spur2Db);
					loopSpur[pi][si] = spur;
				}
			}
			for (int i = 0; i < totalN; i++) {
				float s = 0.f;
				if (i >= silenceN)
					s = 0.5f * std::sin(2.f * 3.14159265f * 440.f * (float)(i - silenceN) / (float)sr);
				cr->store.write(0, i, s, s);
			}
			cr->store.setLength(0, totalN);
			for (int mi = 0; mi < 2; mi++) {
				for (int si = 0; si < 2; si++) {
					for (int pi = 0; pi < 8; pi++) {
						std::vector<float> y;
						int bursts = 0, onset = 0, dur = 0;
						playBurst(shotModes[mi], 1, shotSt[pi], shotSpeeds[si], bursts, onset, dur, &y);
						int dOn = onset - offOnset[si];
						int dDur = dur - offDur[si];
						if (dOn < 0)
							dOn = -dOn;
						if (dDur < 0)
							dDur = -dDur;
						float expect = 440.f * std::pow(2.f, shotSt[pi] / 12.f);
						float hz = 0.f, spur = 0.f, spurHz = 0.f, spur2Hz = 0.f, spur2Db = 0.f;
						toneOf(y, onset, dur, hz, spur, spurHz, spur2Hz, spur2Db);
						float cents = (hz > 1.f) ? (float)(1200.0 * std::log(hz / expect) / std::log(2.0)) : 999.f;
						std::printf("oneshot mode %d %+.0f st speed %.2f  bursts %d onset %d (%d) dur %d (%d)  %.2f Hz %+.2f cents  spur %.1f dB at %.0f Hz  next %.1f at %.0f  loop %.1f dB\n",
							shotModes[mi], shotSt[pi], shotSpeeds[si], bursts, onset, onset - offOnset[si], dur, dur - offDur[si], hz, cents, spur, spurHz, spur2Db, spur2Hz, loopSpur[pi][si]);
						char msg[160];
						std::snprintf(msg, sizeof msg, "one-shot mode %d %+.0f st speed %.2f is a single burst", shotModes[mi], shotSt[pi], shotSpeeds[si]);
						fails += samplerFail(bursts == 1, msg);
						std::snprintf(msg, sizeof msg, "one-shot mode %d %+.0f st speed %.2f onset stays within 2 ms of OFF", shotModes[mi], shotSt[pi], shotSpeeds[si]);
						fails += samplerFail(dOn <= (int)(0.002f * sr), msg);
						std::snprintf(msg, sizeof msg, "one-shot mode %d %+.0f st speed %.2f duration matches OFF within 2 ms", shotModes[mi], shotSt[pi], shotSpeeds[si]);
						fails += samplerFail(dDur <= (int)(0.002f * sr), msg);
						std::snprintf(msg, sizeof msg, "one-shot mode %d %+.0f st speed %.2f pitch within 5 cents", shotModes[mi], shotSt[pi], shotSpeeds[si]);
						fails += samplerFail(std::fabs(cents) <= 5.f, msg);
						std::snprintf(msg, sizeof msg, "one-shot mode %d %+.0f st speed %.2f spur under -60 dB", shotModes[mi], shotSt[pi], shotSpeeds[si]);
						fails += samplerFail(spur <= -60.f, msg);
						std::snprintf(msg, sizeof msg, "one-shot mode %d %+.0f st speed %.2f spur at least as good as Loop", shotModes[mi], shotSt[pi], shotSpeeds[si]);
						fails += samplerFail(spur <= loopSpur[pi][si] + 3.f, msg);
					}
				}
			}
		// Padded buffer: silence, tone, silence. The tone is an integer-sample
		// phase in double, stored as float. One-shot must stay on the Speed
		// timeline and must not drop out where the pitch read meets that silence.
		{
			const int silenceN = (int)(0.2 * sr);
			const int burstN = (int)(0.3 * sr);
			const int totalN = sr * 2;
			for (int i = 0; i < totalN; i++) {
				float s = 0.f;
				if (i >= silenceN && i < silenceN + burstN) {
					double phase = (double)(i - silenceN) * 440.0 / (double)sr;
					s = (float)(0.5 * std::sin(2.0 * 3.141592653589793 * phase));
				}
				cr->store.write(0, i, s, s);
			}
			cr->store.setLength(0, totalN);
			cr->store.active = 0;
			auto playPad = [&](int mode, int engine, float semis, float speed, std::vector<float>& rec) {
				cr->resetTransport();
				for (int c = 0; c < kSamplerVoices; c++)
					cr->voices[c].reset();
				cr->params[XFXSamplerModule::PLAY_MODE].setValue((float)mode);
				cr->params[XFXSamplerModule::PLAY_ENGINE].setValue((float)engine);
				cr->params[XFXSamplerModule::PLAY_PITCH].setValue(semis);
				cr->params[XFXSamplerModule::PLAY_SPEED].setValue(speed);
				cr->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
				cr->params[XFXSamplerModule::SAMPLE_ATTACK].setValue(0.f);
				cr->params[XFXSamplerModule::SAMPLE_RELEASE].setValue(0.f);
				cr->params[XFXSamplerModule::PLAY_START].setValue(0.f);
				cr->params[XFXSamplerModule::PLAY_LENGTH].setValue(1.f);
				cr->inputs[XFXSamplerModule::VOCT_INPUT].channels = 1;
				cr->inputs[XFXSamplerModule::VOCT_INPUT].setVoltage(0.f, 0);
				if (mode == 1) {
					cr->inputs[XFXSamplerModule::GATE_INPUT].channels = 1;
					cr->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
				}
				else
					cr->inputs[XFXSamplerModule::GATE_INPUT].channels = 0;
				cr->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
				rec.assign((size_t)totalN, 0.f);
				for (int i = 0; i < totalN; i++) {
					cr->process(pargs);
					rec[(size_t)i] = cr->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
				}
			};
			auto burstsOf = [&](const std::vector<float>& y, float th, int& bursts, int& onset, int& dur) {
				int gapLim = (int)(0.001f * sr);
				int inb = 0, gap = 0, first = -1, last = -1, count = 0;
				for (int i = 0; i < (int)y.size(); i++) {
					bool hot = std::fabs(y[(size_t)i]) > th;
					if (hot) {
						if (!inb && (count == 0 || gap > gapLim))
							count++;
						inb = 1;
						gap = 0;
						if (first < 0)
							first = i;
						if (count == 1)
							last = i;
					}
					else if (inb) {
						gap++;
						if (gap > gapLim)
							inb = 0;
					}
				}
				bursts = count;
				onset = first < 0 ? 0 : first;
				dur = (first < 0 || last < first) ? 0 : last - first + 1;
			};
			int padOn[2], padDur[2];
			float padPeak[2];
			for (int si = 0; si < 2; si++) {
				std::vector<float> y;
				playPad(0, 0, 0.f, shotSpeeds[si], y);
				float peak = 0.f;
				for (size_t i = 0; i < y.size(); i++)
					peak = std::max(peak, std::fabs(y[i]));
				int bursts = 0, onset = 0, dur = 0;
				burstsOf(y, peak * std::pow(10.f, -40.f / 20.f), bursts, onset, dur);
				padOn[si] = onset;
				padDur[si] = dur;
				padPeak[si] = peak;
				std::printf("pad OFF speed %.2f bursts %d onset %d dur %d\n", shotSpeeds[si], bursts, onset, dur);
				fails += samplerFail(bursts == 1, "padded one-shot OFF reference is a single burst");
			}
			// Local sinusoid fit over 10 ms windows, skipping the first and last
			// 2 ms. A hard period join shows up here even when a long FFT does not.
			auto fitDb = [&](const std::vector<float>& y, int onset, int dur, double hz) -> float {
				int edge = (int)(0.002f * sr);
				int win = (int)(0.010f * sr);
				int step = (int)(0.005f * sr);
				int a = onset + edge;
				int b = onset + dur - edge;
				if (b - a < win)
					return 0.f;
				double omega = 2.0 * 3.141592653589793 * hz / (double)sr;
				float worst = -200.f;
				for (int s = a; s + win <= b; s += step) {
					double ss = 0, cc = 0, sc = 0, sy = 0, cy = 0, yy = 0;
					for (int i = 0; i < win; i++) {
						double sn = std::sin(omega * (double)i);
						double cs = std::cos(omega * (double)i);
						double v = (double)y[(size_t)(s + i)];
						ss += sn * sn;
						cc += cs * cs;
						sc += sn * cs;
						sy += sn * v;
						cy += cs * v;
						yy += v * v;
					}
					double det = ss * cc - sc * sc;
					if (std::fabs(det) < 1e-18 || yy < 1e-18)
						continue;
					double A = (sy * cc - cy * sc) / det;
					double B = (cy * ss - sy * sc) / det;
					double err = yy - A * sy - B * cy;
					if (err < 0.0)
						err = 0.0;
					float db = (float)(10.0 * std::log10(err / yy + 1e-30));
					if (db > worst)
						worst = db;
				}
				return worst;
			};
			auto harmDb = [&](const std::vector<float>& y, int onset, int dur, double hz) -> float {
				int edge = (int)(0.002f * sr);
				int a = onset + edge;
				int b = onset + dur - edge;
				const int N = 8192;
				if (b - a < N)
					return 0.f;
				int start = a + (b - a - N) / 2;
				auto goer = [&](double freq) -> double {
					double w = 2.0 * 3.141592653589793 * freq / (double)sr;
					double coeff = 2.0 * std::cos(w);
					double s1 = 0, s2 = 0;
					for (int i = 0; i < N; i++) {
						double p = ((double)i + 0.5) / (double)N;
						double bw = 0.35875 - 0.48829 * std::cos(2.0 * 3.141592653589793 * p) + 0.14128 * std::cos(4.0 * 3.141592653589793 * p) - 0.01168 * std::cos(6.0 * 3.141592653589793 * p);
						double v = (double)y[(size_t)(start + i)] * bw;
						double s0 = v + coeff * s1 - s2;
						s2 = s1;
						s1 = s0;
					}
					return s1 * s1 + s2 * s2 - coeff * s1 * s2;
				};
				double fund = goer(hz);
				float worst = -200.f;
				for (int h = 2; h < 24; h++) {
					double f = hz * (double)h;
					if (f >= 20000.0)
						break;
					double p = goer(f);
					float db = (float)(10.0 * std::log10(p / fund + 1e-30));
					if (db > worst)
						worst = db;
				}
				return worst;
			};
			for (int mi = 0; mi < 2; mi++) {
				for (int si = 0; si < 2; si++) {
					for (int pi = 0; pi < 8; pi++) {
						std::vector<float> y;
						playPad(shotModes[mi], 1, shotSt[pi], shotSpeeds[si], y);
						float th = padPeak[si] * std::pow(10.f, -40.f / 20.f);
						int bursts = 0, onset = 0, dur = 0;
						burstsOf(y, th, bursts, onset, dur);
						int dOn = onset - padOn[si];
						int dDur = dur - padDur[si];
						if (dOn < 0)
							dOn = -dOn;
						if (dDur < 0)
							dDur = -dDur;
						float hz = 0.f, spur = 0.f, spurHz = 0.f, spur2Hz = 0.f, spur2Db = 0.f;
						toneOf(y, onset, dur, hz, spur, spurHz, spur2Hz, spur2Db);
						float expect = 440.f * std::pow(2.f, shotSt[pi] / 12.f);
						float cents = hz > 1.f ? (float)(1200.0 * std::log(hz / expect) / std::log(2.0)) : 999.f;
						float fit = fitDb(y, onset, dur, (double)expect);
						float harm = harmDb(y, onset, dur, (double)expect);
						std::printf("pad mode %d %+.0f st speed %.2f bursts %d onset %d (%d) dur %d (%d) %.2f Hz %+.2f c spur %.1f dB at %.0f Hz fit %.1f dB harm %.1f dB\n",
							shotModes[mi], shotSt[pi], shotSpeeds[si], bursts, onset, onset - padOn[si], dur, dur - padDur[si], hz, cents, spur, spurHz, fit, harm);
						char msg[180];
						std::snprintf(msg, sizeof msg, "padded one-shot mode %d %+.0f st speed %.2f is a single burst", shotModes[mi], shotSt[pi], shotSpeeds[si]);
						fails += samplerFail(bursts == 1, msg);
						std::snprintf(msg, sizeof msg, "padded one-shot mode %d %+.0f st speed %.2f onset within 2 ms of OFF", shotModes[mi], shotSt[pi], shotSpeeds[si]);
						fails += samplerFail(dOn <= (int)(0.002f * sr), msg);
						std::snprintf(msg, sizeof msg, "padded one-shot mode %d %+.0f st speed %.2f duration within 2 ms of OFF", shotModes[mi], shotSt[pi], shotSpeeds[si]);
						fails += samplerFail(dDur <= (int)(0.002f * sr), msg);
						std::snprintf(msg, sizeof msg, "padded one-shot mode %d %+.0f st speed %.2f pitch within 5 cents", shotModes[mi], shotSt[pi], shotSpeeds[si]);
						fails += samplerFail(std::fabs(cents) <= 5.f, msg);
						std::snprintf(msg, sizeof msg, "padded one-shot mode %d %+.0f st speed %.2f spur under -60 dB", shotModes[mi], shotSt[pi], shotSpeeds[si]);
						fails += samplerFail(spur <= -60.f, msg);
						std::snprintf(msg, sizeof msg, "padded one-shot mode %d %+.0f st speed %.2f sinusoid fit under -60 dB", shotModes[mi], shotSt[pi], shotSpeeds[si]);
						fails += samplerFail(fit <= -60.f, msg);
						std::snprintf(msg, sizeof msg, "padded one-shot mode %d %+.0f st speed %.2f harmonic spur under -60 dB", shotModes[mi], shotSt[pi], shotSpeeds[si]);
						fails += samplerFail(harm <= -60.f, msg);
					}
				}
			}
			const float hiSt[] = {19.f, 20.f, 21.f, 22.f, 23.f, 24.f};
			auto runHi = [&](const char* variant, float sourceHz) {
				for (int mi = 0; mi < 2; mi++) {
					for (int si = 0; si < 2; si++) {
						for (int pi = 0; pi < 6; pi++) {
							std::vector<float> y;
							playPad(shotModes[mi], 1, hiSt[pi], shotSpeeds[si], y);
							float th = padPeak[si] * std::pow(10.f, -40.f / 20.f);
							int bursts = 0, onset = 0, dur = 0;
							burstsOf(y, th, bursts, onset, dur);
							int dDur = dur - padDur[si];
							if (dDur < 0)
								dDur = -dDur;
							int quiet = 0, quietMax = 0;
							int end = onset + dur;
							if (end > (int)y.size())
								end = (int)y.size();
							for (int i = onset; i < end; i++) {
								if (std::fabs(y[(size_t)i]) <= th) {
									quiet++;
									if (quiet > quietMax)
										quietMax = quiet;
								}
								else
									quiet = 0;
							}
							float expect = sourceHz * std::pow(2.f, hiSt[pi] / 12.f);
							float fit = fitDb(y, onset, dur, (double)expect);
							float harm = harmDb(y, onset, dur, (double)expect);
							float hz = 0.f, spur = 0.f, spurHz = 0.f, spur2Hz = 0.f, spur2Db = 0.f;
							toneOf(y, onset, dur, hz, spur, spurHz, spur2Hz, spur2Db);
							float cents = hz > 1.f ? (float)(1200.0 * std::log(hz / expect) / std::log(2.0)) : 999.f;
							int edge = (int)(0.002f * sr);
							int a = onset + edge;
							int b = onset + dur - edge;
							int splices = 0;
							if (b - a > 64) {
								double omega = 2.0 * 3.141592653589793 * (double)expect / (double)sr;
								double ss = 0, cc = 0, sc = 0, sy = 0, cy = 0;
								for (int i = a; i < b; i++) {
									double sn = std::sin(omega * (double)(i - a));
									double cs = std::cos(omega * (double)(i - a));
									double v = (double)y[(size_t)i];
									ss += sn * sn;
									cc += cs * cs;
									sc += sn * cs;
									sy += sn * v;
									cy += cs * v;
								}
								double det = ss * cc - sc * sc;
								double A = 0, B = 0;
								if (std::fabs(det) > 1e-18) {
									A = (sy * cc - cy * sc) / det;
									B = (cy * ss - sy * sc) / det;
								}
								double peak = std::sqrt(A * A + B * B);
								int last = -100000;
								for (int i = a; i < b; i++) {
									double sn = std::sin(omega * (double)(i - a));
									double cs = std::cos(omega * (double)(i - a));
									double err = std::fabs((double)y[(size_t)i] - (A * sn + B * cs));
									if (peak > 1e-6 && err > 0.05 * peak && i - last > 8) {
										splices++;
										last = i;
									}
								}
							}
							std::printf("pad hi %s mode %d %+.0f st speed %.2f bursts %d dur %d (%d) quiet %d fit %.1f dB harm %.1f dB %+.2f c splices %d\n",
								variant, shotModes[mi], hiSt[pi], shotSpeeds[si], bursts, dur, dur - padDur[si], quietMax, fit, harm, cents, splices);
							char msg[200];
							std::snprintf(msg, sizeof msg, "%s padded one-shot mode %d %+.0f st speed %.2f stays one burst", variant, shotModes[mi], hiSt[pi], shotSpeeds[si]);
							fails += samplerFail(bursts == 1, msg);
							std::snprintf(msg, sizeof msg, "%s padded one-shot mode %d %+.0f st speed %.2f has no quiet run over 2 ms", variant, shotModes[mi], hiSt[pi], shotSpeeds[si]);
							fails += samplerFail(quietMax <= (int)(0.002f * sr), msg);
							std::snprintf(msg, sizeof msg, "%s padded one-shot mode %d %+.0f st speed %.2f duration within 2 ms", variant, shotModes[mi], hiSt[pi], shotSpeeds[si]);
							fails += samplerFail(dDur <= (int)(0.002f * sr), msg);
							std::snprintf(msg, sizeof msg, "%s padded one-shot mode %d %+.0f st speed %.2f pitch within 1 cent", variant, shotModes[mi], hiSt[pi], shotSpeeds[si]);
							fails += samplerFail(std::fabs(cents) < 1.f, msg);
							std::snprintf(msg, sizeof msg, "%s padded one-shot mode %d %+.0f st speed %.2f has no splice clicks", variant, shotModes[mi], hiSt[pi], shotSpeeds[si]);
							fails += samplerFail(splices == 0, msg);
						}
					}
				}
			};
			for (int i = 0; i < totalN; i++) {
				float s = 0.f;
				if (i >= silenceN && i < silenceN + burstN)
					s = 0.5f * std::sin(2.f * 3.14159265f * 440.f * (float)(i - silenceN) / (float)sr);
				cr->store.write(0, i, s, s);
			}
			cr->store.setLength(0, totalN);
			runHi("float", 440.f);
			for (int i = 0; i < totalN; i++) {
				float s = 0.f;
				if (i >= silenceN && i < silenceN + burstN)
					s = (float)(0.5 * std::sin(2.0 * 3.141592653589793 * (double)(i - silenceN) * 440.0 / (double)sr));
				cr->store.write(0, i, s, s);
			}
			cr->store.setLength(0, totalN);
			runHi("double", 440.f);
			// 440.000 Hz at 48 kHz is exactly 11 cycles in 1200 samples, so the
			// integer hop locks and the gap never appears. A double-cast sine a
			// few hundredths of a hertz off measures a period that is not an
			// integer cycle, which is the source the box gap was measured on.
			const double offHz = 440.01;
			for (int i = 0; i < totalN; i++) {
				float s = 0.f;
				if (i >= silenceN && i < silenceN + burstN)
					s = (float)(0.5 * std::sin(2.0 * 3.141592653589793 * (double)(i - silenceN) * offHz / (double)sr));
				cr->store.write(0, i, s, s);
			}
			cr->store.setLength(0, totalN);
			runHi("double-off", (float)offHz);
		}
		// Pitch has to move a non-periodic buffer too. A sine always has a
		// period, so it never hit the one-shot path that pinned the read.
		{
			const int nBuf = sr;
			auto rnd = [](uint32_t& s) -> float {
				s = s * 1664525u + 1013904223u;
				return ((int)(s >> 8) % 20001 - 10000) / 10000.f;
			};
			auto writeNoise = [&](int kind) {
				// Wide band around 1.2 kHz. The crossings are not a stable
				// period, and the hump moves when the buffer is pitched.
				uint32_t state = kind == 0 ? 0xA11CEu : 0xD4E5F6u;
				const double f0 = 1200.0;
				const double q = 2.0;
				double w0 = 2.0 * 3.141592653589793 * f0 / (double)sr;
				double alpha = std::sin(w0) / (2.0 * q);
				double a0 = 1.0 + alpha;
				double b0 = alpha / a0, b1 = 0.0, b2 = -alpha / a0;
				double a1 = -2.0 * std::cos(w0) / a0, a2 = (1.0 - alpha) / a0;
				double x1 = 0, x2 = 0, y1 = 0, y2 = 0;
				int cycles = 0;
				double prev = -1, sum = 0, sumSq = 0;
				float y0 = 0.f;
				for (int i = 0; i < nBuf; i++) {
					double x = rnd(state);
					double y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
					x2 = x1;
					x1 = x;
					y2 = y1;
					y1 = y;
					float env = 1.f;
					if (kind == 1) {
						float t = (float)i / (float)sr;
						env = std::exp(-t / 0.55f);
					}
					float s = (float)y * 0.9f * env;
					if (i > 0 && i < 4096 && y0 <= 0.f && s > 0.f) {
						float den = s - y0;
						double t = (double)(i - 1);
						if (den != 0.f)
							t += (double)(-y0 / den);
						if (prev >= 0.0) {
							double dt = t - prev;
							sum += dt;
							sumSq += dt * dt;
							cycles++;
						}
						prev = t;
					}
					y0 = s;
					cr->store.write(0, i, s, s);
				}
				double mean = cycles > 0 ? sum / (double)cycles : 0;
				double var = cycles > 0 ? sumSq / (double)cycles - mean * mean : 0;
				std::printf("nontonal %s crossings %d var %.3f\n", kind ? "drum" : "noise", cycles, var);
				fails += samplerFail(cycles < 8 || var > 0.25, kind ? "drum source is not a stable tone" : "noise source is not a stable tone");
				cr->store.setLength(0, nBuf);
				cr->store.active = 0;
			};
			auto renderPitch = [&](int mode, int engine, float semis, float speed, int root, bool patchVoct, std::vector<float>& rec) {
				cr->resetTransport();
				for (int c = 0; c < kSamplerVoices; c++)
					cr->voices[c].reset();
				cr->params[XFXSamplerModule::PLAY_MODE].setValue((float)mode);
				cr->params[XFXSamplerModule::PLAY_ENGINE].setValue((float)engine);
				cr->params[XFXSamplerModule::PLAY_PITCH].setValue(semis);
				cr->params[XFXSamplerModule::PLAY_SPEED].setValue(speed);
				cr->params[XFXSamplerModule::PLAY_ROOT].setValue((float)root);
				cr->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
				cr->params[XFXSamplerModule::SAMPLE_ATTACK].setValue(0.f);
				cr->params[XFXSamplerModule::SAMPLE_RELEASE].setValue(0.f);
				cr->params[XFXSamplerModule::GRAIN_SPRAY].setValue(0.f);
				cr->params[XFXSamplerModule::GRAIN_DETUNE].setValue(0.f);
				cr->params[XFXSamplerModule::GRAIN_SPREAD].setValue(0.f);
				cr->params[XFXSamplerModule::GRAIN_SCAN].setValue(1.f);
				if (patchVoct) {
					cr->inputs[XFXSamplerModule::VOCT_INPUT].channels = 1;
					cr->inputs[XFXSamplerModule::VOCT_INPUT].setVoltage(0.f, 0);
				}
				else
					cr->inputs[XFXSamplerModule::VOCT_INPUT].channels = 0;
				if (mode == 1 || mode == 3) {
					cr->inputs[XFXSamplerModule::GATE_INPUT].channels = 1;
					cr->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
				}
				else
					cr->inputs[XFXSamplerModule::GATE_INPUT].channels = 0;
				cr->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
				rec.assign((size_t)nBuf, 0.f);
				for (int i = 0; i < nBuf; i++) {
					cr->process(pargs);
					rec[(size_t)i] = cr->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
				}
			};
			auto magOf = [&](const std::vector<float>& y, int start, int N, std::vector<double>& mag) {
				std::vector<double> re((size_t)N), im((size_t)N);
				for (int i = 0; i < N; i++) {
					double p = ((double)i + 0.5) / (double)N;
					double w = 0.35875 - 0.48829 * std::cos(2.0 * 3.141592653589793 * p) + 0.14128 * std::cos(4.0 * 3.141592653589793 * p) - 0.01168 * std::cos(6.0 * 3.141592653589793 * p);
					int idx = start + i;
					re[(size_t)i] = (idx >= 0 && idx < (int)y.size()) ? (double)y[(size_t)idx] * w : 0.0;
					im[(size_t)i] = 0.0;
				}
				for (int i = 1, j = 0; i < N; i++) {
					int bit = N >> 1;
					for (; j & bit; bit >>= 1)
						j ^= bit;
					j ^= bit;
					if (i < j) {
						std::swap(re[(size_t)i], re[(size_t)j]);
						std::swap(im[(size_t)i], im[(size_t)j]);
					}
				}
				for (int len = 2; len <= N; len <<= 1) {
					double ang = -2.0 * 3.141592653589793 / (double)len;
					double wr = std::cos(ang), wi = std::sin(ang);
					for (int i = 0; i < N; i += len) {
						double cr = 1, ci = 0;
						for (int k = 0; k < len / 2; k++) {
							int a = i + k, b = a + len / 2;
							double tr = cr * re[(size_t)b] - ci * im[(size_t)b];
							double ti = cr * im[(size_t)b] + ci * re[(size_t)b];
							re[(size_t)b] = re[(size_t)a] - tr;
							im[(size_t)b] = im[(size_t)a] - ti;
							re[(size_t)a] += tr;
							im[(size_t)a] += ti;
							double nr = cr * wr - ci * wi;
							ci = cr * wi + ci * wr;
							cr = nr;
						}
					}
				}
				mag.assign((size_t)(N / 2), 0.0);
				for (int i = 0; i < N / 2; i++)
					mag[(size_t)i] = std::sqrt(re[(size_t)i] * re[(size_t)i] + im[(size_t)i] * im[(size_t)i]);
			};
			auto logMag = [&](const std::vector<double>& mag, int N, std::vector<double>& grid) {
				const int perOct = 48;
				const double f0 = 80.0;
				const double f1 = 8000.0;
				int n = (int)(std::log(f1 / f0) / std::log(2.0) * perOct);
				grid.assign((size_t)n, 0.0);
				double binHz = (double)sr / (double)N;
				for (int i = 0; i < n; i++) {
					double f = f0 * std::pow(2.0, (double)i / (double)perOct);
					double b = f / binHz;
					int i0 = (int)b;
					double frac = b - i0;
					if (i0 < 1)
						i0 = 1;
					if (i0 >= (int)mag.size() - 1)
						i0 = (int)mag.size() - 2;
					double m = mag[(size_t)i0] * (1.0 - frac) + mag[(size_t)(i0 + 1)] * frac;
					grid[(size_t)i] = std::log(m + 1e-12);
				}
			};
			auto shiftSt = [&](const std::vector<float>& refY, const std::vector<float>& y) -> float {
				const int N = 4096;
				std::vector<double> magR((size_t)(N / 2), 0.0), magT((size_t)(N / 2), 0.0), one, logR, logT;
				for (int w = 0; w < 4; w++) {
					int start = 128 + w * (N / 2);
					magOf(refY, start, N, one);
					for (int i = 0; i < N / 2; i++)
						magR[(size_t)i] += one[(size_t)i];
					magOf(y, start, N, one);
					for (int i = 0; i < N / 2; i++)
						magT[(size_t)i] += one[(size_t)i];
				}
				logMag(magR, N, logR);
				logMag(magT, N, logT);
				int n = (int)logR.size();
				const int binsPerSt = 4;
				auto corrAt = [&](int s) -> double {
					double meanA = 0, meanB = 0;
					int used = 0;
					for (int i = 0; i < n; i++) {
						int j = i - s;
						if (j < 0 || j >= n)
							continue;
						meanA += logR[(size_t)j];
						meanB += logT[(size_t)i];
						used++;
					}
					if (used < 24)
						return -1e300;
					meanA /= (double)used;
					meanB /= (double)used;
					double c = 0, ar = 0, at = 0;
					for (int i = 0; i < n; i++) {
						int j = i - s;
						if (j < 0 || j >= n)
							continue;
						double da = logR[(size_t)j] - meanA;
						double db = logT[(size_t)i] - meanB;
						c += da * db;
						ar += da * da;
						at += db * db;
					}
					return c / std::sqrt(ar * at + 1e-18);
				};
				int bestS = 0;
				double best = -1e300;
				for (int s = -26 * binsPerSt; s <= 26 * binsPerSt; s++) {
					double corr = corrAt(s);
					if (corr > best) {
						best = corr;
						bestS = s;
					}
				}
				double prev = corrAt(bestS - 1);
				double nextc = corrAt(bestS + 1);
				double delta = 0;
				double den = prev - 2.0 * best + nextc;
				if (std::fabs(den) > 1e-12)
					delta = 0.5 * (prev - nextc) / den;
				if (delta > 0.5)
					delta = 0.5;
				if (delta < -0.5)
					delta = -0.5;
				return (float)((bestS + delta) / (double)binsPerSt);
			};
			const char* kindName[] = {"noise", "drum"};
			const float ntSt[] = {-12.f, -5.f, 7.f, 12.f};
			const float ntSpeed[] = {1.f, 0.82f};
			for (int kind = 0; kind < 2; kind++) {
				writeNoise(kind);
				for (int si = 0; si < 2; si++) {
					for (int mode = 0; mode < 2; mode++) {
						std::vector<float> refY;
						renderPitch(mode, 1, 0.f, ntSpeed[si], 60, false, refY);
						for (int pi = 0; pi < 4; pi++) {
							std::vector<float> y;
							renderPitch(mode, 1, ntSt[pi], ntSpeed[si], 60, false, y);
							float got = shiftSt(refY, y);
							float err = got - ntSt[pi];
							std::printf("nontonal %s mode %d engine 1 %+.0f st speed %.2f shift %+.2f st\n",
								kindName[kind], mode, ntSt[pi], ntSpeed[si], got);
							char msg[180];
							std::snprintf(msg, sizeof msg, "%s one-shot mode %d pitch %+.0f speed %.2f shifts within 0.25 st",
								kindName[kind], mode, ntSt[pi], ntSpeed[si]);
							fails += samplerFail(std::fabs(err) <= 0.25f, msg);
						}
					}
				}
			}
			writeNoise(0);
			const float allSt[] = {0.f, -12.f, 12.f, 7.f, 24.f};
			for (int mode = 0; mode < 4; mode++) {
				for (int engine = 0; engine < 4; engine++) {
					std::vector<float> refY;
					renderPitch(mode, engine, 0.f, 1.f, 60, false, refY);
					for (int pi = 0; pi < 5; pi++) {
						std::vector<float> y;
						renderPitch(mode, engine, allSt[pi], 1.f, 60, false, y);
						float got = shiftSt(refY, y);
						float tol = (engine == 3) ? 1.0f : 0.35f;
						std::printf("pitchgrid mode %d engine %d %+.0f st shift %+.2f st\n", mode, engine, allSt[pi], got);
						char msg[160];
						std::snprintf(msg, sizeof msg, "mode %d engine %d pitch %+.0f shifts the spectrum", mode, engine, allSt[pi]);
						fails += samplerFail(std::fabs(got - allSt[pi]) <= tol, msg);
					}
				}
			}
			writeNoise(0);
			std::vector<float> root60, root72, root48;
			renderPitch(2, 1, 0.f, 1.f, 60, true, root60);
			renderPitch(2, 1, 0.f, 1.f, 72, true, root72);
			renderPitch(2, 1, 0.f, 1.f, 48, true, root48);
			float up = shiftSt(root60, root48);
			float down = shiftSt(root60, root72);
			std::printf("root with V/Oct 0 V  root 48 shift %+.2f st  root 72 shift %+.2f st\n", up, down);
			fails += samplerFail(std::fabs(up - 12.f) <= 0.35f, "patched V/Oct: root 48 raises pitch by 12 st");
			fails += samplerFail(std::fabs(down + 12.f) <= 0.35f, "patched V/Oct: root 72 lowers pitch by 12 st");
			cr->params[XFXSamplerModule::PLAY_ROOT].setValue(60.f);
			cr->inputs[XFXSamplerModule::VOCT_INPUT].channels = 0;
		}
		}
		delete cr;
	}
	{
		XFXSamplerModule* envm = new XFXSamplerModule;
		const int n = 4800;
		for (int i = 0; i < n; i++) {
			float s = 0.8f * std::sin(2.f * 3.14159265f * 8000.f * (float)i / 48000.f);
			envm->store.write(0, i, s, s);
		}
		int cols = 128;
		float low = 1.f;
		float high = 0.f;
		for (int c = 16; c < cols; c++) {
			int f0 = c * n / cols;
			int f1 = (c + 1) * n / cols;
			float e = envm->store.envMax(0, f0, f1);
			if (e < low)
				low = e;
			if (e > high)
				high = e;
		}
		fails += samplerFail(low > 0.65f && (high - low) < 0.05f, "a high-frequency sine draws as a flat full envelope");
		delete envm;
	}
	{
		XFXSamplerModule* seam = new XFXSamplerModule;
		seam->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		seam->params[XFXSamplerModule::PLAY_SPEED].setValue(1.f);
		seam->params[XFXSamplerModule::PLAY_PITCH].setValue(0.f);
		seam->params[XFXSamplerModule::PLAY_START].setValue(0.f);
		seam->params[XFXSamplerModule::PLAY_LENGTH].setValue(1.f);
		seam->params[XFXSamplerModule::GRAIN_POSITION].setValue(0.f);
		seam->params[XFXSamplerModule::GRAIN_SPRAY].setValue(0.f);
		seam->params[XFXSamplerModule::GRAIN_SHAPE].setValue(1.f);
		seam->params[XFXSamplerModule::GRAIN_SIZE].setValue(0.2f);
		seam->params[XFXSamplerModule::GRAIN_DENSITY].setValue(0.7f);
		seam->params[XFXSamplerModule::GRAIN_SCAN].setValue(1.f);
		seam->params[XFXSamplerModule::GRAIN_DETUNE].setValue(0.f);
		seam->params[XFXSamplerModule::GRAIN_BLUR].setValue(0.f);
		seam->params[XFXSamplerModule::SAMPLE_VEL].setValue(0.f);
		seam->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
		const int seamN = 4500;
		for (int i = 0; i < seamN; i++) {
			float s = 0.5f * std::sin(2.f * 3.14159265f * 220.f * (float)i / 48000.f);
			seam->store.write(0, i, s, s);
		}
		const char* seamEng[] = {"OFF", "RESAMPLE", "STRETCH", "GRANULAR"};
		for (int eng = 0; eng < 4; eng++) {
			seam->resetTransport();
			for (int c = 0; c < kSamplerVoices; c++)
				seam->voices[c].reset();
			seam->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
			seam->params[XFXSamplerModule::PLAY_ENGINE].setValue((float)eng);
			seam->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
			float peak = 0.f;
			float normal = 0.f;
			float wrapStep = 0.f;
			float prev = 0.f;
			float prevHead = 1.f;
			int prevWrap = -1;
			int period = -1;
			const int win2 = 96;
			float ring[96];
			double ringAcc = 0.0;
			int ringFill = 0;
			double bodyE = 0.0;
			int bodyN = 0;
			float wrapCenter = 0.f;
			float bodyWin[48];
			int bodyWinN = 0;
			for (int i = 0; i < seamN * 3; i++) {
				seam->process(pargs);
				float y = seam->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
				float head = seam->playheadNorm.load(std::memory_order_acquire);
				peak = std::max(peak, std::fabs(y));
				if (i >= 800 && i < 2800) {
					bodyE += (double)y * y;
					bodyN++;
				}
				int slot = ringFill % win2;
				if (ringFill >= win2)
					ringAcc -= ring[slot];
				ring[slot] = y * y;
				ringAcc += ring[slot];
				ringFill++;
				if (ringFill >= win2 && i >= 400 && i < 2200 && ((i - 400) % 48) == 0 && bodyWinN < 48)
					bodyWin[bodyWinN++] = std::sqrt((float)(ringAcc / (double)win2));
				if (i == seamN + win2 / 2 && ringFill >= win2)
					wrapCenter = std::sqrt((float)(ringAcc / (double)win2));
				if (i > 0 && head < prevHead - 0.5f) {
					if (prevWrap >= 0 && period < 0)
						period = i - prevWrap;
					prevWrap = i;
				}
				prevHead = head;
				if (i > 0) {
					float d = std::fabs(y - prev);
					bool atWrap = (i > seamN - 500 && i < seamN + 500);
					if (atWrap) {
						if (d > wrapStep)
							wrapStep = d;
					}
					else if (i > 800 && i < seamN - 800 && d > normal)
						normal = d;
				}
				prev = y;
			}
			for (int a = 1; a < bodyWinN; a++) {
				float v = bodyWin[a];
				int b = a;
				while (b > 0 && bodyWin[b - 1] > v) {
					bodyWin[b] = bodyWin[b - 1];
					b--;
				}
				bodyWin[b] = v;
			}
			float med = bodyWinN > 0 ? bodyWin[bodyWinN / 2] : 0.f;
			float dipDb = med > 1e-4f && wrapCenter > 0.f ? 20.f * std::log10(wrapCenter / med) : 0.f;
			std::printf("loop seam %s normal %.3f wrap %.3f (%.2fx) peak %.3f period %d dip %.2f dB\n", seamEng[eng], normal, wrapStep, normal > 0.f ? wrapStep / normal : 0.f, peak, period, dipDb);
			char msg[140];
			std::snprintf(msg, sizeof msg, "%s loop wrap step stays within 1.1x the sine", seamEng[eng]);
			fails += samplerFail(normal > 0.f && wrapStep <= 1.12f * normal, msg);
			std::snprintf(msg, sizeof msg, "%s loop wrap does not exceed the source peak", seamEng[eng]);
			fails += samplerFail(peak <= 2.5f + 1e-3f, msg);
			if (eng < 3) {
				std::snprintf(msg, sizeof msg, "%s loop period equals the length", seamEng[eng]);
				fails += samplerFail(period == seamN, msg);
				fails += samplerFail(dipDb > -1.f, "in-loop crossfade dip stays under 1 dB");
			}
		}
		for (int i = 0; i < 8000; i++) {
			float s = 0.5f * std::sin(2.f * 3.14159265f * 220.f * (float)i / 48000.f);
			seam->store.write(0, i, s, s);
		}
		seam->params[XFXSamplerModule::PLAY_START].setValue(0.25f);
		seam->params[XFXSamplerModule::PLAY_LENGTH].setValue(1.f);
		int preLen = 8000 - (int)(0.25f * 8000.f);
		for (int eng = 0; eng < 3; eng++) {
			seam->resetTransport();
			for (int c = 0; c < kSamplerVoices; c++)
				seam->voices[c].reset();
			seam->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
			seam->params[XFXSamplerModule::PLAY_ENGINE].setValue((float)eng);
			seam->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
			float prevHead = 1.f;
			int prevWrap = -1;
			int period = -1;
			float peak = 0.f;
			for (int i = 0; i < preLen * 3; i++) {
				seam->process(pargs);
				float y = seam->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
				float head = seam->playheadNorm.load(std::memory_order_acquire);
				peak = std::max(peak, std::fabs(y));
				if (i > 0 && head < prevHead - 0.5f) {
					if (prevWrap >= 0 && period < 0)
						period = i - prevWrap;
					prevWrap = i;
				}
				prevHead = head;
			}
			std::printf("preroll %s period %d (window %d) peak %.3f\n", seamEng[eng], period, preLen, peak);
			char msg[120];
			std::snprintf(msg, sizeof msg, "%s pre-roll loop period equals the window", seamEng[eng]);
			fails += samplerFail(period == preLen, msg);
			fails += samplerFail(peak <= 2.5f + 1e-3f, "pre-roll loop stays within the source peak");
		}
		for (int i = 0; i < 48050; i++) {
			float s = 0.5f * std::sin(2.f * 3.14159265f * 220.f * (float)i / 48000.f);
			seam->store.write(0, i, s, s);
		}
		seam->params[XFXSamplerModule::PLAY_START].setValue(0.f);
		seam->params[XFXSamplerModule::PLAY_LENGTH].setValue(1.f);
		seam->resetTransport();
		for (int c = 0; c < kSamplerVoices; c++)
			seam->voices[c].reset();
		seam->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		seam->params[XFXSamplerModule::PLAY_ENGINE].setValue(0.f);
		seam->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
		{
			float prevHead = 1.f;
			int prevWrap = -1;
			int period = -1;
			double sum = 0.0;
			int cycles = 0;
			float prevY = 0.f;
			double prevT = -1.0;
			const int win2 = 96;
			float ring[96];
			double ringAcc = 0.0;
			int ringFill = 0;
			double bodyE = 0.0;
			int bodyN = 0;
			float wrapCenter = 0.f;
			float bodyWin[48];
			int bodyWinN = 0;
			float cutPeak = 0.f;
			float cutNormal = 0.f;
			float cutWrap = 0.f;
			float cutPrev = 0.f;
			for (int i = 0; i < 48050 * 3; i++) {
				seam->process(pargs);
				float y = seam->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
				cutPeak = std::max(cutPeak, std::fabs(y));
				if (i > 0) {
					float d = std::fabs(y - cutPrev);
					if (i > 800 && i < 4000 && d > cutNormal)
						cutNormal = d;
					if (i > 48050 - 400 && i < 48050 + 80 && d > cutWrap)
						cutWrap = d;
				}
				cutPrev = y;
				float head = seam->playheadNorm.load(std::memory_order_acquire);
				if (i >= 2000 && i < 6000) {
					bodyE += (double)y * y;
					bodyN++;
				}
				int slot = ringFill % win2;
				if (ringFill >= win2)
					ringAcc -= ring[slot];
				ring[slot] = y * y;
				ringAcc += ring[slot];
				ringFill++;
				if (ringFill >= win2 && i >= 2000 && i < 5000 && ((i - 2000) % 64) == 0 && bodyWinN < 48)
					bodyWin[bodyWinN++] = std::sqrt((float)(ringAcc / (double)win2));
				if (i == 48050 + win2 / 2 && ringFill >= win2)
					wrapCenter = std::sqrt((float)(ringAcc / (double)win2));
				if (i > 0 && head < prevHead - 0.5f) {
					if (prevWrap >= 0 && period < 0)
						period = i - prevWrap;
					prevWrap = i;
				}
				prevHead = head;
				if (i > 48050 + 2000 && i < 48050 * 2 - 2000 && prevY <= 0.f && y > 0.f) {
					float den = y - prevY;
					double t = (double)(i - 1) + (den != 0.f ? (double)(-prevY / den) : 0.0);
					if (prevT >= 0.0) {
						sum += t - prevT;
						cycles++;
					}
					prevT = t;
				}
				prevY = y;
			}
			float hz = cycles > 8 ? (float)(48000.0 / (sum / (double)cycles)) : 0.f;
			for (int a = 1; a < bodyWinN; a++) {
				float v = bodyWin[a];
				int b = a;
				while (b > 0 && bodyWin[b - 1] > v) {
					bodyWin[b] = bodyWin[b - 1];
					b--;
				}
				bodyWin[b] = v;
			}
			float med = bodyWinN > 0 ? bodyWin[bodyWinN / 2] : 0.f;
			float dipDb = med > 1e-4f && wrapCenter > 0.f ? 20.f * std::log10(wrapCenter / med) : 0.f;
			std::printf("OFF sine cut period %d (length 48050) %.2f Hz dip %.2f dB peak %.3f step %.3f/%.3f (%.2fx)\n", period, hz, dipDb, cutPeak, cutWrap, cutNormal, cutNormal > 0.f ? cutWrap / cutNormal : 0.f);
			fails += samplerFail(period == 48050, "OFF loop period equals the sine-cut length");
			fails += samplerFail(std::fabs(hz - 220.f) < 0.05f, "OFF loop on the sine cut stays at 220 Hz");
			fails += samplerFail(dipDb > -1.f, "sine-cut in-loop crossfade dip stays under 1 dB");
			fails += samplerFail(cutPeak <= 2.5f + 1e-3f, "sine-cut crossfade does not exceed the source peak");
			fails += samplerFail(cutNormal > 0.f && cutWrap <= 1.12f * cutNormal, "sine-cut wrap step stays within 1.1x");
		}
		seam->params[XFXSamplerModule::PLAY_START].setValue(0.f);
		seam->resetTransport();
		for (int c = 0; c < kSamplerVoices; c++)
			seam->voices[c].reset();
		seam->params[XFXSamplerModule::PLAY_MODE].setValue(0.f);
		seam->params[XFXSamplerModule::PLAY_ENGINE].setValue(0.f);
		seam->inputs[XFXSamplerModule::GATE_INPUT].channels = 1;
		seam->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
		float shotDiff = 0.f;
		for (int i = 0; i < 1500; i++) {
			seam->process(pargs);
			if (i >= 400) {
				float s = 0.5f * std::sin(2.f * 3.14159265f * 220.f * (float)i / 48000.f);
				float y = seam->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
				shotDiff = std::max(shotDiff, std::fabs(y - s * 5.f));
			}
		}
		std::printf("one-shot OFF diff %.3e\n", shotDiff);
		fails += samplerFail(shotDiff < 1e-4f, "OFF one-shot stays bit-identical");
		delete seam;
	}
	{
		XFXSamplerModule* burst = new XFXSamplerModule;
		burst->params[XFXSamplerModule::PLAY_ENGINE].setValue(3.f);
		burst->params[XFXSamplerModule::PLAY_MODE].setValue(0.f);
		burst->params[XFXSamplerModule::PLAY_SPEED].setValue(1.f);
		burst->params[XFXSamplerModule::PLAY_PITCH].setValue(0.f);
		burst->params[XFXSamplerModule::PLAY_START].setValue(0.f);
		burst->params[XFXSamplerModule::PLAY_LENGTH].setValue(1.f);
		burst->params[XFXSamplerModule::SAMPLE_VEL].setValue(0.f);
		burst->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
		burst->inputs[XFXSamplerModule::GATE_INPUT].channels = 1;
		const int bN = 4800;
		for (int i = 0; i < bN; i++) {
			float s = 0.5f * std::sin(2.f * 3.14159265f * 220.f * (float)i / 48000.f);
			burst->store.write(0, i, s, s);
		}
		auto noteRms = [&](int* oldGrains, double* firstPos) {
			burst->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(0.f, 0);
			burst->process(pargs);
			burst->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
			burst->process(pargs);
			int old = 0;
			double pos = -1.0;
			for (int g = 0; g < kSamplerGrains; g++) {
				if (burst->voices[0].grainLen[g] < 2)
					continue;
				if (burst->voices[0].grainAge[g] > 2)
					old++;
				if (pos < 0.0)
					pos = burst->voices[0].grainPos[g];
			}
			if (oldGrains)
				*oldGrains = old;
			if (firstPos)
				*firstPos = pos;
			double acc = 0.0;
			float y = burst->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
			acc += (double)y * y;
			for (int i = 1; i < 480; i++) {
				burst->process(pargs);
				y = burst->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
				acc += (double)y * y;
			}
			return (float)std::sqrt(acc / 480.0);
		};
		int old1 = 0;
		int old2 = 0;
		double pos1 = -1.0;
		double pos2 = -1.0;
		float first = noteRms(&old1, &pos1);
		for (int i = 0; i < bN + 2000; i++)
			burst->process(pargs);
		burst->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(0.f, 0);
		for (int i = 0; i < 2000; i++)
			burst->process(pargs);
		float second = noteRms(&old2, &pos2);
		std::printf("granular restart rms first %.3f second %.3f old %d/%d pos %.3f/%.3f\n", first, second, old1, old2, pos1 / (double)bN, pos2 / (double)bN);
		fails += samplerFail(old2 == 0, "granular restart clears the grain pool");
		fails += samplerFail(second < first * 1.25f + 0.05f, "granular restart does not burst");
		for (int i = 0; i < bN; i++) {
			float amp = i < bN / 5 ? 0.08f : 0.5f;
			float s = amp * std::sin(2.f * 3.14159265f * 220.f * (float)i / 48000.f);
			burst->store.write(0, i, s, s);
		}
		burst->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		burst->resetTransport();
		for (int c = 0; c < kSamplerVoices; c++)
			burst->voices[c].reset();
		burst->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		burst->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
		auto windowRms = [&](int n) {
			double acc = 0.0;
			for (int i = 0; i < n; i++) {
				burst->process(pargs);
				float y = burst->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
				acc += (double)y * y;
			}
			return (float)std::sqrt(acc / (double)n);
		};
		float open = windowRms(480);
		float prevHead = 1.f;
		int guard = 0;
		for (; guard < bN * 2; guard++) {
			burst->process(pargs);
			float head = burst->playheadNorm.load(std::memory_order_acquire);
			if (guard > 1000 && head < prevHead - 0.5f)
				break;
			prevHead = head;
		}
		int live = 0;
		int aged = 0;
		double agedPos = -1.0;
		for (int g = 0; g < kSamplerGrains; g++) {
			if (burst->voices[0].grainLen[g] < 2 || burst->voices[0].grainAge[g] >= burst->voices[0].grainLen[g])
				continue;
			live++;
			if (burst->voices[0].grainAge[g] > 480) {
				aged++;
				agedPos = burst->voices[0].grainPos[g] / (double)bN;
			}
		}
		float again = windowRms(480);
		std::printf("granular loop restart rms open %.3f again %.3f live %d aged %d agedPos %.3f\n", open, again, live, aged, agedPos);
		fails += samplerFail(again < open * 1.25f + 0.15f, "granular loop restart stays near the opening level");
		delete burst;
	}
	{
		XFXSamplerModule* drum = new XFXSamplerModule;
		drum->params[XFXSamplerModule::PLAY_ENGINE].setValue(3.f);
		drum->params[XFXSamplerModule::PLAY_MODE].setValue(0.f);
		drum->params[XFXSamplerModule::PLAY_SPEED].setValue(1.f);
		drum->params[XFXSamplerModule::PLAY_PITCH].setValue(0.f);
		drum->params[XFXSamplerModule::PLAY_START].setValue(0.f);
		drum->params[XFXSamplerModule::PLAY_LENGTH].setValue(1.f);
		drum->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
		drum->inputs[XFXSamplerModule::GATE_INPUT].channels = 1;
		const int dN = 24000;
		for (int i = 0; i < dN; i++) {
			float s = 0.11f * std::sin(2.f * 3.14159265f * 180.f * (float)i / 48000.f);
			int hit = i - dN * 3 / 10;
			if (hit >= 0 && hit < 1600)
				s += 0.55f * std::exp(-(float)hit / 220.f) * std::sin(2.f * 3.14159265f * 70.f * (float)hit / 48000.f);
			int tail = i - (dN - dN / 25);
			if (tail >= 0 && tail < 1400)
				s += 0.55f * std::exp(-(float)tail / 200.f) * std::sin(2.f * 3.14159265f * 90.f * (float)tail / 48000.f);
			if (s > 0.5f)
				s = 0.5f;
			if (s < -0.5f)
				s = -0.5f;
			drum->store.write(0, i, s, s);
		}
		auto drumNote = [&](int* oldGrains, double* pos) {
			drum->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(0.f, 0);
			drum->process(pargs);
			drum->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
			drum->process(pargs);
			int old = 0;
			double p = -1.0;
			int live = 0;
			for (int g = 0; g < kSamplerGrains; g++) {
				if (drum->voices[0].grainLen[g] < 2)
					continue;
				live++;
				if (drum->voices[0].grainAge[g] > 2)
					old++;
				if (p < 0.0)
					p = drum->voices[0].grainPos[g];
			}
			if (oldGrains)
				*oldGrains = old;
			if (pos)
				*pos = p;
			double acc = 0.0;
			float y = drum->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
			acc += (double)y * y;
			for (int i = 1; i < 480; i++) {
				drum->process(pargs);
				y = drum->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
				acc += (double)y * y;
			}
			std::printf("  grains live %d old %d pos %.3f\n", live, old, p / (double)dN);
			return (float)std::sqrt(acc / 480.0);
		};
		int oldA = 0;
		int oldB = 0;
		double posA = -1.0;
		double posB = -1.0;
		float first = drumNote(&oldA, &posA);
		for (int i = 0; i < dN + 4000; i++)
			drum->process(pargs);
		drum->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(0.f, 0);
		for (int i = 0; i < 2000; i++)
			drum->process(pargs);
		float second = drumNote(&oldB, &posB);
		std::printf("drum restart rms first %.3f second %.3f old %d/%d pos %.3f/%.3f detune %.3f spray %.3f\n", first, second, oldA, oldB, posA / (double)dN, posB / (double)dN, drum->params[XFXSamplerModule::GRAIN_DETUNE].getValue(), drum->params[XFXSamplerModule::GRAIN_SPRAY].getValue());
		fails += samplerFail(oldB == 0, "drum restart has no grains left from the previous note");
		fails += samplerFail(posB / (double)dN < 0.06, "drum restart reads the start, not the tail");
		fails += samplerFail(second < first * 1.15f + 0.02f, "drum restart stays within 1.15x at START 0");
		drum->params[XFXSamplerModule::PLAY_MODE].setValue(1.f);
		drum->params[XFXSamplerModule::SAMPLE_RELEASE].setValue(0.5f);
		drum->resetTransport();
		for (int c = 0; c < kSamplerVoices; c++)
			drum->voices[c].reset();
		drum->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(0.f, 0);
		drum->process(pargs);
		drum->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
		for (int i = 0; i < 8000; i++)
			drum->process(pargs);
		drum->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(0.f, 0);
		for (int i = 0; i < 400; i++)
			drum->process(pargs);
		float envNow = drum->voices[0].env;
		int stageNow = drum->voices[0].envStage;
		int oldMid = 0;
		double posMid = -1.0;
		float mid = drumNote(&oldMid, &posMid);
		std::printf("drum release restart rms %.3f (first %.3f) env %.3f stage %d old %d pos %.3f\n", mid, first, envNow, stageNow, oldMid, posMid / (double)dN);
		fails += samplerFail(stageNow == 3 && envNow > 0.05f, "retrigger happens during the release");
		fails += samplerFail(oldMid == 0, "release retrigger clears the grain pool");
		fails += samplerFail(posMid / (double)dN < 0.06, "release retrigger reads the start, not the tail");
		int tailVoices = 0;
		for (int c = 1; c < kSamplerVoices; c++) {
			if (drum->voices[c].envStage == 3 && drum->voices[c].env > 0.05f)
				tailVoices++;
		}
		fails += samplerFail(tailVoices >= 1, "release retrigger keeps the previous note's release");
		fails += samplerFail(mid < first * 2.5f + 0.02f, "release retrigger stays within 2.5x while the old note releases");
		delete drum;
	}
	{
		const int dN = 24000;
		for (int startCase = 0; startCase < 2; startCase++) {
			float startKnob = startCase == 0 ? 0.f : 0.25f;
			XFXSamplerModule* drum = new XFXSamplerModule;
			drum->params[XFXSamplerModule::PLAY_ENGINE].setValue(3.f);
			drum->params[XFXSamplerModule::PLAY_MODE].setValue(0.f);
			drum->params[XFXSamplerModule::PLAY_SPEED].setValue(1.f);
			drum->params[XFXSamplerModule::PLAY_PITCH].setValue(0.f);
			drum->params[XFXSamplerModule::PLAY_START].setValue(startKnob);
			drum->params[XFXSamplerModule::PLAY_LENGTH].setValue(1.f);
			drum->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
			drum->inputs[XFXSamplerModule::GATE_INPUT].channels = 1;
			int origin = (int)(startKnob * (float)dN);
			for (int i = 0; i < dN; i++) {
				float s = 0.04f * std::sin(2.f * 3.14159265f * 140.f * (float)i / 48000.f);
				int rel = i - origin;
				if (rel >= 0 && rel < 2000)
					s = 0.12f * std::sin(2.f * 3.14159265f * 180.f * (float)i / 48000.f);
				int hit = i - dN / 2;
				if (hit >= 0 && hit < 900)
					s += 0.55f * std::exp(-(float)hit / 160.f) * std::sin(2.f * 3.14159265f * 80.f * (float)hit / 48000.f);
				if (s > 0.5f) s = 0.5f;
				if (s < -0.5f) s = -0.5f;
				drum->store.write(0, i, s, s);
			}
			auto rms10 = [&]() {
				drum->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(0.f, 0);
				drum->process(pargs);
				drum->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
				double acc = 0.0;
				double pos = -1.0;
				for (int i = 0; i < 480; i++) {
					drum->process(pargs);
					float y = drum->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
					acc += (double)y * y;
					if (i == 0) {
						for (int g = 0; g < kSamplerGrains; g++) {
							if (drum->voices[0].grainLen[g] >= 2 && pos < 0.0)
								pos = drum->voices[0].grainPos[g];
						}
					}
				}
				return std::pair<float, double>((float)std::sqrt(acc / 480.0), pos);
			};
			auto first = rms10();
			for (int i = 0; i < 4000; i++)
				drum->process(pargs);
			drum->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(0.f, 0);
			drum->process(pargs);
			drum->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
			double midAcc = 0.0;
			double midPos = -1.0;
			for (int i = 0; i < 480; i++) {
				drum->process(pargs);
				float y = drum->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
				midAcc += (double)y * y;
				if (i == 0) {
					for (int g = 0; g < kSamplerGrains; g++) {
						if (drum->voices[0].grainLen[g] >= 2 && midPos < 0.0)
							midPos = drum->voices[0].grainPos[g];
					}
				}
			}
			float mid = (float)std::sqrt(midAcc / 480.0);
			for (int i = 0; i < dN; i++)
				drum->process(pargs);
			drum->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(0.f, 0);
			for (int i = 0; i < 3000; i++)
				drum->process(pargs);
			auto second = rms10();
			int win = dN - origin;
			if (win < 1) win = 1;
			std::printf("drum start %.0f%% first %.3f mid %.3f restart %.3f pos %.3f/%.3f/%.3f\n", startKnob * 100.f, first.first, mid, second.first, first.second / (double)win, midPos / (double)win, second.second / (double)win);
			fails += samplerFail(mid < first.first * 1.15f + 0.02f, "mid-note retrigger stays within 1.15x");
			fails += samplerFail(second.first < first.first * 1.15f + 0.02f, "restart after the note stays within 1.15x");
			fails += samplerFail(second.second / (double)win < 0.08, "restart spawn stays near START");
			delete drum;
		}
	}
	{
		XFXSamplerModule* chord = new XFXSamplerModule;
		chord->params[XFXSamplerModule::PLAY_ENGINE].setValue(3.f);
		chord->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		chord->params[XFXSamplerModule::PLAY_SPEED].setValue(1.f);
		chord->params[XFXSamplerModule::PLAY_PITCH].setValue(0.f);
		chord->params[XFXSamplerModule::PLAY_START].setValue(0.f);
		chord->params[XFXSamplerModule::PLAY_LENGTH].setValue(1.f);
		chord->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		chord->params[XFXSamplerModule::GRAIN_SPRAY].setValue(0.f);
		chord->params[XFXSamplerModule::GRAIN_SHAPE].setValue(1.f);
		chord->params[XFXSamplerModule::GRAIN_SIZE].setValue(0.15f);
		chord->params[XFXSamplerModule::GRAIN_DENSITY].setValue(0.35f);
		chord->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
		const int cN = 48050;
		float srcPeak = 0.f;
		for (int i = 0; i < cN; i++) {
			float t = (float)i / 48000.f;
			float s = std::sin(2.f * 3.14159265f * 220.f * t) + 0.8f * std::sin(2.f * 3.14159265f * 277.f * t) + 0.65f * std::sin(2.f * 3.14159265f * 330.f * t);
			if (std::fabs(s) > srcPeak)
				srcPeak = std::fabs(s);
		}
		float scale = 0.48f / srcPeak;
		for (int i = 0; i < cN; i++) {
			float t = (float)i / 48000.f;
			float s = scale * (std::sin(2.f * 3.14159265f * 220.f * t) + 0.8f * std::sin(2.f * 3.14159265f * 277.f * t) + 0.65f * std::sin(2.f * 3.14159265f * 330.f * t));
			chord->store.write(0, i, s, s);
		}
		srcPeak *= scale * 5.f;
		chord->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
		float peak = 0.f;
		for (int i = 0; i < cN * 2; i++) {
			chord->process(pargs);
			float y = std::fabs(chord->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0));
			if (y > peak)
				peak = y;
		}
		std::printf("granular chord peak %.3f source %.3f\n", peak, srcPeak);
		fails += samplerFail(peak > srcPeak * 0.97f && peak <= srcPeak + 1e-2f, "granular chord peak stays with the source");
		delete chord;
	}
	{
		auto windowHz = [&](XFXSamplerModule* m, int n) {
			double sum = 0.0;
			int cycles = 0;
			float prev = 0.f;
			double prevT = -1.0;
			for (int i = 0; i < n; i++) {
				m->process(pargs);
				float y = m->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
				if (i > 0 && prev <= 0.f && y > 0.f) {
					float den = y - prev;
					double t = (double)(i - 1) + (den != 0.f ? (double)(-prev / den) : 0.0);
					if (prevT >= 0.0) {
						sum += t - prevT;
						cycles++;
					}
					prevT = t;
				}
				prev = y;
			}
			return cycles > 4 ? (float)(48000.0 / (sum / (double)cycles)) : 0.f;
		};
		const int toneN = 48000;
		for (int pass = 0; pass < 2; pass++) {
			XFXSamplerModule* tone = new XFXSamplerModule;
			tone->params[XFXSamplerModule::PLAY_ENGINE].setValue(3.f);
			tone->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
			tone->params[XFXSamplerModule::PLAY_SPEED].setValue(1.f);
			tone->params[XFXSamplerModule::PLAY_PITCH].setValue(0.f);
			tone->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
			if (pass == 1) {
				tone->params[XFXSamplerModule::GRAIN_SPRAY].setValue(0.f);
				tone->params[XFXSamplerModule::GRAIN_DETUNE].setValue(0.f);
			}
			tone->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
			for (int i = 0; i < toneN; i++) {
				float a = 0.5f * std::sin(2.f * 3.14159265f * 220.f * (float)i / 48000.f);
				float b = 0.5f * std::sin(2.f * 3.14159265f * 660.f * (float)i / 48000.f);
				tone->store.write(0, i, a, a);
				tone->store.write(1, i, b, b);
			}
			tone->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
			for (int i = 0; i < 2000; i++)
				tone->process(pargs);
			float lo = 1e9f;
			float hi = 0.f;
			double acc = 0.0;
			int windows = 8;
			for (int w = 0; w < windows; w++) {
				float hz = windowHz(tone, 4800);
				if (hz < lo)
					lo = hz;
				if (hz > hi)
					hi = hz;
				acc += hz;
			}
			float mean = (float)(acc / (double)windows);
			std::printf("granular default tone pass %d before %.2f Hz windows %.2f..%.2f spray %.2f detune %.2f\n", pass, mean, lo, hi, tone->params[XFXSamplerModule::GRAIN_SPRAY].getValue(), tone->params[XFXSamplerModule::GRAIN_DETUNE].getValue());
			if (pass == 0)
				fails += samplerFail(tone->params[XFXSamplerModule::GRAIN_DETUNE].getValue() == 0.f, "granular detune defaults to 0");
			tone->params[XFXSamplerModule::FN_SWAP].setValue(1.f);
			for (int i = 0; i < toneN + 2000 && tone->store.active == 0; i++)
				tone->process(pargs);
			for (int i = 0; i < 8000; i++)
				tone->process(pargs);
			tone->params[XFXSamplerModule::FN_SWAP].setValue(1.f);
			for (int i = 0; i < toneN + 2000 && tone->store.active == 1; i++)
				tone->process(pargs);
			for (int i = 0; i < 2400; i++)
				tone->process(pargs);
			lo = 1e9f;
			hi = 0.f;
			acc = 0.0;
			windows = 5;
			for (int w = 0; w < windows; w++) {
				float hz = windowHz(tone, 4800);
				if (hz < lo)
					lo = hz;
				if (hz > hi)
					hi = hz;
				acc += hz;
			}
			float back = (float)(acc / (double)windows);
			std::printf("granular default tone pass %d after swap %.2f Hz windows %.2f..%.2f active %d\n", pass, back, lo, hi, tone->store.active);
			if (pass == 1) {
				fails += samplerFail(std::fabs(mean - 220.f) < 1.f && std::fabs(back - 220.f) < 1.f, "granular without spray stays on 220 Hz");
			}
			delete tone;
		}
	}
	{
		XFXSamplerModule* gr = new XFXSamplerModule;
		gr->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		gr->params[XFXSamplerModule::PLAY_SPEED].setValue(1.f);
		gr->params[XFXSamplerModule::PLAY_PITCH].setValue(0.f);
		gr->params[XFXSamplerModule::PLAY_LENGTH].setValue(1.f);
		gr->params[XFXSamplerModule::PLAY_ENGINE].setValue(3.f);
		gr->params[XFXSamplerModule::PLAY_MODE].setValue(0.f);
		gr->params[XFXSamplerModule::GRAIN_POSITION].setValue(0.f);
		gr->params[XFXSamplerModule::GRAIN_SHAPE].setValue(1.f);
		gr->params[XFXSamplerModule::GRAIN_SCAN].setValue(1.f);
		gr->params[XFXSamplerModule::GRAIN_DETUNE].setValue(0.f);
		gr->params[XFXSamplerModule::GRAIN_BLUR].setValue(0.f);
		gr->params[XFXSamplerModule::SAMPLE_VEL].setValue(0.f);
		gr->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
		gr->inputs[XFXSamplerModule::GATE_INPUT].channels = 1;
		const int gN = 4800;
		for (int i = 0; i < gN; i++) {
			float s = 0.5f * std::sin(2.f * 3.14159265f * 220.f * (float)i / 48000.f);
			gr->store.write(0, i, s, s);
			gr->store.write(1, i, s, s);
		}
		const float sprays[] = {0.f, 0.1f};
		const float starts[] = {0.f, 0.25f};
		for (float spray : sprays) {
			for (float start : starts) {
				gr->params[XFXSamplerModule::GRAIN_SPRAY].setValue(spray);
				gr->params[XFXSamplerModule::PLAY_START].setValue(start);
				for (int pass = 0; pass < 2; pass++) {
					if (pass == 0) {
						gr->resetTransport();
						for (int c = 0; c < kSamplerVoices; c++)
							gr->voices[c].reset();
						gr->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(0.f, 0);
						gr->process(pargs);
						gr->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
					}
					else {
						for (int i = 0; i < 800; i++)
							gr->process(pargs);
						gr->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(0.f, 0);
						gr->process(pargs);
						gr->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
					}
					gr->process(pargs);
					float head = gr->playheadNorm.load(std::memory_order_acquire);
					std::printf("granular restart spray %.2f start %.2f pass %d head %.3f\n", spray, start, pass, head);
					char msg[140];
					std::snprintf(msg, sizeof msg, "granular scan restarts at START %.0f%% spray %.0f%%", start * 100.f, spray * 50.f);
					fails += samplerFail(std::fabs(head - start) < 0.02f, msg);
				}
			}
		}
		gr->params[XFXSamplerModule::GRAIN_SPRAY].setValue(0.f);
		gr->params[XFXSamplerModule::PLAY_START].setValue(0.f);
		gr->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		gr->resetTransport();
		for (int c = 0; c < kSamplerVoices; c++)
			gr->voices[c].reset();
		gr->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
		for (int i = 0; i < 2000; i++)
			gr->process(pargs);
		gr->params[XFXSamplerModule::FN_SWAP].setValue(1.f);
		for (int i = 0; i < gN + 2000; i++)
			gr->process(pargs);
		gr->params[XFXSamplerModule::FN_SWAP].setValue(0.f);
		for (int i = 0; i < 1000; i++)
			gr->process(pargs);
		double sum = 0.0;
		int cycles = 0;
		float prevY = 0.f;
		double prevT = -1.0;
		for (int i = 0; i < 8000; i++) {
			gr->process(pargs);
			float y = gr->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
			if (i > 0 && prevY <= 0.f && y > 0.f) {
				float den = y - prevY;
				double t = (double)(i - 1) + (den != 0.f ? (double)(-prevY / den) : 0.0);
				if (prevT >= 0.0) {
					sum += t - prevT;
					cycles++;
				}
				prevT = t;
			}
			prevY = y;
		}
		float swapHz = cycles > 4 ? (float)(48000.0 / (sum / (double)cycles)) : 0.f;
		float swapCents = (float)(1200.0 * std::log(std::max(swapHz, 1.f) / 220.f) / std::log(2.0));
		std::printf("granular just after swap %.2f Hz (%+.2f cents)\n", swapHz, swapCents);
		for (int i = 0; i < 4800; i++)
			gr->process(pargs);
		sum = 0.0;
		cycles = 0;
		prevY = 0.f;
		prevT = -1.0;
		for (int i = 0; i < 24000; i++) {
			gr->process(pargs);
			float y = gr->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
			if (i > 0 && prevY <= 0.f && y > 0.f) {
				float den = y - prevY;
				double t = (double)(i - 1) + (den != 0.f ? (double)(-prevY / den) : 0.0);
				if (prevT >= 0.0) {
					sum += t - prevT;
					cycles++;
				}
				prevT = t;
			}
			prevY = y;
		}
		float lateHz = cycles > 8 ? (float)(48000.0 / (sum / (double)cycles)) : 0.f;
		float lateCents = (float)(1200.0 * std::log(std::max(lateHz, 1.f) / 220.f) / std::log(2.0));
		std::printf("granular 0.5 s after swap %.2f Hz (%+.2f cents, %d cycles)\n", lateHz, lateCents, cycles);
		fails += samplerFail(std::fabs(lateCents) <= 5.f, "granular pitch after SWAP stays on the source");
		delete gr;
	}
	{
		auto hzOf = [&](XFXSamplerModule* mod, int ch, int n) {
			double sum = 0.0;
			int cycles = 0;
			float prev = 0.f;
			double prevT = -1.0;
			for (int i = 0; i < n; i++) {
				mod->process(pargs);
				float y = mod->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(ch);
				if (i > 0 && prev <= 0.f && y > 0.f) {
					float den = y - prev;
					double t = (double)(i - 1) + (den != 0.f ? (double)(-prev / den) : 0.0);
					if (prevT >= 0.0) {
						sum += t - prevT;
						cycles++;
					}
					prevT = t;
				}
				prev = y;
			}
			return cycles > 2 ? (float)(48000.0 / (sum / (double)cycles)) : 0.f;
		};
		auto prep = [&](XFXSamplerModule* mod, int mode, int engine, float speed, float semis) {
			mod->params[XFXSamplerModule::PLAY_MODE].setValue((float)mode);
			mod->params[XFXSamplerModule::PLAY_ENGINE].setValue((float)engine);
			mod->params[XFXSamplerModule::PLAY_SPEED].setValue(speed);
			mod->params[XFXSamplerModule::PLAY_PITCH].setValue(semis);
			mod->params[XFXSamplerModule::PLAY_START].setValue(0.f);
			mod->params[XFXSamplerModule::PLAY_LENGTH].setValue(1.f);
			mod->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
			mod->params[XFXSamplerModule::GRAIN_SPRAY].setValue(0.f);
			mod->params[XFXSamplerModule::GRAIN_DETUNE].setValue(0.f);
			mod->params[XFXSamplerModule::GRAIN_SCAN].setValue(1.f);
			mod->params[XFXSamplerModule::GRAIN_SHAPE].setValue(1.f);
			mod->params[XFXSamplerModule::GRAIN_BLUR].setValue(0.f);
			mod->params[XFXSamplerModule::SAMPLE_ATTACK].setValue(0.f);
			mod->params[XFXSamplerModule::SAMPLE_RELEASE].setValue(0.f);
			mod->params[XFXSamplerModule::FN_PLAY].setValue(mode == 2 ? 1.f : 0.f);
			mod->resetTransport();
			for (int c = 0; c < kSamplerVoices; c++)
				mod->voices[c].reset();
		};
		const int toneN = 48000;
		auto fill440 = [&](XFXSamplerModule* mod) {
			for (int i = 0; i < toneN; i++) {
				float s = 0.5f * std::sin(2.f * 3.14159265f * 440.f * (float)i / 48000.f);
				mod->store.write(0, i, s, s);
			}
		};
		const char* engName[] = {"OFF", "RESAMPLE", "STRETCH", "GRANULAR"};
		std::printf("unpatched V/Oct, speed 1\n");
		for (int mode = 0; mode <= 2; mode += 2) {
			for (int engine = 0; engine < 4; engine++) {
				XFXSamplerModule* mod = new XFXSamplerModule;
				fill440(mod);
				prep(mod, mode, engine, 1.f, 0.f);
				mod->inputs[XFXSamplerModule::GATE_INPUT].channels = 1;
				mod->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
				for (int i = 0; i < 1000; i++)
					mod->process(pargs);
				float hz = hzOf(mod, 0, 4000);
				std::printf("  mode %d %s %.2f Hz\n", mode, engName[engine], hz);
				char msg[80];
				std::snprintf(msg, sizeof msg, "%s unpatched plays 440 Hz", engName[engine]);
				fails += samplerFail(std::fabs(hz - 440.f) / 440.f < 0.005f, msg);
				delete mod;
			}
		}
		std::printf("Andrew speed 0.8202, V/Oct unpatched\n");
		for (int engine = 0; engine < 2; engine++) {
			XFXSamplerModule* mod = new XFXSamplerModule;
			fill440(mod);
			prep(mod, 3, engine, 0.8202f, 0.f);
			mod->inputs[XFXSamplerModule::GATE_INPUT].channels = 3;
			for (int c = 0; c < 3; c++)
				mod->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, c);
			for (int i = 0; i < 1500; i++)
				mod->process(pargs);
			float hz = hzOf(mod, 0, 4000);
			float expect = engine == 0 ? 440.f * 0.8202f : 440.f;
			std::printf("  %s %.2f Hz\n", engName[engine], hz);
			char msg[96];
			std::snprintf(msg, sizeof msg, "%s at speed 0.82", engName[engine]);
			fails += samplerFail(std::fabs(hz - expect) / expect < 0.005f, msg);
			delete mod;
		}
		const float volts[] = {0.f, 1.f, -1.f};
		const float expectV[] = {440.f, 880.f, 220.f};
		for (int vi = 0; vi < 3; vi++) {
			for (int engine = 0; engine < 2; engine++) {
				XFXSamplerModule* mod = new XFXSamplerModule;
				fill440(mod);
				prep(mod, 2, engine, 1.f, 0.f);
				mod->inputs[XFXSamplerModule::VOCT_INPUT].channels = 1;
				mod->inputs[XFXSamplerModule::VOCT_INPUT].setVoltage(volts[vi], 0);
				mod->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
				for (int i = 0; i < 1000; i++)
					mod->process(pargs);
				float hz = hzOf(mod, 0, 3000);
				std::printf("  V/Oct %+.0f %s %.2f Hz\n", volts[vi], engName[engine], hz);
				char msg[80];
				std::snprintf(msg, sizeof msg, "%s at %+.0f V", engName[engine], volts[vi]);
				fails += samplerFail(std::fabs(hz - expectV[vi]) / expectV[vi] < 0.005f, msg);
				delete mod;
			}
		}
		{
			XFXSamplerModule* mod = new XFXSamplerModule;
			fill440(mod);
			prep(mod, 3, 0, 1.f, 0.f);
			mod->inputs[XFXSamplerModule::GATE_INPUT].channels = 3;
			mod->inputs[XFXSamplerModule::VOCT_INPUT].channels = 1;
			mod->inputs[XFXSamplerModule::VOCT_INPUT].setVoltage(1.f, 0);
			for (int c = 0; c < 3; c++)
				mod->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, c);
			for (int i = 0; i < 800; i++)
				mod->process(pargs);
			float h0 = hzOf(mod, 0, 2000);
			float h2 = hzOf(mod, 2, 2000);
			std::printf("  short V/Oct cable ch0 %.2f ch2 %.2f\n", h0, h2);
			fails += samplerFail(std::fabs(h0 - 880.f) / 880.f < 0.01f && std::fabs(h2 - 880.f) / 880.f < 0.01f, "a short V/Oct cable falls back to channel 0");
			delete mod;
		}
		{
			const int N = 96000;
			XFXSamplerModule* mod = new XFXSamplerModule;
			for (int i = 0; i < N; i++)
				mod->store.write(0, i, i == 24000 ? 0.8f : 0.02f, 0.02f);
			mod->params[XFXSamplerModule::PLAY_MODE].setValue(0.f);
			mod->params[XFXSamplerModule::PLAY_ENGINE].setValue(0.f);
			mod->params[XFXSamplerModule::PLAY_START].setValue(0.25f);
			mod->params[XFXSamplerModule::PLAY_LENGTH].setValue(1.f);
			mod->params[XFXSamplerModule::PLAY_SPEED].setValue(1.f);
			mod->inputs[XFXSamplerModule::GATE_INPUT].channels = 1;
			mod->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(0.f, 0);
			mod->process(pargs);
			mod->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
			mod->process(pargs);
			float head = mod->playheadNorm.load(std::memory_order_acquire);
			float sample = head * (float)N;
			std::printf("one-shot START 25%% head %.4f sample %.1f\n", head, sample);
			fails += samplerFail(std::fabs(sample - 24000.f) < 2.f, "one-shot START 25% begins at sample 24000");
			delete mod;
		}
		{
			int n441 = 44100;
			std::vector<float> wav((size_t)n441 * 2);
			for (int i = 0; i < n441; i++) {
				float s = 0.4f * std::sin(2.f * 3.14159265f * 440.f * (float)i / 44100.f);
				wav[(size_t)i * 2] = s;
				wav[(size_t)i * 2 + 1] = s;
			}
			fails += samplerFail(samplerWavWriteFile(wav.data(), n441, 2, 44100, "/tmp/xfx-sampler-440-44100.wav"), "write a 44.1 kHz sine");
			for (int engine = 0; engine < 2; engine++) {
				XFXSamplerModule* mod = new XFXSamplerModule;
				fails += samplerFail(samplerStoreLoadWav(mod->store, 0, "/tmp/xfx-sampler-440-44100.wav", 48000), "load 44.1 kHz at 48 kHz");
				prep(mod, 2, engine, 1.f, 0.f);
				for (int i = 0; i < 1000; i++)
					mod->process(pargs);
				float hz = hzOf(mod, 0, 4000);
				std::printf("  44.1k file %s %.2f Hz length %d\n", engName[engine], hz, mod->store.length(0));
				char msg[80];
				std::snprintf(msg, sizeof msg, "%s plays a 44.1 kHz file at 440 Hz", engName[engine]);
				fails += samplerFail(std::fabs(hz - 440.f) / 440.f < 0.005f, msg);
				delete mod;
			}
		}
		auto thdOf = [&](XFXSamplerModule* mod, int ch, int n, float expectHz) {
			std::vector<float> y(n);
			for (int i = 0; i < n; i++) {
				mod->process(pargs);
				y[i] = mod->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(ch);
			}
			double w = 2.0 * 3.141592653589793 * (double)expectHz / 48000.0;
			double tot = 0.0, as = 0.0, ac = 0.0;
			for (int i = 0; i < n; i++) {
				tot += (double)y[i] * y[i];
				as += (double)y[i] * std::sin(w * i);
				ac += (double)y[i] * std::cos(w * i);
			}
			double fund = (as * as + ac * ac) * 2.0 / ((double)n * (double)n);
			double noise = tot / (double)n - fund;
			if (noise < 0.0)
				noise = 0.0;
			return fund > 1e-12 ? (float)std::sqrt(noise / fund) : 1.f;
		};
		const float semis[] = {0.f, 1.f, -12.f, 12.f};
		const float ratioHz[] = {440.f, 440.f * std::pow(2.f, 1.f / 12.f), 220.f, 880.f};
		std::printf("RESAMPLE residual / THD vs OFF\n");
		for (int si = 0; si < 4; si++) {
			for (int poly = 0; poly < 2; poly++) {
				int voices = poly ? 3 : 1;
				XFXSamplerModule* off = new XFXSamplerModule;
				XFXSamplerModule* rs = new XFXSamplerModule;
				fill440(off);
				fill440(rs);
				prep(off, 2, 0, 1.f, semis[si]);
				prep(rs, 2, 1, 1.f, semis[si]);
				off->inputs[XFXSamplerModule::GATE_INPUT].channels = voices;
				rs->inputs[XFXSamplerModule::GATE_INPUT].channels = voices;
				for (int c = 0; c < voices; c++) {
					off->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, c);
					rs->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, c);
				}
				for (int i = 0; i < 1200; i++) {
					off->process(pargs);
					rs->process(pargs);
				}
				float thdOff = 0.f, thdRs = 0.f;
				double diffE = 0.0, refE = 0.0;
				const int nCmp = 4096;
				for (int i = 0; i < nCmp; i++) {
					off->process(pargs);
					rs->process(pargs);
					float a = off->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
					float b = rs->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
					diffE += (double)(a - b) * (a - b);
					refE += (double)a * a;
				}
				// A second pass would walk the playheads. THD uses a fresh pair.
				delete off;
				delete rs;
				off = new XFXSamplerModule;
				rs = new XFXSamplerModule;
				fill440(off);
				fill440(rs);
				prep(off, 2, 0, 1.f, semis[si]);
				prep(rs, 2, 1, 1.f, semis[si]);
				off->inputs[XFXSamplerModule::GATE_INPUT].channels = voices;
				rs->inputs[XFXSamplerModule::GATE_INPUT].channels = voices;
				for (int c = 0; c < voices; c++) {
					off->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, c);
					rs->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, c);
				}
				for (int i = 0; i < 2048; i++) {
					off->process(pargs);
					rs->process(pargs);
				}
				thdOff = thdOf(off, 0, 4096, ratioHz[si]);
				thdRs = thdOf(rs, 0, 4096, ratioHz[si]);
				float rel = refE > 1e-12 ? (float)std::sqrt(diffE / refE) : 1.f;
				std::printf("  semis %+.0f voices %d residual %.4f THD off %.4f resample %.4f\n", semis[si], voices, rel, thdOff, thdRs);
				if (si == 0)
					fails += samplerFail(rel < 0.02f, "RESAMPLE at ratio 1 matches OFF");
				fails += samplerFail(thdRs < thdOff * 1.5f + 0.02f, "RESAMPLE sine THD stays with the clean read");
				delete off;
				delete rs;
			}
		}
		{
			XFXSamplerModule* rec = new XFXSamplerModule;
			rec->sampleRateHeld = 48000;
			for (int i = 0; i < 32; i++) {
				float s = 0.2f * std::sin(2.f * 3.14159265f * (float)i / 8.f);
				rec->store.write(0, i, s, -s);
			}
			for (int i = 0; i < 16; i++)
				rec->store.write(1, i, 0.1f * (float)i, 0.05f);
			json_t* saved = rec->dataToJson();
			XFXSamplerModule* restored = new XFXSamplerModule;
			restored->dataFromJson(saved);
			json_decref(saved);
			for (int i = 0; i < 4; i++)
				restored->process(pargs);
			float maxErr = 0.f;
			for (int i = 0; i < 32; i++) {
				float l = 0.f, r = 0.f;
				float e = 0.2f * std::sin(2.f * 3.14159265f * (float)i / 8.f);
				restored->store.read(0, i, l, r);
				maxErr = std::max(maxErr, std::fabs(l - e));
				maxErr = std::max(maxErr, std::fabs(r + e));
			}
			float b0 = 0.f, b1 = 0.f;
			restored->store.read(1, 10, b0, b1);
			std::printf("buffer json roundtrip len %d/%d err %.6f b %.4f\n", restored->store.length(0), restored->store.length(1), maxErr, b0);
			fails += samplerFail(restored->store.length(0) == 32 && restored->store.length(1) == 16, "json restores both buffer lengths");
			fails += samplerFail(maxErr < 2e-4f && std::fabs(b0 - 1.f) < 2e-3f, "json restores recorded samples");
			json_t* missing = json_object();
			json_object_set_new(missing, "version", json_integer(2));
			json_t* arr = json_array();
			json_t* one = json_object();
			json_object_set_new(one, "frames", json_integer(0));
			json_object_set_new(one, "path", json_string("/tmp/xfx-sampler-missing.wav"));
			json_array_append_new(arr, one);
			json_object_set_new(missing, "audio", arr);
			XFXSamplerModule* gone = new XFXSamplerModule;
			gone->dataFromJson(missing);
			json_decref(missing);
			fails += samplerFail(gone->store.length(0) == 0, "a missing file leaves the buffer empty");
			delete gone;
			delete restored;
			delete rec;
		}
	}
	{
		XFXSamplerModule* plain = new XFXSamplerModule;
		plain->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		plain->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		plain->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
		plain->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
		const int nPlain = 4000;
		for (int i = 0; i < nPlain; i++)
			plain->store.write(0, i, 0.02f * (float)((i % 23) - 11), 0.01f);
		XFXSamplerModule* armed = new XFXSamplerModule;
		armed->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		armed->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		armed->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
		armed->fitLength.store(-1);
		armed->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
		for (int i = 0; i < nPlain; i++)
			armed->store.write(0, i, 0.02f * (float)((i % 23) - 11), 0.01f);
		bool same = true;
		float heard = 0.f;
		float expect = 0.f;
		for (int i = 0; i < 800; i++) {
			plain->process(pargs);
			armed->process(pargs);
			float a = plain->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
			float b = armed->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
			if (a != b)
				same = false;
			if (i == 500) {
				heard = a;
				float sl = 0.f, sr = 0.f;
				plain->store.read(0, 500, sl, sr);
				expect = sl * 5.f;
			}
		}
		fails += samplerFail(same, "unpatched SYNC matches playback with fit armed");
		fails += samplerFail(std::fabs(heard - expect) < 1e-5f, "unpatched SYNC is the 1x tape read");
		fails += samplerFail(plain->nearestFitBeats(2.0) == 2 && plain->nearestFitBeats(3.0) == 4 && plain->nearestFitBeats(2.2) == 2, "auto picks the nearest power of two");
		plain->fitLength.store(-1);
		fails += samplerFail(plain->resolvedBeats(0, 48000, 24000.0) == 2, "auto resolves two beats at 120 BPM");
		fails += samplerFail(plain->resolvedBeats(0, 72000, 24000.0) == 4, "auto resolves three beats toward four");
		plain->fitLength.store(4);
		plain->beatLen[0].store(8);
		fails += samplerFail(plain->resolvedBeats(0, 48000, 24000.0) == 4, "fit length sets the beats of the start-to-end region");
		plain->fitLength.store(0);
		fails += samplerFail(plain->resolvedBeats(0, 48000, 24000.0) == 0, "fit length off ignores a stored beat count");
		delete armed;
		delete plain;
	}
	{
		Module::ProcessArgs args;
		args.sampleRate = 48000.f;
		args.sampleTime = 1.f / 48000.f;
		const int spacing = 24000;
		XFXSamplerModule* rec = new XFXSamplerModule;
		rec->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		rec->params[XFXSamplerModule::LOOP_QUANTIZE].setValue(1.f);
		rec->inputs[XFXSamplerModule::SYNC_INPUT].channels = 1;
		rec->inputs[XFXSamplerModule::IN_L_INPUT].channels = 1;
		for (int i = 0; i < spacing * 4; i++) {
			rec->inputs[XFXSamplerModule::SYNC_INPUT].setVoltage((i % spacing) == 0 ? 5.f : 0.f, 0);
			rec->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(0.4f, 0);
			rec->process(args);
		}
		rec->params[XFXSamplerModule::FN_REC].setValue(1.f);
		for (int i = spacing * 4; i < spacing * 8; i++) {
			rec->inputs[XFXSamplerModule::SYNC_INPUT].setVoltage((i % spacing) == 0 ? 5.f : 0.f, 0);
			rec->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(0.4f, 0);
			if (i == spacing * 6)
				rec->params[XFXSamplerModule::FN_REC].setValue(0.f);
			rec->process(args);
		}
		int recBeats = rec->beatLen[0].load();
		int recN = rec->store.length(0);
		fails += samplerFail(recBeats == 2 && recN == spacing * 2, "a synced take stores two beats");
		rec->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
		rec->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		rec->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
		double phase0 = -1.0;
		for (int i = spacing * 8; i < spacing * 10; i++) {
			rec->inputs[XFXSamplerModule::SYNC_INPUT].setVoltage((i % spacing) == 0 ? 5.f : 0.f, 0);
			rec->process(args);
			if (phase0 < 0.0 && i == spacing * 8)
				phase0 = rec->voices[0].phase;
		}
		double advanced = rec->voices[0].phase - phase0;
		if (advanced < 0.0)
			advanced += (double)recN;
		fails += samplerFail(std::fabs(advanced - (double)recN) < 2.0, "at 120 BPM a 2-beat loop plays 1.0x");
		delete rec;

		const int fast = 20571;
		XFXSamplerModule* fit = new XFXSamplerModule;
		fit->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		fit->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		fit->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
		fit->inputs[XFXSamplerModule::SYNC_INPUT].channels = 1;
		for (int i = 0; i < spacing; i++)
			fit->store.write(0, i, 0.2f, -0.1f);
		fit->store.write(0, spacing, 0.2f, -0.1f);
		for (int i = spacing; i < spacing * 2; i++)
			fit->store.write(0, i, 0.2f, -0.1f);
		fit->fitLength.store(2);
		fit->beatLen[0].store(2);
		for (int i = 0; i < fast * 4; i++) {
			fit->inputs[XFXSamplerModule::SYNC_INPUT].setVoltage((i % fast) == 0 ? 5.f : 0.f, 0);
			fit->process(args);
		}
		fit->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
		double startPhase = -1.0;
		double prevPhase = -1.0;
		int wraps = 0;
		const int run = fast * 64;
		const int loopLen = spacing * 2;
		for (int i = fast * 4; i < fast * 4 + run; i++) {
			fit->inputs[XFXSamplerModule::SYNC_INPUT].setVoltage((i % fast) == 0 ? 5.f : 0.f, 0);
			fit->process(args);
			double phase = fit->voices[0].phase;
			if (startPhase < 0.0 && i == fast * 4)
				startPhase = phase;
			if (prevPhase >= 0.0 && phase < prevPhase - 1000.0)
				wraps++;
			prevPhase = phase;
		}
		double travel = (double)wraps * (double)loopLen + (fit->voices[0].phase - startPhase);
		double errSamples = travel - 32.0 * (double)loopLen;
		double rate = (double)loopLen / (2.0 * (double)fast);
		double errMs = std::fabs(errSamples / rate) / 48.0;
		std::printf("tempo fit rate %.6f vs %.6f drift %.4f ms\n", rate, 140.0 / 120.0, errMs);
		fails += samplerFail(std::fabs(rate - 140.0 / 120.0) < 1e-3, "at 140 BPM the loop plays 140/120");
		fails += samplerFail(errMs < 1.0, "the fitted loop stays within 1 ms over 64 beats");

		fit->params[XFXSamplerModule::PLAY_MODE].setValue(0.f);
		fit->params[XFXSamplerModule::FN_PLAY].setValue(0.f);
		fit->inputs[XFXSamplerModule::GATE_INPUT].channels = 1;
		fit->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(0.f, 0);
		fit->process(args);
		fit->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(5.f, 0);
		double shot0 = -1.0;
		for (int i = 0; i < 2000; i++) {
			fit->process(args);
			if (shot0 < 0.0 && i == 0)
				shot0 = fit->voices[0].phase;
		}
		double shot = fit->voices[0].phase - shot0;
		if (shot < 0.0)
			shot += (double)fit->store.length(0);
		fails += samplerFail(std::fabs(shot - 2000.0) < 5.0, "one-shot notes stay at plain pitch");
		delete fit;

		XFXSamplerModule* tone = new XFXSamplerModule;
		tone->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		tone->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		tone->params[XFXSamplerModule::PLAY_ENGINE].setValue(0.f);
		tone->fitMode.store(1);
		tone->fitLength.store(2);
		tone->beatLen[0].store(2);
		tone->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
		tone->inputs[XFXSamplerModule::SYNC_INPUT].channels = 1;
		for (int i = 0; i < spacing * 2; i++) {
			float s = 0.4f * std::sin(2.f * 3.14159265f * 220.f * (float)i / 48000.f);
			tone->store.write(0, i, s, s);
		}
		for (int i = 0; i < fast * 4; i++) {
			tone->inputs[XFXSamplerModule::SYNC_INPUT].setVoltage((i % fast) == 0 ? 5.f : 0.f, 0);
			tone->process(args);
		}
		tone->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
		float prev = 0.f;
		int crosses = 0;
		int counted = 0;
		for (int i = 0; i < fast * 8; i++) {
			tone->inputs[XFXSamplerModule::SYNC_INPUT].setVoltage(0.f, 0);
			tone->process(args);
			float v = tone->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
			if (i > 6000) {
				if (prev <= 0.f && v > 0.f)
					crosses++;
				counted++;
			}
			prev = v;
		}
		float hz = counted > 0 ? (float)crosses * 48000.f / (float)counted : 0.f;
		float cents = 1200.f * std::log(hz / 220.f) / std::log(2.f);
		std::printf("keep pitch %.2f Hz (%+.2f cents)\n", hz, cents);
		fails += samplerFail(std::fabs(cents) < 5.f, "keep pitch stays within 5 cents");
		delete tone;

		XFXSamplerModule* saved = new XFXSamplerModule;
		for (int i = 0; i < 32; i++)
			saved->store.write(0, i, 0.05f * (float)i, -0.02f * (float)i);
		saved->store.write(1, 0, 0.3f, -0.3f);
		saved->beatLen[0].store(4);
		saved->beatLen[1].store(16);
		saved->fitLength.store(8);
		saved->fitMode.store(1);
		saved->params[XFXSamplerModule::FN_REV].setValue(1.f);
		json_t* data = saved->dataToJson();
		XFXSamplerModule* back = new XFXSamplerModule;
		back->fitLength.store(-1);
		back->fitMode.store(0);
		back->beatLen[0].store(1);
		back->dataFromJson(data);
		for (int i = 0; i < 4; i++)
			back->process(args);
		int holdN = back->store.length(0);
		std::vector<float> holdL((size_t)holdN), holdR((size_t)holdN);
		for (int i = 0; i < holdN; i++)
			back->store.read(0, i, holdL[(size_t)i], holdR[(size_t)i]);
		back->inputs[XFXSamplerModule::IN_L_INPUT].channels = 1;
		back->inputs[XFXSamplerModule::SYNC_INPUT].channels = 1;
		back->dataFromJson(data);
		json_decref(data);
		for (int i = 0; i < 64; i++) {
			back->inputs[XFXSamplerModule::SYNC_INPUT].setVoltage((i % 16) == 0 ? 5.f : 0.f, 0);
			back->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(5.f, 0);
			back->process(args);
		}
		bool audioSame = back->store.length(0) == holdN && holdN == 32;
		for (int i = 0; audioSame && i < holdN; i++) {
			float dl = 0.f, dr = 0.f;
			back->store.read(0, i, dl, dr);
			if (dl != holdL[(size_t)i] || dr != holdR[(size_t)i])
				audioSame = false;
		}
		back->drainHistory();
		fails += samplerFail(back->fitLength.load() == 8 && back->fitMode.load() == 1, "the patch restores fit length and fit mode");
		fails += samplerFail(back->beatLen[0].load() == 4 && back->beatLen[1].load() == 16, "the patch restores both beat counts");
		fails += samplerFail(back->params[XFXSamplerModule::FN_REV].getValue() > 0.5f, "fit restore keeps reverse");
		fails += samplerFail(audioSame, "restoring fit state leaves the audio unchanged");
		fails += samplerFail(back->takeParked() == 0, "restoring fit state pushes no history");
		delete back;
		delete saved;
	}
	{
		// RESAMPLE: Pitch, V/Oct, and glide change pitch only. Speed and the
		// clock own the timing.
		const int sr = 48000;
		const int nBuf = sr;
		const int twoS = sr * 2;
		const float semisList[] = {-24.f, -12.f, -7.f, -1.f, 0.f, 1.f, 7.f, 12.f, 24.f};
		XFXSamplerModule* rs = new XFXSamplerModule;
		for (int i = 0; i < nBuf; i++) {
			float s = 0.45f * std::sin(2.f * 3.14159265f * 440.f * (float)i / (float)sr);
			rs->store.write(0, i, s, s);
		}
		struct Hit {
			int eoc;
			int period;
			int lastLoud;
			double head;
			float cents;
		};
		auto centsNear = [&](const float* y, int n, float expectHz) -> float {
			if (!(expectHz > 1.f) || n < 64)
				return 999.f;
			double energy = 0.0;
			for (int i = 0; i < n; i++)
				energy += (double)y[i] * (double)y[i];
			if (energy < (double)n * 1e-4)
				return 999.f;
			auto powerAt = [&](double hz) {
				double w = 2.0 * 3.141592653589793 * hz / (double)sr;
				double coeff = 2.0 * std::cos(w);
				double s1 = 0.0;
				double s2 = 0.0;
				for (int i = 0; i < n; i++) {
					double win = 0.5 - 0.5 * std::cos(2.0 * 3.141592653589793 * ((double)i + 0.5) / (double)n);
					double s0 = (double)y[i] * win + coeff * s1 - s2;
					s2 = s1;
					s1 = s0;
				}
				return s1 * s1 + s2 * s2 - coeff * s1 * s2;
			};
			int bestC = 0;
			double best = -1.0;
			for (int c = -40; c <= 40; c += 2) {
				double hz = (double)expectHz * std::pow(2.0, (double)c / 1200.0);
				double power = powerAt(hz);
				if (power > best) {
					best = power;
					bestC = c;
				}
			}
			double pL = powerAt((double)expectHz * std::pow(2.0, (double)(bestC - 1) / 1200.0));
			double pC = powerAt((double)expectHz * std::pow(2.0, (double)bestC / 1200.0));
			double pR = powerAt((double)expectHz * std::pow(2.0, (double)(bestC + 1) / 1200.0));
			double denom = pL - 2.0 * pC + pR;
			double delta = 0.0;
			if (std::fabs(denom) > 1e-18)
				delta = 0.5 * (pL - pR) / denom;
			if (delta > 1.0)
				delta = 1.0;
			if (delta < -1.0)
				delta = -1.0;
			return (float)(bestC + delta);
		};
		auto wrapDelta = [&](double a, double b) {
			double d = a - b;
			double len = (double)nBuf;
			while (d > len * 0.5)
				d -= len;
			while (d < -len * 0.5)
				d += len;
			return d;
		};
		auto runCase = [&](int mode, float semis, int source, float glide, int fitMode, bool clock, int switchAt, Hit& out) {
			rs->resetTransport();
			for (int c = 0; c < kSamplerVoices; c++)
				rs->voices[c].reset();
			rs->params[XFXSamplerModule::PLAY_MODE].setValue((float)mode);
			rs->params[XFXSamplerModule::PLAY_ENGINE].setValue(1.f);
			rs->params[XFXSamplerModule::PLAY_SPEED].setValue(1.f);
			rs->params[XFXSamplerModule::PLAY_PITCH].setValue(0.f);
			rs->params[XFXSamplerModule::PLAY_ROOT].setValue(60.f);
			rs->params[XFXSamplerModule::PLAY_GLIDE].setValue(glide);
			rs->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
			rs->params[XFXSamplerModule::SAMPLE_ATTACK].setValue(0.f);
			rs->params[XFXSamplerModule::SAMPLE_RELEASE].setValue(0.f);
			rs->params[XFXSamplerModule::PLAY_START].setValue(0.f);
			rs->params[XFXSamplerModule::PLAY_LENGTH].setValue(1.f);
			rs->params[XFXSamplerModule::FN_PLAY].setValue(0.f);
			rs->fitMode.store(fitMode < 0 ? 0 : fitMode);
			rs->fitLength.store(clock ? 2 : 0);
			rs->beatLen[0].store(clock ? 2 : 0);
			rs->cvAssign[0] = XFXSamplerModule::PLAY_SPEED;
			rs->params[XFXSamplerModule::CV_ATTEN1].setValue(0.f);
			rs->inputs[XFXSamplerModule::VOCT_INPUT].channels = 0;
			rs->inputs[XFXSamplerModule::GATE_INPUT].channels = 0;
			rs->inputs[XFXSamplerModule::CV1_INPUT].channels = 0;
			rs->inputs[XFXSamplerModule::SYNC_INPUT].channels = clock ? 1 : 0;
			auto applyPitch = [&]() {
				rs->params[XFXSamplerModule::PLAY_PITCH].setValue(0.f);
				rs->inputs[XFXSamplerModule::VOCT_INPUT].channels = 0;
				rs->inputs[XFXSamplerModule::CV1_INPUT].channels = 0;
				if (source == 0)
					rs->params[XFXSamplerModule::PLAY_PITCH].setValue(semis);
				else if (source == 1) {
					rs->inputs[XFXSamplerModule::VOCT_INPUT].channels = 1;
					rs->inputs[XFXSamplerModule::VOCT_INPUT].setVoltage(semis / 12.f, 0);
				}
				else if (source == 2) {
					float knob = semis >= 0.f ? -12.f : 12.f;
					if (semis == 0.f)
						knob = 12.f;
					float rest = semis - knob;
					rs->params[XFXSamplerModule::PLAY_PITCH].setValue(knob);
					rs->inputs[XFXSamplerModule::VOCT_INPUT].channels = 1;
					rs->inputs[XFXSamplerModule::VOCT_INPUT].setVoltage(rest / 12.f, 0);
				}
				else {
					rs->cvAssign[0] = XFXSamplerModule::PLAY_PITCH;
					rs->params[XFXSamplerModule::CV_ATTEN1].setValue(1.f);
					rs->inputs[XFXSamplerModule::CV1_INPUT].channels = 1;
					rs->inputs[XFXSamplerModule::CV1_INPUT].setVoltage(semis / 4.8f, 0);
				}
			};
			if (switchAt < 0)
				applyPitch();
			if (mode == 1 || mode == 3) {
				rs->inputs[XFXSamplerModule::GATE_INPUT].channels = 1;
				rs->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(0.f, 0);
			}
			const int spacing = 20571;
			int pre = 0;
			if (clock) {
				pre = spacing * 4;
				for (int i = 0; i < pre; i++) {
					rs->inputs[XFXSamplerModule::SYNC_INPUT].setVoltage((i % spacing) == 0 ? 5.f : 0.f, 0);
					rs->process(pargs);
				}
			}
			if (mode == 0 || mode == 2)
				rs->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
			if (mode == 1 || mode == 3)
				rs->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
			int total = clock ? spacing * 64 : twoS;
			int eoc = -1;
			int eoc2 = -1;
			bool trigWas = false;
			int lastLoud = -1;
			double prev = -1.0;
			float tone[4096];
			int toneN = 0;
			int win0 = clock ? spacing * 8 : sr / 2;
			int win1 = win0 + 8192;
			if (win1 > total) {
				win0 = total / 5;
				win1 = win0 + 8192;
			}
			for (int i = 0; i < total; i++) {
				if (i == switchAt)
					applyPitch();
				if (clock)
					rs->inputs[XFXSamplerModule::SYNC_INPUT].setVoltage(((pre + i) % spacing) == 0 ? 5.f : 0.f, 0);
				rs->process(pargs);
				float trig = rs->outputs[XFXSamplerModule::TRIG_OUTPUT].getVoltage(0);
				bool high = trig > 5.f;
				if (high && !trigWas) {
					if (eoc < 0)
						eoc = i;
					else if (eoc2 < 0)
						eoc2 = i;
				}
				trigWas = high;
				float v = rs->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
				if (std::fabs(v) > 0.02f)
					lastLoud = i;
				double pos = rs->voices[0].readPos;
				double len = (double)nBuf;
				while (pos >= len)
					pos -= len;
				while (pos < 0.0)
					pos += len;
				prev = pos;
				if (i >= win0 && i < win1 && toneN < 4096)
					tone[toneN++] = v;
			}
			out.eoc = eoc;
			out.period = (eoc >= 0 && eoc2 >= 0) ? eoc2 - eoc : -1;
			out.lastLoud = lastLoud;
			double end = rs->voices[0].analysis;
			double len = (double)nBuf;
			while (end >= len)
				end -= len;
			while (end < 0.0)
				end += len;
			out.head = end;
			// Both fit modes on RESAMPLE change timing only. Pitch stays on the
			// note; the fit ratio is not a varispeed pitch shift.
			float expect = 440.f * std::pow(2.f, semis / 12.f);
			out.cents = centsNear(tone, toneN, expect);
			(void)prev;
		};
		const char* modeName[] = {"one-shot", "one-shot gated", "loop", "loop gated"};
		const char* sourceName[] = {"knob", "V/Oct", "knob+V/Oct", "CV"};
		float worstMs = 0.f;
		float worstCents = 0.f;
		for (int mode = 0; mode < 4; mode++) {
			for (int source = 0; source < 4; source++) {
				if (source == 3 && mode != 2)
					continue;
				Hit ref;
				runCase(mode, 0.f, source, 0.f, -1, false, -1, ref);
				for (int pi = 0; pi < 9; pi++) {
					if (semisList[pi] == 0.f && source != 2)
						continue;
					Hit hit;
					runCase(mode, semisList[pi], source, 0.f, -1, false, -1, hit);
					float rate = 1.f;
					double headErr = wrapDelta(hit.head, ref.head);
					float headMs = (float)(std::fabs(headErr) / (double)rate / (double)sr * 1000.0);
					int eocErr = (hit.eoc < 0 || ref.eoc < 0) ? 100000 : hit.eoc - ref.eoc;
					if (eocErr < 0)
						eocErr = -eocErr;
					int perErr = 0;
					if (mode >= 2) {
						perErr = (hit.period < 0 || ref.period < 0) ? 100000 : hit.period - ref.period;
						if (perErr < 0)
							perErr = -perErr;
					}
					int loudErr = (hit.lastLoud < 0 || ref.lastLoud < 0) ? 100000 : hit.lastLoud - ref.lastLoud;
					if (loudErr < 0)
						loudErr = -loudErr;
					float eocMs = (float)eocErr / (float)sr * 1000.f;
					float perMs = (float)perErr / (float)sr * 1000.f;
					float loudMs = (float)loudErr / (float)sr * 1000.f;
					if (headMs > worstMs)
						worstMs = headMs;
					if (eocMs > worstMs)
						worstMs = eocMs;
					if (perMs > worstMs)
						worstMs = perMs;
					if (std::fabs(hit.cents) > worstCents)
						worstCents = std::fabs(hit.cents);
					char msg[180];
					std::snprintf(msg, sizeof msg, "RESAMPLE %s %s %+.0f st timing within 1 ms", modeName[mode], sourceName[source], semisList[pi]);
					fails += samplerFail(eocMs < 1.f && perMs < 1.f && headMs < 1.f && (mode >= 2 || loudMs < 1.f), msg);
					std::snprintf(msg, sizeof msg, "RESAMPLE %s %s %+.0f st pitch within 5 cents", modeName[mode], sourceName[source], semisList[pi]);
					fails += samplerFail(std::fabs(hit.cents) < 5.f, msg);
				}
			}
		}
		{
			Hit stay, moved;
			runCase(2, 0.f, 0, 0.05f, -1, false, -1, stay);
			runCase(2, 12.f, 0, 0.05f, -1, false, 128, moved);
			double headErr = wrapDelta(moved.head, stay.head);
			float headMs = (float)(std::fabs(headErr) / (double)sr * 1000.0);
			int perErr = moved.period - stay.period;
			if (perErr < 0)
				perErr = -perErr;
			float perMs = (float)perErr / (float)sr * 1000.f;
			if (headMs > worstMs)
				worstMs = headMs;
			if (std::fabs(moved.cents) > worstCents)
				worstCents = std::fabs(moved.cents);
			fails += samplerFail(headMs < 1.f && perMs < 1.f, "RESAMPLE glide keeps the loop period");
			fails += samplerFail(std::fabs(moved.cents) < 5.f, "RESAMPLE glide arrives on the pitched note");
		}
		{
			auto polyHead = [&](bool pitched, double* heads, float* cents) {
				rs->resetTransport();
				for (int c = 0; c < kSamplerVoices; c++)
					rs->voices[c].reset();
				rs->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
				rs->params[XFXSamplerModule::PLAY_ENGINE].setValue(1.f);
				rs->params[XFXSamplerModule::PLAY_SPEED].setValue(1.f);
				rs->params[XFXSamplerModule::PLAY_PITCH].setValue(0.f);
				rs->params[XFXSamplerModule::PLAY_ROOT].setValue(60.f);
				rs->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
				rs->params[XFXSamplerModule::SAMPLE_ATTACK].setValue(0.f);
				rs->params[XFXSamplerModule::SAMPLE_RELEASE].setValue(0.f);
				rs->inputs[XFXSamplerModule::VOCT_INPUT].channels = 4;
				rs->inputs[XFXSamplerModule::GATE_INPUT].channels = 4;
				const float semiCh[] = {-12.f, 0.f, 7.f, 12.f};
				for (int c = 0; c < 4; c++) {
					rs->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, c);
					rs->inputs[XFXSamplerModule::VOCT_INPUT].setVoltage(pitched ? semiCh[c] / 12.f : 0.f, c);
				}
				rs->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 4;
				float snap[3][4][2048];
				const int starts[3] = {sr / 2, sr, sr + sr / 2};
				for (int i = 0; i < twoS; i++) {
					rs->process(pargs);
					for (int k = 0; k < 3; k++) {
						if (i >= starts[k] && i < starts[k] + 2048) {
							int at = i - starts[k];
							for (int c = 0; c < 4; c++)
								snap[k][c][at] = rs->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(c);
						}
					}
				}
				for (int c = 0; c < 4; c++) {
					double pos = rs->voices[c].readPos;
					double len = (double)nBuf;
					while (pos >= len)
						pos -= len;
					while (pos < 0.0)
						pos += len;
					heads[c] = pos;
					float expect = 440.f * std::pow(2.f, (pitched ? semiCh[c] : 0.f) / 12.f);
					float sum = 0.f;
					for (int k = 0; k < 3; k++)
						sum += centsNear(snap[k][c], 2048, expect);
					cents[c] = sum / 3.f;
				}
			};
			double a[4], b[4];
			float ca[4], cb[4];
			polyHead(false, a, ca);
			polyHead(true, b, cb);
			bool heads = true;
			bool tones = true;
			for (int c = 0; c < 4; c++) {
				float ms = (float)(std::fabs(wrapDelta(b[c], a[c])) / (double)sr * 1000.0);
				if (ms > worstMs)
					worstMs = ms;
				if (ms >= 1.f)
					heads = false;
				if (std::fabs(cb[c]) > worstCents)
					worstCents = std::fabs(cb[c]);
				if (std::fabs(cb[c]) >= 5.f)
					tones = false;
			}
			std::printf("RESAMPLE poly cents %+.2f %+.2f %+.2f %+.2f heads ms", cb[0], cb[1], cb[2], cb[3]);
			for (int c = 0; c < 4; c++)
				std::printf(" %.3f", (float)(std::fabs(wrapDelta(b[c], a[c])) / (double)sr * 1000.0));
			std::printf("\n");
			fails += samplerFail(heads, "RESAMPLE poly voices keep one playhead across V/Oct");
			fails += samplerFail(tones, "RESAMPLE poly voices each sit within 5 cents");
		}
		{
			const int spacing = 20571;
			float rate = (float)nBuf / (2.f * (float)spacing);
			for (int fit = 0; fit < 2; fit++) {
				for (int mode = 2; mode <= 3; mode++) {
					Hit ref;
					runCase(mode, 0.f, 0, 0.f, fit, true, -1, ref);
					for (int pi = 0; pi < 9; pi++) {
						if (semisList[pi] == 0.f)
							continue;
						if (mode == 3 && pi != 0 && pi != 8)
							continue;
						Hit hit;
						runCase(mode, semisList[pi], 0, 0.f, fit, true, -1, hit);
						double headErr = wrapDelta(hit.head, ref.head);
						float headMs = (float)(std::fabs(headErr) / (double)rate / (double)sr * 1000.0);
						int perErr = (hit.period < 0 || ref.period < 0) ? 100000 : hit.period - ref.period;
						if (perErr < 0)
							perErr = -perErr;
						float perMs = (float)perErr / (float)sr * 1000.f;
						if (headMs > worstMs)
							worstMs = headMs;
						if (perMs > worstMs)
							worstMs = perMs;
						if (std::fabs(hit.cents) > worstCents)
							worstCents = std::fabs(hit.cents);
						char msg[180];
						std::snprintf(msg, sizeof msg, "RESAMPLE tempo-fit %s %s %+.0f st stays on the clock", fit ? "keep pitch" : "varispeed", modeName[mode], semisList[pi]);
						fails += samplerFail(headMs < 1.f && perMs < 1.f, msg);
						std::snprintf(msg, sizeof msg, "RESAMPLE tempo-fit %s %s %+.0f st pitch stays on the note", fit ? "keep pitch" : "varispeed", modeName[mode], semisList[pi]);
						fails += samplerFail(std::fabs(hit.cents) < 5.f, msg);
					}
				}
			}
		}
		std::printf("RESAMPLE pitch timing worst %.3f ms, worst pitch %.2f cents\n", worstMs, worstCents);
		delete rs;
	}
	{
		// Start-to-end, not the whole buffer, lasts the fit. A non-periodic
		// loop must not click when the read is held to that clock.
		const int sr = 48000;
		const int full = sr;
		const int clocks = 8;
		const int spacing = 6000;
		XFXSamplerModule* region = new XFXSamplerModule;
		for (int i = 0; i < full; i++) {
			float t = (float)i / (float)sr;
			float s = 0.22f * std::sin(2.f * 3.14159265f * 180.f * t);
			s += 0.16f * std::sin(2.f * 3.14159265f * 307.f * t);
			s += 0.1f * std::sin(2.f * 3.14159265f * 511.f * t);
			region->store.write(0, i, s, s);
		}
		region->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		region->params[XFXSamplerModule::PLAY_ENGINE].setValue(1.f);
		region->params[XFXSamplerModule::PLAY_SPEED].setValue(1.f);
		region->params[XFXSamplerModule::PLAY_PITCH].setValue(0.f);
		region->params[XFXSamplerModule::PLAY_START].setValue(0.f);
		region->params[XFXSamplerModule::PLAY_LENGTH].setValue(0.25f);
		region->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		region->params[XFXSamplerModule::SAMPLE_ATTACK].setValue(0.f);
		region->params[XFXSamplerModule::SAMPLE_RELEASE].setValue(0.f);
		region->fitLength.store(clocks);
		region->fitMode.store(1);
		region->beatLen[0].store(2);
		region->inputs[XFXSamplerModule::SYNC_INPUT].channels = 1;
		region->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
		for (int i = 0; i < spacing * 4; i++) {
			region->inputs[XFXSamplerModule::SYNC_INPUT].setVoltage((i % spacing) == 0 ? 5.f : 0.f, 0);
			region->process(pargs);
		}
		region->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
		const int win = full / 4;
		double head0 = -1.0;
		const int pass = spacing * clocks;
		float prev = 0.f;
		int clicks = 0;
		double travel = 0.0;
		double prevHead = -1.0;
		for (int i = 0; i < pass; i++) {
			int t = spacing * 4 + i;
			region->inputs[XFXSamplerModule::SYNC_INPUT].setVoltage((t % spacing) == 0 ? 5.f : 0.f, 0);
			region->process(pargs);
			double head = region->voices[0].analysis;
			if (head0 < 0.0)
				head0 = head;
			if (prevHead >= 0.0) {
				double step = head - prevHead;
				if (step < -(double)win * 0.5)
					step += (double)win;
				travel += step;
			}
			prevHead = head;
			float v = region->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
			if (i > 0 && std::fabs(v - prev) > 0.2f)
				clicks++;
			prev = v;
		}
		double err = travel - (double)win;
		float errMs = (float)(std::fabs(err) / (double)sr * 1000.0);
		std::printf("start-end fit travel %.1f vs window %d (%.3f ms) clicks %d\n", travel, win, errMs, clicks);
		fails += samplerFail(errMs < 3.f, "fit length times the start-to-end region, not the whole buffer");
		fails += samplerFail(clicks < pass / 1000, "resample keep-pitch fit does not click");
		const char* vocal = "/tmp/andrew-patch/modules/6743955852449414/bufferA.wav";
		if (samplerStoreLoadWav(region->store, 0, vocal, sr)) {
			const float lfoHz = std::pow(2.f, -0.9114832878112793f);
			int lfoSpace = (int)(sr / lfoHz + 0.5f);
			region->resetTransport();
			for (int c = 0; c < kSamplerVoices; c++)
				region->voices[c].reset();
			region->params[XFXSamplerModule::PLAY_LENGTH].setValue(0.1574476808309555f);
			region->params[XFXSamplerModule::PLAY_START].setValue(0.f);
			region->params[XFXSamplerModule::PLAY_ENGINE].setValue(1.f);
			region->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
			region->params[XFXSamplerModule::FN_PLAY].setValue(0.f);
			region->fitLength.store(8);
			region->fitMode.store(1);
			region->beatLen[0].store(0);
			region->inputs[XFXSamplerModule::SYNC_INPUT].channels = 1;
			int frames = region->store.length(0);
			int origin = 0;
			int win = 0;
			region->playbackWindow(frames, origin, win);
			for (int i = 0; i < lfoSpace * 4; i++) {
				region->inputs[XFXSamplerModule::SYNC_INPUT].setVoltage((i % lfoSpace) == 0 ? 5.f : 0.f, 0);
				region->process(pargs);
			}
			region->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
			double v0 = -1.0;
			double vPrev = -1.0;
			double vTravel = 0.0;
			float vLast = 0.f;
			int vClicks = 0;
			int vPass = lfoSpace * 8;
			for (int i = 0; i < vPass; i++) {
				int t = lfoSpace * 4 + i;
				region->inputs[XFXSamplerModule::SYNC_INPUT].setVoltage((t % lfoSpace) == 0 ? 5.f : 0.f, 0);
				region->process(pargs);
				double head = region->voices[0].analysis;
				if (v0 < 0.0)
					v0 = head;
				if (vPrev >= 0.0) {
					double step = head - vPrev;
					if (step < -(double)win * 0.5)
						step += (double)win;
					vTravel += step;
				}
				vPrev = head;
				float v = region->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
				if (i > 0 && std::fabs(v - vLast) > 3.5f)
					vClicks++;
				vLast = v;
			}
			double vErr = vTravel - (double)win;
			float vMs = (float)(vPass / (double)sr * 1000.0);
			float eightMs = (float)(8.0 * lfoSpace / (double)sr * 1000.0);
			std::printf("vocal start-end %d frames in %.1f ms vs 8 clocks %.1f ms (travel err %.2f frames) steps>3.5V %d\n", win, vMs, eightMs, vErr, vClicks);
			fails += samplerFail(std::fabs(vErr) < 96.0, "Andrew's vocal region lasts 8 LFO clocks");
			fails += samplerFail(vClicks < vPass / 500, "Andrew's vocal resample fit stays free of clicks");
		}
		delete region;
	}
	{
		// Real path: fit comes from JSON, SYNC is already running, and Loop
		// starts from a GATE rise. FN_PLAY is not set by the test.
		const int sr = 48000;
		const int full = 8000;
		const int spacing = 1000;
		const int beats = 8;
		XFXSamplerModule* src = new XFXSamplerModule;
		for (int i = 0; i < full; i++) {
			float s = (i < 300) ? 0.8f : 0.f;
			src->store.write(0, i, s, 0.f);
		}
		src->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		src->params[XFXSamplerModule::PLAY_ENGINE].setValue(1.f);
		src->params[XFXSamplerModule::PLAY_SPEED].setValue(1.f);
		src->params[XFXSamplerModule::PLAY_PITCH].setValue(0.f);
		src->params[XFXSamplerModule::PLAY_START].setValue(0.f);
		src->params[XFXSamplerModule::PLAY_LENGTH].setValue(0.5f);
		src->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		src->fitLength.store(beats);
		src->fitMode.store(1);
		json_t* saved = src->dataToJson();
		auto arm = [&](XFXSamplerModule* m) {
			m->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
			m->params[XFXSamplerModule::PLAY_ENGINE].setValue(1.f);
			m->params[XFXSamplerModule::PLAY_SPEED].setValue(1.f);
			m->params[XFXSamplerModule::PLAY_PITCH].setValue(0.f);
			m->params[XFXSamplerModule::PLAY_START].setValue(0.f);
			m->params[XFXSamplerModule::PLAY_LENGTH].setValue(0.5f);
			m->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
			m->params[XFXSamplerModule::SAMPLE_ATTACK].setValue(0.f);
			m->params[XFXSamplerModule::SAMPLE_RELEASE].setValue(0.f);
			m->params[XFXSamplerModule::FN_PLAY].setValue(0.f);
			m->dataFromJson(saved);
		};
		auto clocked = [&](XFXSamplerModule* m, int i) {
			m->inputs[XFXSamplerModule::SYNC_INPUT].setVoltage((i % spacing) == 0 ? 10.f : 0.f, 0);
		};
		auto peaksOf = [&](XFXSamplerModule* m, int ch, int from, int to, std::vector<int>& peaks) {
			float prev = 0.f;
			for (int i = from; i < to; i++) {
				clocked(m, i);
				m->process(pargs);
				float v = m->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(ch);
				if (v > 1.f && prev <= 1.f)
					peaks.push_back(i);
				prev = v;
			}
		};
		const int win = full / 2;
		const int eight = spacing * beats;
		auto checkGaps = [&](const std::vector<int>& peaks, const char* msg) {
			fails += samplerFail(peaks.size() >= 2, msg);
			if (peaks.size() < 2)
				return;
			std::vector<int> clusters;
			for (size_t i = 0; i < peaks.size(); i++) {
				if (clusters.empty() || peaks[i] - clusters.back() > 2000)
					clusters.push_back(peaks[i]);
			}
			fails += samplerFail(clusters.size() >= 2, msg);
			if (clusters.size() < 2)
				return;
			int gap = clusters[clusters.size() - 1] - clusters[clusters.size() - 2];
			int err = gap - eight;
			if (err < 0)
				err = -err;
			float errMs = (float)err / (float)sr * 1000.f;
			std::printf("%s gap %d (8 clocks %d, 1x %d) %.2f ms\n", msg, gap, eight, win, errMs);
			fails += samplerFail(errMs < 20.f && std::abs(gap - win) > std::abs(gap - eight), msg);
		};
		{
			XFXSamplerModule* mono = new XFXSamplerModule;
			arm(mono);
			fails += samplerFail(mono->fitLength.load() == 8 && mono->fitMode.load() == 1, "JSON restores fit length and keep-pitch");
			mono->inputs[XFXSamplerModule::SYNC_INPUT].channels = 1;
			mono->inputs[XFXSamplerModule::GATE_INPUT].channels = 1;
			mono->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(0.f, 0);
			mono->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
			for (int i = 0; i < spacing * 4; i++) {
				clocked(mono, i);
				mono->process(pargs);
			}
			fails += samplerFail(mono->params[XFXSamplerModule::FN_PLAY].getValue() < 0.5f, "a low gate does not start loop play");
			mono->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
			std::vector<int> peaks;
			peaksOf(mono, 0, spacing * 4, spacing * 4 + eight * 3, peaks);
			checkGaps(peaks, "GATE rise in Loop fits Start-to-End to 8 clocks");
			delete mono;
		}
		{
			// Gate is already high on the first sample after load, which is
			// how a patch opens with a held gate.
			XFXSamplerModule* held = new XFXSamplerModule;
			arm(held);
			held->inputs[XFXSamplerModule::SYNC_INPUT].channels = 1;
			held->inputs[XFXSamplerModule::GATE_INPUT].channels = 1;
			held->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
			held->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
			std::vector<int> peaks;
			peaksOf(held, 0, 0, eight * 4, peaks);
			fails += samplerFail(held->params[XFXSamplerModule::FN_PLAY].getValue() > 0.5f, "a gate held high from load starts Loop");
			checkGaps(peaks, "GATE held high fits Start-to-End to 8 clocks");
			delete held;
		}
		{
			XFXSamplerModule* transport = new XFXSamplerModule;
			arm(transport);
			transport->inputs[XFXSamplerModule::SYNC_INPUT].channels = 1;
			transport->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
			for (int i = 0; i < spacing * 4; i++) {
				clocked(transport, i);
				transport->process(pargs);
			}
			transport->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
			std::vector<int> peaks;
			peaksOf(transport, 0, spacing * 4, spacing * 4 + eight * 3, peaks);
			checkGaps(peaks, "PLAY transport fits Start-to-End to 8 clocks");
			delete transport;
		}
		{
			XFXSamplerModule* poly = new XFXSamplerModule;
			arm(poly);
			poly->inputs[XFXSamplerModule::SYNC_INPUT].channels = 1;
			poly->inputs[XFXSamplerModule::GATE_INPUT].channels = 3;
			poly->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 3;
			for (int i = 0; i < spacing * 4; i++) {
				clocked(poly, i);
				poly->process(pargs);
			}
			for (int c = 0; c < 3; c++)
				poly->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, c);
			std::vector<int> peaks[3];
			float prev[3] = {0.f, 0.f, 0.f};
			for (int i = spacing * 4; i < spacing * 4 + eight * 3; i++) {
				clocked(poly, i);
				poly->process(pargs);
				for (int ch = 0; ch < 3; ch++) {
					float v = poly->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(ch);
					if (v > 1.f && prev[ch] <= 1.f)
						peaks[ch].push_back(i);
					prev[ch] = v;
				}
			}
			fails += samplerFail(poly->params[XFXSamplerModule::FN_PLAY].getValue() < 0.5f, "several gate channels do not use the PLAY latch");
			for (int ch = 0; ch < 3; ch++) {
				char msg[80];
				std::snprintf(msg, sizeof msg, "poly gate ch %d fits Start-to-End to 8 clocks", ch);
				checkGaps(peaks[ch], msg);
			}
			delete poly;
		}
		json_decref(saved);
		delete src;
	}
	{
		// Andrew's path: Loop, a mono gate starts PLAY, Keep pitch reads
		// through the stretch engine, and Start-to-End is only part of the
		// buffer. SYNC is a square that has already been running. The idle
		// length is not a whole number of region loops, so a 1x cursor or
		// the clock phase would not land on Start.
		const int full = 20000;
		const int spacing = 3000;
		const int idle = spacing * 5 + 2500;
		auto square = [&](XFXSamplerModule* g, int i) {
			float sync = ((i % spacing) < (spacing / 2)) ? 10.f : 0.f;
			g->inputs[XFXSamplerModule::SYNC_INPUT].setVoltage(sync, 0);
		};
		auto lateRise = [&](float lenK, const char* msg) {
			int win = (int)(lenK * (float)full);
			if (lenK < 0.999f)
				win = (int)(lenK * (float)full);
			int decoy = idle % win;
			if (decoy < 800)
				decoy = 800;
			XFXSamplerModule* g = new XFXSamplerModule;
			for (int i = 0; i < full; i++) {
				float s = 0.f;
				if (i < 250)
					s = 0.8f;
				else if (i >= decoy && i < decoy + 250)
					s = 0.22f;
				g->store.write(0, i, s, s);
			}
			g->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
			g->params[XFXSamplerModule::PLAY_ENGINE].setValue(1.f);
			g->params[XFXSamplerModule::PLAY_SPEED].setValue(1.f);
			g->params[XFXSamplerModule::PLAY_PITCH].setValue(0.f);
			g->params[XFXSamplerModule::PLAY_START].setValue(0.f);
			g->params[XFXSamplerModule::PLAY_LENGTH].setValue(lenK);
			g->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
			g->params[XFXSamplerModule::SAMPLE_ATTACK].setValue(0.f);
			g->fitLength.store(8);
			g->fitMode.store(1);
			g->inputs[XFXSamplerModule::SYNC_INPUT].channels = 1;
			g->inputs[XFXSamplerModule::GATE_INPUT].channels = 1;
			g->inputs[XFXSamplerModule::VOCT_INPUT].channels = 1;
			g->inputs[XFXSamplerModule::VOCT_INPUT].setVoltage(0.f, 0);
			g->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(0.f, 0);
			g->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
			float idlePeak = 0.f;
			for (int i = 0; i < idle; i++) {
				square(g, i);
				g->process(pargs);
				float v = std::fabs(g->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0));
				if (v > idlePeak)
					idlePeak = v;
			}
			fails += samplerFail(idlePeak < 0.01f, msg);
			fails += samplerFail(std::fabs(g->voices[0].analysis) < 1.0, msg);
			g->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
			float peak = 0.f;
			double pos = -1.0;
			double analysis = -1.0;
			double clock = -1.0;
			for (int i = 0; i < 400; i++) {
				square(g, idle + i);
				g->process(pargs);
				if (pos < 0.0) {
					pos = g->voices[0].readPos;
					analysis = g->voices[0].analysis;
					clock = g->loopClock;
				}
				float v = std::fabs(g->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0));
				if (v > peak)
					peak = v;
			}
			std::printf("%s late gate read %.1f analysis %.1f loopClock %.1f peak %.3f\n", msg, pos, analysis, clock, peak);
			fails += samplerFail(g->params[XFXSamplerModule::FN_PLAY].getValue() > 0.5f, msg);
			fails += samplerFail(pos >= 0.0 && pos < 40.0, msg);
			fails += samplerFail(analysis > 20.0 && analysis < 2000.0, msg);
			fails += samplerFail(clock >= 0.0 && clock < 5.0, msg);
			fails += samplerFail(peak > 2.5f, msg);
			delete g;
		};
		lateRise(0.25f, "a late gate rise starts a partial region at Start");
		lateRise(1.f, "a late gate rise starts a full region at Start");
	}
	{
		// Rack restores the param blob, then dataFromJson. Play is saved on.
		// After that load, a low gate must not move the reader, and the rise
		// toggles Play on at Start.
		const int full = 718373;
		const int sr = 48000;
		const float lenK = 0.1574476808309555f;
		const int spacing = (int)(1.87968f * (float)sr + 0.5f);
		const int lowFor = (int)(10.24f * (float)sr + 0.5f);
		XFXSamplerModule* srcMod = new XFXSamplerModule;
		for (int i = 0; i < full; i++) {
			float s = (i < 300) ? 0.8f : 0.f;
			srcMod->store.write(0, i, s, s);
		}
		srcMod->fitLength.store(8);
		srcMod->fitMode.store(1);
		srcMod->params[XFXSamplerModule::FN_REV].setValue(1.f);
		json_t* saved = srcMod->dataToJson();
		XFXSamplerModule* g = new XFXSamplerModule;
		g->params[XFXSamplerModule::LOOP_INPUT].setValue(0.8333f);
		g->params[XFXSamplerModule::LOOP_FEEDBACK].setValue(1.f);
		g->params[XFXSamplerModule::LOOP_FADE].setValue(0.5f);
		g->params[XFXSamplerModule::LOOP_THRESHOLD].setValue(0.5f);
		g->params[XFXSamplerModule::LOOP_MIX].setValue(0.5f);
		g->params[XFXSamplerModule::PLAY_SPEED].setValue(1.f);
		g->params[XFXSamplerModule::PLAY_START].setValue(0.f);
		g->params[XFXSamplerModule::PLAY_LENGTH].setValue(lenK);
		g->params[XFXSamplerModule::PLAY_ENGINE].setValue(1.f);
		g->params[XFXSamplerModule::GRAIN_SIZE].setValue(0.3639f);
		g->params[XFXSamplerModule::GRAIN_DENSITY].setValue(0.8215f);
		g->params[XFXSamplerModule::GRAIN_SPRAY].setValue(0.6359f);
		g->params[XFXSamplerModule::GRAIN_SCAN].setValue(1.f);
		g->params[XFXSamplerModule::GRAIN_SHAPE].setValue(0.3784f);
		g->params[XFXSamplerModule::GRAIN_DETUNE].setValue(0.56f);
		g->params[XFXSamplerModule::GRAIN_SPREAD].setValue(0.458f);
		g->params[XFXSamplerModule::GRAIN_BLUR].setValue(0.2549f);
		g->params[XFXSamplerModule::FN_REC].setValue(1.f);
		g->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
		g->params[XFXSamplerModule::FN_ODUB].setValue(1.f);
		g->params[XFXSamplerModule::FN_MULT].setValue(1.f);
		g->params[XFXSamplerModule::FN_INS].setValue(1.f);
		g->params[XFXSamplerModule::FN_SWAP].setValue(1.f);
		g->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		g->params[XFXSamplerModule::PLAY_ROOT].setValue(60.f);
		g->params[XFXSamplerModule::SAMPLE_VEL].setValue(1.f);
		g->cvAssign[0] = 8;
		g->cvAssign[1] = 10;
		g->cvAssign[2] = 11;
		g->dataFromJson(saved);
		g->onAdd({});
		json_decref(saved);
		fails += samplerFail(g->params[XFXSamplerModule::FN_PLAY].getValue() < 0.5f, "load turns Play off");
		fails += samplerFail(g->params[XFXSamplerModule::FN_REC].getValue() < 0.5f, "load turns record off");
		fails += samplerFail(g->params[XFXSamplerModule::FN_ODUB].getValue() < 0.5f, "load turns overdub off");
		fails += samplerFail(g->params[XFXSamplerModule::FN_SWAP].getValue() < 0.5f, "load turns swap off");
		fails += samplerFail(g->params[XFXSamplerModule::FN_MULT].getValue() < 0.5f, "load turns multiply off");
		fails += samplerFail(g->params[XFXSamplerModule::FN_INS].getValue() < 0.5f, "load turns insert off");
		fails += samplerFail(g->params[XFXSamplerModule::FN_REV].getValue() > 0.5f, "load keeps reverse");
		g->params[XFXSamplerModule::FN_REV].setValue(0.f);
		g->inputs[XFXSamplerModule::VOCT_INPUT].channels = 1;
		g->inputs[XFXSamplerModule::GATE_INPUT].channels = 1;
		g->inputs[XFXSamplerModule::IN_L_INPUT].channels = 1;
		g->inputs[XFXSamplerModule::IN_R_INPUT].channels = 1;
		g->inputs[XFXSamplerModule::SYNC_INPUT].channels = 1;
		g->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
		g->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(0.f, 0);
		for (int i = 0; i < lowFor; i++) {
			int st = i % spacing;
			g->inputs[XFXSamplerModule::SYNC_INPUT].setVoltage(st < spacing / 2 ? 10.f : 0.f, 0);
			g->inputs[XFXSamplerModule::VOCT_INPUT].setVoltage(0.f, 0);
			float in = 0.2f * std::sin(2.f * 3.14159265f * 220.f * (float)i / (float)sr);
			g->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(in, 0);
			g->inputs[XFXSamplerModule::IN_R_INPUT].setVoltage(in, 0);
			g->process(pargs);
		}
		std::printf("loaded Play with a low gate read %.1f play %.0f\n", g->voices[0].readPos, g->params[XFXSamplerModule::FN_PLAY].getValue());
		fails += samplerFail(g->params[XFXSamplerModule::FN_PLAY].getValue() < 0.5f, "Play stays off while the gate is low");
		fails += samplerFail(std::fabs(g->voices[0].readPos) < 2.0 && std::fabs(g->voices[0].analysis) < 2.0, "a low gate does not advance the reader");
		g->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
		float peak = 0.f;
		double pos = -1.0;
		for (int i = 0; i < 400; i++) {
			int t = lowFor + i;
			int st = t % spacing;
			g->inputs[XFXSamplerModule::SYNC_INPUT].setVoltage(st < spacing / 2 ? 10.f : 0.f, 0);
			g->process(pargs);
			if (pos < 0.0)
				pos = g->voices[0].readPos;
			float v = std::fabs(g->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0));
			if (v > peak)
				peak = v;
		}
		std::printf("loaded Play rise read %.1f peak %.3f play %.0f\n", pos, peak, g->params[XFXSamplerModule::FN_PLAY].getValue());
		fails += samplerFail(g->params[XFXSamplerModule::FN_PLAY].getValue() > 0.5f, "a gate rise turns Play on");
		fails += samplerFail(pos >= 0.0 && pos < 40.0, "a gate rise after a low gate starts at Start");
		fails += samplerFail(peak > 1.f, "a gate rise plays the start of the region");
		g->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
		g->params[XFXSamplerModule::FN_REC].setValue(1.f);
		g->onReset({});
		fails += samplerFail(g->params[XFXSamplerModule::FN_PLAY].getValue() < 0.5f && g->params[XFXSamplerModule::FN_REC].getValue() < 0.5f, "reset turns Play and record off");
		delete g;
		delete srcMod;
		XFXSamplerModule* gated = new XFXSamplerModule;
		for (int i = 0; i < 4000; i++)
			gated->store.write(0, i, 0.5f, 0.5f);
		gated->params[XFXSamplerModule::PLAY_MODE].setValue(3.f);
		gated->params[XFXSamplerModule::PLAY_ENGINE].setValue(0.f);
		gated->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		gated->params[XFXSamplerModule::SAMPLE_ATTACK].setValue(0.f);
		gated->params[XFXSamplerModule::SAMPLE_RELEASE].setValue(0.f);
		gated->inputs[XFXSamplerModule::GATE_INPUT].channels = 1;
		gated->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
		gated->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
		float high = 0.f;
		for (int i = 0; i < 200; i++) {
			gated->process(pargs);
			float v = std::fabs(gated->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0));
			if (v > high)
				high = v;
		}
		gated->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(0.f, 0);
		for (int i = 0; i < 2000; i++)
			gated->process(pargs);
		float low = std::fabs(gated->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0));
		std::printf("loop gated high %.3f low %.3f play %.0f\n", high, low, gated->params[XFXSamplerModule::FN_PLAY].getValue());
		fails += samplerFail(high > 1.f, "loop gated plays while the gate is high");
		fails += samplerFail(low < 0.05f, "loop gated stops when the gate is low");
		fails += samplerFail(gated->params[XFXSamplerModule::FN_PLAY].getValue() < 0.5f, "loop gated does not use the Play latch");
		delete gated;
	}
	{
		// Audio repeat period, not the playhead. A burst at the start of the
		// region has to come back once per N clocks for every engine, both fit
		// modes, and both loop modes. A 1x read of the whole buffer is a
		// different period, so a reader that ignores the region fails.
		const int sr = 48000;
		const int spacing = 2000;
		const char* engName[] = {"OFF", "RESAMPLE", "GRANULAR"};
		const char* fitName[] = {"varispeed", "keep pitch"};
		const char* modeName[] = {"loop", "loop gated"};
		auto runFit = [&](int fullClocks, int engine, int fitMode, int playMode, int beats, float startKnob, float lenKnob, int changeAfter, int expectClocks, const char* label) {
			const int full = fullClocks * spacing;
			XFXSamplerModule* m = new XFXSamplerModule;
			int origin = (int)(startKnob * (float)full);
			int win = full - origin;
			if (lenKnob < 0.999f)
				win = (int)(lenKnob * (float)(full - origin));
			if (win < 2)
				win = full;
			int burst = win / 4;
			if (burst < 32)
				burst = 32;
			if (burst > win / 2)
				burst = win / 2;
			for (int i = 0; i < full; i++) {
				int local = i - origin;
				float s = (local >= 0 && local < burst) ? 0.9f : 0.f;
				m->store.write(0, i, s, 0.f);
			}
			m->params[XFXSamplerModule::PLAY_MODE].setValue((float)playMode);
			m->params[XFXSamplerModule::PLAY_ENGINE].setValue((float)engine);
			m->params[XFXSamplerModule::PLAY_SPEED].setValue(1.f);
			m->params[XFXSamplerModule::PLAY_PITCH].setValue(0.f);
			m->params[XFXSamplerModule::PLAY_ROOT].setValue(60.f);
			m->params[XFXSamplerModule::PLAY_START].setValue(startKnob);
			m->params[XFXSamplerModule::PLAY_LENGTH].setValue(lenKnob);
			m->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
			m->params[XFXSamplerModule::SAMPLE_ATTACK].setValue(0.f);
			m->params[XFXSamplerModule::SAMPLE_RELEASE].setValue(0.f);
			m->params[XFXSamplerModule::GRAIN_BLUR].setValue(0.f);
			m->params[XFXSamplerModule::GRAIN_SIZE].setValue(0.f);
			m->params[XFXSamplerModule::GRAIN_DENSITY].setValue(0.f);
			m->params[XFXSamplerModule::GRAIN_POSITION].setValue(0.f);
			m->params[XFXSamplerModule::GRAIN_SPRAY].setValue(0.f);
			m->params[XFXSamplerModule::GRAIN_SHAPE].setValue(1.f);
			m->params[XFXSamplerModule::GRAIN_SCAN].setValue(1.f);
			m->params[XFXSamplerModule::FN_PLAY].setValue(0.f);
			m->fitLength.store(beats);
			m->fitMode.store(fitMode);
			m->inputs[XFXSamplerModule::SYNC_INPUT].channels = 1;
			m->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
			if (playMode == 3) {
				m->inputs[XFXSamplerModule::GATE_INPUT].channels = 1;
				m->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(0.f, 0);
			}
			int period = spacing;
			int edgeAcc = 0;
			int playSamples = 0;
			auto clock = [&](bool playing) {
				if (playing && changeAfter >= 0 && playSamples == changeAfter) {
					period = spacing / 2;
					edgeAcc = 0;
				}
				m->inputs[XFXSamplerModule::SYNC_INPUT].setVoltage(edgeAcc == 0 ? 5.f : 0.f, 0);
				edgeAcc++;
				if (edgeAcc >= period)
					edgeAcc = 0;
				if (playing)
					playSamples++;
			};
			for (int i = 0; i < spacing * 4; i++) {
				clock(false);
				m->process(pargs);
			}
			if (playMode == 2)
				m->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
			else
				m->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
			int expect = expectClocks * (changeAfter >= 0 ? spacing / 2 : spacing);
			int settle = changeAfter >= 0 ? changeAfter + spacing * 3 : 0;
			int runFor = settle + expect * 2 + spacing;
			int minSep = expect / 2;
			if (minSep < 32)
				minSep = 32;
			std::vector<int> hits;
			float prev = 0.f;
			int lastHit = -100000;
			for (int i = 0; i < runFor; i++) {
				clock(true);
				m->process(pargs);
				float v = std::fabs(m->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0));
				if (v > 0.8f && prev <= 0.8f && i - lastHit > minSep) {
					hits.push_back(i);
					lastHit = i;
				}
				prev = v;
			}
			int gap = -1;
			for (size_t i = 1; i < hits.size(); i++) {
				if (hits[i - 1] >= settle)
					gap = hits[i] - hits[i - 1];
			}
			int err = gap < 0 ? 1000000 : gap - expect;
			if (err < 0)
				err = -err;
			int tol = (int)(0.020f * (float)sr);
			int pct = expect / 40;
			if (pct > tol)
				tol = pct;
			if (tol < 64)
				tol = 64;
			char msg[220];
			std::snprintf(msg, sizeof msg, "%s %s %s fit %d audio repeats every %d clocks%s", engName[engine], fitName[fitMode], label ? label : modeName[playMode == 3 ? 1 : 0], beats, expectClocks, changeAfter >= 0 ? " after a tempo change" : "");
			std::printf("%s gap %d expect %d hits %zu\n", msg, gap, expect, hits.size());
			fails += samplerFail(err <= tol, msg);
			int whole = full;
			int regionAt1 = win;
			if (gap >= 0 && whole != expect)
				fails += samplerFail(std::abs(gap - expect) < std::abs(gap - whole), msg);
			if (gap >= 0 && regionAt1 != expect)
				fails += samplerFail(std::abs(gap - expect) < std::abs(gap - regionAt1), msg);
			delete m;
		};
		const int beatsList[] = {1, 4, 8, 16};
		for (int engine = 0; engine < 3; engine++) {
			for (int fitMode = 0; fitMode < 2; fitMode++) {
				for (int playMode = 2; playMode <= 3; playMode++) {
					for (int bi = 0; bi < 4; bi++)
						runFit(8, engine, fitMode, playMode, beatsList[bi], 0.f, 1.f, -1, beatsList[bi], 0);
					runFit(16, engine, fitMode, playMode, 4, 0.f, 0.125f, -1, 4, "partial");
					runFit(16, engine, fitMode, playMode, 8, 0.25f, 0.5f, -1, 8, "partial");
				}
				runFit(8, engine, fitMode, 2, 8, 0.f, 1.f, 8 * spacing * 2, 8, 0);
			}
		}
	}
	{
		XFXSamplerModule* src = new XFXSamplerModule;
		src->tempoLive = 1;
		src->tempoSpb = 300.0;
		src->fitLength.store(4);
		json_t* saved = src->dataToJson();
		delete src;
		XFXSamplerModule* held = new XFXSamplerModule;
		held->dataFromJson(saved);
		json_decref(saved);
		for (int i = 0; i < 2400; i++)
			held->store.write(0, i, 0.f, 0.f);
		held->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		held->params[XFXSamplerModule::PLAY_SPEED].setValue(1.f);
		held->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
		held->inputs[XFXSamplerModule::SYNC_INPUT].channels = 1;
		held->inputs[XFXSamplerModule::SYNC_INPUT].setVoltage(0.f, 0);
		held->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
		fails += samplerFail(held->syncPrime == 1 && held->tempoLive == 1, "a saved sync interval is live before the next clock");
		for (int i = 0; i < 1000; i++)
			held->process(pargs);
		fails += samplerFail(held->loopClock > 1800.0 && held->loopClock < 2200.0, "a loaded loop follows the saved sync interval before a new one is measured");
		fails += samplerFail(std::fabs(held->tempoSpb - 300.0) < 1.0, "the saved sync interval is unchanged while the clock is low");
		held->inputs[XFXSamplerModule::SYNC_INPUT].setVoltage(10.f, 0);
		held->process(pargs);
		fails += samplerFail(held->syncPrime == 0, "the first clock after load clears the restored-interval guard");
		fails += samplerFail(std::fabs(held->tempoSpb - 300.0) < 1.0, "the first clock after load does not replace the saved interval");
		delete held;

		XFXSamplerModule* fresh = new XFXSamplerModule;
		fresh->inputs[XFXSamplerModule::SYNC_INPUT].channels = 1;
		fresh->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
		for (int i = 0; i < 1000; i++) {
			fresh->inputs[XFXSamplerModule::SYNC_INPUT].setVoltage(i == 0 || i == 999 ? 10.f : 0.f, 0);
			fresh->process(pargs);
		}
		fails += samplerFail(fresh->tempoLive == 1 && std::fabs(fresh->tempoSpb - 999.0) < 2.0, "a fresh clock still measures its first full interval");
		delete fresh;
	}
	{
		XFXSamplerModule* names = new XFXSamplerModule;
		auto label = [&](int id, float value) {
			rack::SwitchQuantity* q = dynamic_cast<rack::SwitchQuantity*>(names->paramQuantities[id]);
			if (!q)
				return std::string();
			int index = (int)(value + 0.5f);
			if (index < 0 || index >= (int)q->labels.size())
				return std::string();
			return q->labels[(size_t)index];
		};
		fails += samplerFail(label(XFXSamplerModule::LOOP_REC_MODE, 0.f) == "New take", "record mode 0 reads New take");
		fails += samplerFail(label(XFXSamplerModule::LOOP_REC_MODE, 1.f) == "Punch-in", "record mode 1 reads Punch-in");
		fails += samplerFail(label(XFXSamplerModule::LOOP_REC_MODE, 2.f) == "Dynamic", "record mode 2 reads Dynamic");
		fails += samplerFail(label(XFXSamplerModule::LOOP_QUANTIZE, 0.f) == "Off", "quantize 0 reads Off");
		fails += samplerFail(label(XFXSamplerModule::LOOP_QUANTIZE, 1.f) == "Beat", "quantize 1 reads Beat");
		fails += samplerFail(label(XFXSamplerModule::LOOP_QUANTIZE, 2.f) == "Bar", "quantize 2 reads Bar");
		fails += samplerFail(label(XFXSamplerModule::LOOP_BARS, 0.f) == "Off (1 bar)", "bars 0 reads Off (1 bar)");
		fails += samplerFail(label(XFXSamplerModule::LOOP_BARS, 1.f) == "1 bar", "bars 1 reads 1 bar");
		fails += samplerFail(label(XFXSamplerModule::LOOP_BARS, 2.f) == "2 bars", "bars 2 reads 2 bars");
		fails += samplerFail(std::strstr(kTabTips[0], "not a separate mode") != NULL, "play tab tooltip says it is a view");
		fails += samplerFail(std::strstr(kTabTips[1], "not a separate mode") != NULL, "loop tab tooltip says it is a view");
		fails += samplerFail(std::strstr(kTabTips[2], "not a separate mode") != NULL, "grain tab tooltip says it is a view");
		delete names;
	}
	{
		float savedRate = pargs.sampleRate;
		pargs.sampleRate = 80.f;
		XFXSamplerModule* cap = new XFXSamplerModule;
		cap->inputs[XFXSamplerModule::IN_L_INPUT].channels = 1;
		cap->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(1.f, 0);
		cap->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
		cap->params[XFXSamplerModule::FN_REC].setValue(1.f);
		int limit = cap->recordCap(pargs.sampleRate);
		for (int i = 0; i < limit + 50; i++)
			cap->process(pargs);
		fails += samplerFail(cap->store.length(cap->store.active) == limit, "recording stops at the 120 second cap");
		fails += samplerFail(cap->params[XFXSamplerModule::FN_REC].getValue() < 0.5f, "recording turns REC off at the cap");
		fails += samplerFail(cap->recLatched == 0, "recording is not left armed at the cap");
		delete cap;
		pargs.sampleRate = savedRate;
	}
	{
		XFXSamplerModule* rep = new XFXSamplerModule;
		rep->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		rep->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
		rep->sampleRateHeld = 48000;
		for (int i = 0; i < 100; i++)
			rep->store.write(0, i, 0.01f * (float)(i + 1), 0.f);
		rep->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
		rep->process(pargs);
		rep->loopClock = 10.0;
		rep->requestMultiply = 2;
		rep->process(pargs);
		float s0 = 0.f, s99 = 0.f, s100 = 0.f, sr = 0.f;
		rep->store.read(0, 0, s0, sr);
		rep->store.read(0, 99, s99, sr);
		rep->store.read(0, 100, s100, sr);
		fails += samplerFail(rep->store.length(0) == 200, "multiply 2x doubles the buffer");
		fails += samplerFail(std::fabs(s0 - 0.01f) < 1e-4f && std::fabs(s99 - 1.f) < 1e-4f, "multiply leaves the original buffer untouched");
		fails += samplerFail(std::fabs(s100 - 1.f) < 1e-3f, "multiply crossfades the join from the previous sample");
		fails += samplerFail(std::fabs(rep->loopClock - 11.0) < 0.6, "multiply keeps the playhead in the first copy");
		rep->params[XFXSamplerModule::FN_PLAY].setValue(0.f);
		rep->process(pargs);
		rep->drainHistory();
		SamplerEditAction* multAct = rep->takeParked();
		fails += samplerFail(multAct && multAct->name == "XFX Sampler multiply", "instant multiply pushes one history action");
		if (multAct) {
			multAct->applyTo(rep, true);
			rep->process(pargs);
			fails += samplerFail(rep->store.length(0) == 100, "undo of multiply drops the repeated copy");
			multAct->applyTo(rep, false);
			rep->process(pargs);
			fails += samplerFail(rep->store.length(0) == 200, "redo of multiply repeats the copy again");
			delete multAct;
		}
		rep->store.setLength(0, 0);
		for (int i = 0; i < 40; i++)
			rep->store.write(0, i, 0.2f, 0.f);
		rep->sampleRateHeld = 1;
		rep->multiplyLoop(4);
		rep->sampleRateHeld = 48000;
		fails += samplerFail(rep->store.length(0) == 120, "multiply stops at the largest ratio inside the 120 second cap");
		rep->store.setLength(0, 0);
		for (int i = 0; i < 90; i++)
			rep->store.write(0, i, 0.01f * (float)(i + 1), 0.f);
		rep->sampleRateHeld = 48000;
		rep->loopClock = 0.0;
		rep->requestDivide = 3;
		rep->process(pargs);
		fails += samplerFail(rep->store.length(0) == 30, "divide 1/3 keeps a third");
		rep->store.setLength(0, 0);
		for (int i = 0; i < 80; i++)
			rep->store.write(0, i, 0.01f * (float)(i + 1), 0.f);
		rep->loopClock = 50.0;
		rep->drainHistory();
		while (SamplerEditAction* extra = rep->takeParked())
			delete extra;
		rep->requestDivide = 4;
		rep->process(pargs);
		float kept = 0.f;
		rep->store.read(0, 0, kept, sr);
		fails += samplerFail(rep->store.length(0) == 20 && std::fabs(kept - 0.41f) < 1e-3f, "divide 1/4 keeps the quarter under the playhead");
		fails += samplerFail(std::fabs(rep->loopClock - 10.0) < 0.6, "divide keeps the playhead inside the kept quarter");
		rep->drainHistory();
		SamplerEditAction* divAct = rep->takeParked();
		if (divAct) {
			divAct->applyTo(rep, true);
			rep->process(pargs);
			fails += samplerFail(rep->store.length(0) == 80, "undo of divide 1/4 restores the buffer");
			delete divAct;
		}
		delete rep;
	}
	{
		auto runInsert = [&](int engine, int stereo, int sync) {
			const int n = 400;
			auto make = [&]() {
				XFXSamplerModule* m = new XFXSamplerModule;
				m->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
				m->params[XFXSamplerModule::PLAY_ENGINE].setValue((float)engine);
				m->params[XFXSamplerModule::PLAY_SPEED].setValue(1.f);
				m->params[XFXSamplerModule::PLAY_PITCH].setValue(engine == 1 ? 12.f : 0.f);
				m->params[XFXSamplerModule::PLAY_START].setValue(0.f);
				m->params[XFXSamplerModule::PLAY_LENGTH].setValue(1.f);
				m->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
				m->params[XFXSamplerModule::GRAIN_SPRAY].setValue(0.f);
				m->params[XFXSamplerModule::GRAIN_DETUNE].setValue(0.f);
				m->params[XFXSamplerModule::GRAIN_SPREAD].setValue(0.f);
				m->params[XFXSamplerModule::SAMPLE_ATTACK].setValue(0.f);
				m->params[XFXSamplerModule::SAMPLE_RELEASE].setValue(0.f);
				for (int i = 0; i < n; i++) {
					float l = 0.2f * std::sin(2.f * 3.14159265f * (float)i / 40.f);
					float r = stereo ? -0.5f * l : l;
					m->store.write(0, i, l, r);
				}
				m->inputs[XFXSamplerModule::IN_L_INPUT].channels = 1;
				m->inputs[XFXSamplerModule::IN_R_INPUT].channels = stereo ? 1 : 0;
				m->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
				m->outputs[XFXSamplerModule::OUT_R_OUTPUT].channels = 1;
				if (sync) {
					m->inputs[XFXSamplerModule::SYNC_INPUT].channels = 1;
					m->inputs[XFXSamplerModule::SYNC_INPUT].setVoltage(0.f, 0);
					m->tempoLive = 1;
					m->tempoSpb = 200.0;
					m->fitLength.store(4);
				}
				m->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
				return m;
			};
			XFXSamplerModule* ref = make();
			XFXSamplerModule* ins = make();
			const char* eng = engine == 0 ? "OFF" : (engine == 1 ? "RESAMPLE" : "GRANULAR");
			char msg[160];
			for (int i = 0; i < 20; i++) {
				ref->process(pargs);
				ins->process(pargs);
			}
			float maxAbs = 0.f;
			float maxDiff = 0.f;
			for (int i = 0; i < 60; i++) {
				ins->params[XFXSamplerModule::FN_INS].setValue(1.f);
				ins->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(4.f, 0);
				if (stereo)
					ins->inputs[XFXSamplerModule::IN_R_INPUT].setVoltage(-3.f, 0);
				ref->process(pargs);
				ins->process(pargs);
				float a = ins->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
				float b = ref->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
				float ar = ins->outputs[XFXSamplerModule::OUT_R_OUTPUT].getVoltage(0);
				float br = ref->outputs[XFXSamplerModule::OUT_R_OUTPUT].getVoltage(0);
				maxAbs = std::max(maxAbs, std::max(std::fabs(a), std::fabs(ar)));
				maxDiff = std::max(maxDiff, std::max(std::fabs(a - b), std::fabs(ar - br)));
			}
			std::snprintf(msg, sizeof msg, "insert %s %s %s stays with the loop", eng, stereo ? "stereo" : "mono", sync ? "sync" : "free");
			fails += samplerFail(maxDiff < 0.35f, msg);
			ins->params[XFXSamplerModule::FN_INS].setValue(0.f);
			ref->process(pargs);
			ins->process(pargs);
			for (int i = 0; i < 40; i++) {
				ref->process(pargs);
				ins->process(pargs);
				float a = ins->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
				float ar = ins->outputs[XFXSamplerModule::OUT_R_OUTPUT].getVoltage(0);
				maxAbs = std::max(maxAbs, std::max(std::fabs(a), std::fabs(ar)));
			}
			std::snprintf(msg, sizeof msg, "insert %s %s %s does not spike", eng, stereo ? "stereo" : "mono", sync ? "sync" : "free");
			fails += samplerFail(maxAbs < 4.f, msg);
			int at = ins->insertAt;
			int added = 60;
			float midL = 0.f, midR = 0.f;
			int mid = at + added / 2;
			if (mid >= 0 && mid < ins->store.length(0))
				ins->store.read(0, mid, midL, midR);
			std::snprintf(msg, sizeof msg, "insert %s %s %s stores the new audio", eng, stereo ? "stereo" : "mono", sync ? "sync" : "free");
			float expectR = stereo ? -0.6f : 0.8f;
			fails += samplerFail(ins->store.length(0) == n + added && std::fabs(midL - 0.8f) < 0.08f && std::fabs(midR - expectR) < 0.08f, msg);
			if (sync)
				fails += samplerFail(ins->fitMul > 0.2 && ins->fitMul < 0.8, "insert sync test is actually tempo-fit");
			delete ref;
			delete ins;
		};
		for (int engine = 0; engine < 3; engine++) {
			for (int stereo = 0; stereo < 2; stereo++) {
				for (int sync = 0; sync < 2; sync++)
					runInsert(engine, stereo, sync);
			}
		}
	}
	{
		XFXSamplerModule* mult = new XFXSamplerModule;
		for (int i = 0; i < 10; i++)
			mult->store.write(0, i, 0.2f, 0.f);
		mult->multiplyRatio = 3;
		mult->cvAssign[0] = kTargetMultiply;
		mult->inputs[XFXSamplerModule::CV1_INPUT].channels = 1;
		mult->inputs[XFXSamplerModule::CV1_INPUT].setVoltage(0.f, 0);
		mult->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
		mult->process(pargs);
		fails += samplerFail(mult->store.length(0) == 10, "multiply CV waits for a rising edge");
		mult->inputs[XFXSamplerModule::CV1_INPUT].setVoltage(5.f, 0);
		mult->process(pargs);
		fails += samplerFail(mult->store.length(0) == 30, "multiply CV uses the current ratio");
		mult->process(pargs);
		fails += samplerFail(mult->store.length(0) == 30, "multiply CV does not repeat while the gate is held");
		mult->multiplyRatio = 2;
		mult->inputs[XFXSamplerModule::CV1_INPUT].setVoltage(0.f, 0);
		mult->process(pargs);
		mult->inputs[XFXSamplerModule::CV1_INPUT].setVoltage(5.f, 0);
		mult->process(pargs);
		fails += samplerFail(mult->store.length(0) == 60, "multiply CV defaults back to 2x");
		mult->setCvTarget(0, XFXSamplerModule::PLAY_PITCH);
		fails += samplerFail(mult->getCvTarget(0) == XFXSamplerModule::PLAY_PITCH, "the first CV assignment sticks");
		mult->refreshCvPorts();
		fails += samplerFail(mult->inputInfos[XFXSamplerModule::CV1_INPUT]->description == "Play - Pitch", "the CV port shows the assignment that stuck");
		mult->setCvTarget(0, XFXSamplerModule::PLAY_SPEED);
		mult->setCvTarget(0, XFXSamplerModule::PLAY_START);
		fails += samplerFail(mult->getCvTarget(0) == XFXSamplerModule::PLAY_START, "a later CV assignment replaces the previous one");
		mult->setCvTarget(0, kTargetMultiply);
		mult->multiplyRatio = 2;
		mult->inputs[XFXSamplerModule::CV1_INPUT].setVoltage(0.f, 0);
		mult->process(pargs);
		int before = mult->store.length(0);
		mult->inputs[XFXSamplerModule::CV1_INPUT].setVoltage(5.f, 0);
		mult->process(pargs);
		fails += samplerFail(mult->store.length(0) == before * 2, "the audio thread sees a CV target set from the menu path");
		mult->cvAssign[1] = kTargetDivide;
		json_t* saved = mult->dataToJson();
		XFXSamplerModule* loaded = new XFXSamplerModule;
		loaded->dataFromJson(saved);
		fails += samplerFail(loaded->cvAssign[0] == kTargetMultiply && loaded->cvAssign[1] == kTargetDivide, "multiply and divide CV targets round-trip");
		fails += samplerFail(loaded->multiplyRatio == 2, "multiply ratio round-trips");
		json_object_del(saved, "multiplyRatio");
		json_object_del(saved, "afterRecord");
		XFXSamplerModule* old = new XFXSamplerModule;
		old->multiplyRatio = 4;
		old->afterRecord = 2;
		old->dataFromJson(saved);
		fails += samplerFail(old->multiplyRatio == 2 && old->afterRecord == 0, "a patch without the new keys keeps multiply at 2x and after-record at stop");
		fails += samplerFail(old->cvAssign[1] == kTargetDivide, "an older divide CV target still loads");
		json_decref(saved);
		delete old;
		delete loaded;
		delete mult;
	}
	{
		auto recordTake = [&](XFXSamplerModule* m, int samples) {
			m->inputs[XFXSamplerModule::IN_L_INPUT].channels = 1;
			m->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(2.f, 0);
			m->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
			m->params[XFXSamplerModule::FN_REC].setValue(1.f);
			for (int i = 0; i < samples; i++)
				m->process(pargs);
			m->params[XFXSamplerModule::FN_REC].setValue(0.f);
			m->process(pargs);
		};
		XFXSamplerModule* stopped = new XFXSamplerModule;
		stopped->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		stopped->afterRecord = 0;
		recordTake(stopped, 24);
		fails += samplerFail(stopped->params[XFXSamplerModule::FN_PLAY].getValue() < 0.5f && stopped->params[XFXSamplerModule::FN_ODUB].getValue() < 0.5f, "after record stop leaves playback off");
		delete stopped;

		XFXSamplerModule* played = new XFXSamplerModule;
		played->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		played->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		played->afterRecord = 1;
		recordTake(played, 24);
		fails += samplerFail(played->params[XFXSamplerModule::FN_PLAY].getValue() > 0.5f, "after record play starts the new take");
		fails += samplerFail(played->loopClock < 3.0, "after record play starts at the beginning");
		float heard = played->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
		fails += samplerFail(std::fabs(heard) > 0.2f, "after record play is audible");
		double clock = played->loopClock;
		played->process(pargs);
		fails += samplerFail(played->loopClock > clock && played->loopClock < 6.0, "after record play does not restart on the next sample");
		delete played;

		XFXSamplerModule* shot = new XFXSamplerModule;
		shot->params[XFXSamplerModule::PLAY_MODE].setValue(0.f);
		shot->params[XFXSamplerModule::SAMPLE_ATTACK].setValue(0.f);
		shot->params[XFXSamplerModule::SAMPLE_RELEASE].setValue(0.f);
		shot->afterRecord = 1;
		recordTake(shot, 200);
		fails += samplerFail(shot->voices[0].envStage == 1 || shot->voices[0].envStage == 2, "after record play starts a one-shot");
		double progressed = shot->voices[0].played;
		shot->process(pargs);
		fails += samplerFail(shot->voices[0].played > progressed && shot->voices[0].envStage != 0, "a one-shot after record is not triggered twice");
		delete shot;

		XFXSamplerModule* over = new XFXSamplerModule;
		over->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		over->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		over->params[XFXSamplerModule::LOOP_FEEDBACK].setValue(0.f);
		over->afterRecord = 2;
		recordTake(over, 24);
		fails += samplerFail(over->params[XFXSamplerModule::FN_PLAY].getValue() > 0.5f && over->params[XFXSamplerModule::FN_ODUB].getValue() > 0.5f, "after record overdub arms play and overdub");
		fails += samplerFail(over->odubLive == 0, "overdub waits until playback has seeked to the start");
		over->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(5.f, 0);
		over->process(pargs);
		fails += samplerFail(over->odubLive == 1, "overdub starts on the sample after the seek");
		delete over;

		XFXSamplerModule* away = new XFXSamplerModule;
		away->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		away->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		for (int i = 0; i < 80; i++)
			away->store.write(0, i, 0.3f, 0.f);
		away->afterRecord = 1;
		away->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
		away->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
		for (int i = 0; i < 12; i++)
			away->process(pargs);
		double running = away->loopClock;
		away->params[XFXSamplerModule::FN_REC].setValue(1.f);
		away->inputs[XFXSamplerModule::IN_L_INPUT].channels = 1;
		away->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(2.f, 0);
		for (int i = 0; i < 16; i++)
			away->process(pargs);
		fails += samplerFail(away->recAway == 1, "recording while a loop plays uses the other slot");
		away->params[XFXSamplerModule::FN_REC].setValue(0.f);
		away->process(pargs);
		fails += samplerFail(away->store.active == 0 && away->loopClock > running, "after record does not restart the loop that kept playing");
		delete away;

		XFXSamplerModule* quant = new XFXSamplerModule;
		quant->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		quant->afterRecord = 1;
		quant->inputs[XFXSamplerModule::IN_L_INPUT].channels = 1;
		quant->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(2.f, 0);
		quant->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
		quant->params[XFXSamplerModule::FN_REC].setValue(1.f);
		for (int i = 0; i < 30; i++)
			quant->process(pargs);
		quant->params[XFXSamplerModule::LOOP_QUANTIZE].setValue(1.f);
		quant->inputs[XFXSamplerModule::SYNC_INPUT].channels = 1;
		quant->inputs[XFXSamplerModule::SYNC_INPUT].setVoltage(0.f, 0);
		quant->clockPeriod = 1000;
		quant->clockTimer = 100;
		quant->lastSync = 0.f;
		quant->params[XFXSamplerModule::FN_REC].setValue(0.f);
		quant->process(pargs);
		fails += samplerFail(quant->recClosing == 1 && quant->params[XFXSamplerModule::FN_PLAY].getValue() < 0.5f, "quantize holds the take, and play, until the clock");
		for (int i = 0; i < 700; i++)
			quant->process(pargs);
		fails += samplerFail(quant->params[XFXSamplerModule::FN_PLAY].getValue() < 0.5f, "play stays off through the rest of the bar");
		quant->inputs[XFXSamplerModule::SYNC_INPUT].setVoltage(10.f, 0);
		quant->process(pargs);
		fails += samplerFail(quant->recLatched == 0 && quant->params[XFXSamplerModule::FN_PLAY].getValue() > 0.5f, "the clock ends the take and starts playback once");
		delete quant;

		XFXSamplerModule* kept = new XFXSamplerModule;
		kept->afterRecord = 2;
		kept->multiplyRatio = 4;
		json_t* pref = kept->dataToJson();
		XFXSamplerModule* back = new XFXSamplerModule;
		back->dataFromJson(pref);
		fails += samplerFail(back->afterRecord == 2 && back->multiplyRatio == 4, "after record and the multiply ratio are saved");
		json_decref(pref);
		back->onReset({});
		fails += samplerFail(back->afterRecord == 0 && back->multiplyRatio == 2, "reset restores stop and 2x");
		delete back;
		delete kept;
	}
	{
		const int n = 4000;
		auto make = [&](int engine) {
			XFXSamplerModule* m = new XFXSamplerModule;
			for (int i = 0; i < n; i++)
				m->store.write(0, i, 0.0002f * (float)i, 0.f);
			m->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
			m->params[XFXSamplerModule::PLAY_ENGINE].setValue((float)engine);
			m->params[XFXSamplerModule::PLAY_SPEED].setValue(1.f);
			m->params[XFXSamplerModule::PLAY_PITCH].setValue(0.f);
			m->params[XFXSamplerModule::PLAY_START].setValue(0.f);
			m->params[XFXSamplerModule::PLAY_LENGTH].setValue(1.f);
			m->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
			m->params[XFXSamplerModule::GRAIN_SPRAY].setValue(0.f);
			m->params[XFXSamplerModule::GRAIN_DETUNE].setValue(0.f);
			m->params[XFXSamplerModule::GRAIN_SPREAD].setValue(0.f);
			m->params[XFXSamplerModule::SAMPLE_ATTACK].setValue(0.f);
			m->params[XFXSamplerModule::SAMPLE_RELEASE].setValue(0.f);
			m->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
			m->fitLength.store(0);
			return m;
		};
		for (int engine = 0; engine < 3; engine++) {
			const char* eng = engine == 0 ? "OFF" : (engine == 1 ? "RESAMPLE" : "GRANULAR");
			XFXSamplerModule* fixed = make(engine);
			XFXSamplerModule* swept = make(engine);
			fixed->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
			swept->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
			for (int i = 0; i < 1500; i++) {
				fixed->process(pargs);
				swept->process(pargs);
			}
			float maxDiff = 0.f;
			float maxStep = 0.f;
			float prevSwept = swept->playheadNorm.load(std::memory_order_acquire);
			float prevFixed = fixed->playheadNorm.load(std::memory_order_acquire);
			for (int i = 0; i < 200; i++) {
				// Stay well clear of both edges so the loop crossfade is not
				// what is being measured. The playhead remains inside.
				float start = 0.05f * ((float)i / 199.f);
				swept->params[XFXSamplerModule::PLAY_START].setValue(start);
				fixed->process(pargs);
				swept->process(pargs);
				float hs = swept->playheadNorm.load(std::memory_order_acquire);
				float hf = fixed->playheadNorm.load(std::memory_order_acquire);
				maxDiff = std::max(maxDiff, std::fabs(hs - hf));
				float stepS = hs - prevSwept;
				float stepF = hf - prevFixed;
				if (stepS < 0.f)
					stepS += 1.f;
				if (stepF < 0.f)
					stepF += 1.f;
				maxStep = std::max(maxStep, std::fabs(stepS - stepF));
				prevSwept = hs;
				prevFixed = hf;
				if (engine == 0 && i == 199) {
					float shown = hs * (float)n;
					float heard = swept->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0) / (0.0002f * 5.f);
					char msg[120];
					std::snprintf(msg, sizeof msg, "%s start sweep keeps the display on the sounding sample", eng);
					fails += samplerFail(std::fabs(shown - heard) < 3.f, msg);
				}
			}
			char msg[120];
			std::snprintf(msg, sizeof msg, "%s start sweep does not drag the playhead", eng);
			fails += samplerFail(maxDiff < 2.f / (float)n, msg);
			std::snprintf(msg, sizeof msg, "%s start sweep does not click", eng);
			fails += samplerFail(maxStep < 2.f / (float)n, msg);

			XFXSamplerModule* lenSweep = make(engine);
			lenSweep->params[XFXSamplerModule::PLAY_START].setValue(0.2f);
			lenSweep->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
			XFXSamplerModule* lenFixed = make(engine);
			lenFixed->params[XFXSamplerModule::PLAY_START].setValue(0.2f);
			lenFixed->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
			for (int i = 0; i < 200; i++) {
				lenSweep->process(pargs);
				lenFixed->process(pargs);
			}
			maxDiff = 0.f;
			for (int i = 0; i < 100; i++) {
				float lenKnob = 1.f - 0.3f * ((float)i / 99.f);
				lenSweep->params[XFXSamplerModule::PLAY_LENGTH].setValue(lenKnob);
				lenSweep->process(pargs);
				lenFixed->process(pargs);
				float a = lenSweep->playheadNorm.load(std::memory_order_acquire);
				float b = lenFixed->playheadNorm.load(std::memory_order_acquire);
				maxDiff = std::max(maxDiff, std::fabs(a - b));
			}
			std::snprintf(msg, sizeof msg, "%s length sweep does not drag the playhead", eng);
			fails += samplerFail(maxDiff < 2.f / (float)n, msg);
			delete lenSweep;
			delete lenFixed;
			delete fixed;
			delete swept;
		}
		XFXSamplerModule* wrapped = make(0);
		wrapped->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
		for (int i = 0; i < 500; i++)
			wrapped->process(pargs);
		float before = wrapped->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
		wrapped->params[XFXSamplerModule::PLAY_LENGTH].setValue(0.1f);
		float prev = before;
		float maxStep = 0.f;
		for (int i = 0; i < 40; i++) {
			wrapped->process(pargs);
			float y = wrapped->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
			maxStep = std::max(maxStep, std::fabs(y - prev));
			prev = y;
		}
		float at = wrapped->playheadNorm.load(std::memory_order_acquire);
		fails += samplerFail(at < 0.15f, "end moving behind the playhead wraps to start");
		fails += samplerFail(maxStep < 0.08f, "wrapping when end crosses the playhead is crossfaded");
		delete wrapped;

		XFXSamplerModule* sliced = make(0);
		sliced->params[XFXSamplerModule::PLAY_SLICES].setValue(4.f);
		sliced->params[XFXSamplerModule::PLAY_SLICE].setValue(0.f);
		sliced->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
		for (int i = 0; i < 80; i++)
			sliced->process(pargs);
		sliced->params[XFXSamplerModule::PLAY_SLICE].setValue(2.f);
		sliced->process(pargs);
		float head = sliced->playheadNorm.load(std::memory_order_acquire);
		fails += samplerFail(head > 0.45f && head < 0.8f, "a slice jump lands in the selected slice");
		float atJump = sliced->playheadNorm.load(std::memory_order_acquire);
		for (int i = 0; i < 20; i++)
			sliced->process(pargs);
		float later = sliced->playheadNorm.load(std::memory_order_acquire);
		float advanced = later - atJump;
		if (advanced < 0.f)
			advanced += 1.f;
		fails += samplerFail(advanced > 12.f / (float)n && advanced < 28.f / (float)n, "a slice jump then plays at the normal rate");
		delete sliced;
	}

	{
		// Granular one-shot at pitch +24 and speed 0.25 used to wrap the region
		// 16 times, because the scan step included pitch and always wrapped.
		const int region = 4800;
		XFXSamplerModule* shot = new XFXSamplerModule;
		shot->params[XFXSamplerModule::PLAY_MODE].setValue(0.f);
		shot->params[XFXSamplerModule::PLAY_ENGINE].setValue(2.f);
		shot->params[XFXSamplerModule::PLAY_SPEED].setValue(0.25f);
		shot->params[XFXSamplerModule::PLAY_PITCH].setValue(24.f);
		shot->params[XFXSamplerModule::GRAIN_SCAN].setValue(1.f);
		shot->params[XFXSamplerModule::GRAIN_SPRAY].setValue(0.f);
		shot->params[XFXSamplerModule::GRAIN_DETUNE].setValue(0.f);
		shot->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		shot->store.setLength(0, region);
		for (int i = 0; i < region; i++)
			shot->store.write(0, i, 0.0002f * (float)i, 0.0002f * (float)i);
		shot->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
		int wraps = 0;
		double prev = 0.0;
		double peak = 0.0;
		for (int i = 0; i < 8000; i++) {
			shot->process(pargs);
			double pos = shot->voices[0].grainScanPos;
			if (pos + 50.0 < prev)
				wraps++;
			if (pos > peak)
				peak = pos;
			prev = pos;
		}
		float midHead = shot->playheadNorm.load(std::memory_order_acquire);
		int midStage = shot->voices[0].envStage;
		fails += samplerFail(wraps == 0, "granular one-shot at +24 and 0.25x does not wrap");
		fails += samplerFail(peak > 1500.0 && peak < 2800.0, "granular one-shot at +24 and 0.25x is one quarter through");
		fails += samplerFail(midHead > 0.25f && midHead < 0.6f, "granular one-shot playhead matches that pass");
		fails += samplerFail(midStage != 0, "granular one-shot is still playing at the speed rate");
		for (int i = 0; i < 10000; i++) {
			shot->process(pargs);
			double pos = shot->voices[0].grainScanPos;
			if (pos + 50.0 < prev)
				wraps++;
			if (pos > peak)
				peak = pos;
			prev = pos;
		}
		float lateHead = shot->playheadNorm.load(std::memory_order_acquire);
		fails += samplerFail(wraps == 0, "granular one-shot does not wrap on the way to the end");
		fails += samplerFail(lateHead > 0.85f && lateHead <= 1.f, "granular one-shot playhead reaches the end once");
		fails += samplerFail(shot->voices[0].envStage != 0, "granular one-shot has not stopped early");
		for (int i = 0; i < 8000; i++) {
			shot->process(pargs);
			double pos = shot->voices[0].grainScanPos;
			if (pos + 50.0 < prev)
				wraps++;
			if (pos > peak)
				peak = pos;
			prev = pos;
		}
		fails += samplerFail(wraps == 0, "granular one-shot never wraps before it stops");
		fails += samplerFail(peak > (double)region - 80.0, "granular one-shot reaches the end of the region once");
		fails += samplerFail(shot->voices[0].envStage == 0, "granular one-shot stops at the end");
		delete shot;

		// Scan 0 used to be rewritten to 1x. It has to hold the playhead.
		XFXSamplerModule* frozen = new XFXSamplerModule;
		frozen->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		frozen->params[XFXSamplerModule::PLAY_ENGINE].setValue(2.f);
		frozen->params[XFXSamplerModule::PLAY_SPEED].setValue(1.f);
		frozen->params[XFXSamplerModule::GRAIN_SCAN].setValue(0.f);
		frozen->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		frozen->store.setLength(0, region);
		for (int i = 0; i < region; i++)
			frozen->store.write(0, i, 0.0002f * (float)i, 0.f);
		frozen->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
		for (int i = 0; i < 2000; i++)
			frozen->process(pargs);
		double held = frozen->voices[0].grainScanPos;
		float heldHead = frozen->playheadNorm.load(std::memory_order_acquire);
		fails += samplerFail(held < 1.0, "granular scan 0 does not advance the playhead");
		fails += samplerFail(heldHead >= 0.f && heldHead < 0.01f, "granular scan 0 keeps the display at the start");
		delete frozen;

		// Phasor is a direct 0-10 V position. Trim at 0 must not silence it, and
		// Speed or Scan must not walk the playhead off the voltage.
		for (int engine = 0; engine < 3; engine++) {
			const char* eng = engine == 0 ? "OFF" : (engine == 1 ? "RESAMPLE" : "GRANULAR");
			XFXSamplerModule* ph = new XFXSamplerModule;
			ph->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
			ph->params[XFXSamplerModule::PLAY_ENGINE].setValue((float)engine);
			ph->params[XFXSamplerModule::PLAY_SPEED].setValue(1.f);
			ph->params[XFXSamplerModule::GRAIN_SCAN].setValue(1.f);
			ph->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
			ph->params[XFXSamplerModule::CV_ATTEN1].setValue(0.f);
			ph->cvAssign[0] = kTargetPhasor;
			ph->inputs[XFXSamplerModule::CV1_INPUT].channels = 1;
			ph->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
			ph->store.setLength(0, region);
			for (int i = 0; i < region; i++)
				ph->store.write(0, i, 0.0002f * (float)i, 0.0002f * (float)i);
			ph->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
			float volts[3] = {2.5f, 5.f, 7.5f};
			float expect[3] = {0.25f, 0.5f, 0.75f};
			for (int s = 0; s < 3; s++) {
				ph->inputs[XFXSamplerModule::CV1_INPUT].setVoltage(volts[s], 0);
				for (int i = 0; i < 32; i++)
					ph->process(pargs);
				float head = ph->playheadNorm.load(std::memory_order_acquire);
				float out = ph->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
				float shown = head * (float)region;
				float heard = out / (0.0002f * 5.f);
				char msg[140];
				std::snprintf(msg, sizeof msg, "%s phasor %.1f V sets the playhead", eng, volts[s]);
				fails += samplerFail(std::fabs(head - expect[s]) < 0.02f, msg);
				std::snprintf(msg, sizeof msg, "%s phasor audio matches the playhead", eng);
				fails += samplerFail(std::fabs(shown - heard) < 3.f, msg);
			}
			ph->params[XFXSamplerModule::CV_ATTEN1].setValue(1.f);
			ph->inputs[XFXSamplerModule::CV1_INPUT].setVoltage(5.f, 0);
			ph->process(pargs);
			float trimmed = ph->playheadNorm.load(std::memory_order_acquire);
			char msg[140];
			std::snprintf(msg, sizeof msg, "%s phasor ignores the trim knob", eng);
			fails += samplerFail(std::fabs(trimmed - 0.5f) < 0.02f, msg);
			ph->params[XFXSamplerModule::PLAY_SPEED].setValue(0.f);
			ph->params[XFXSamplerModule::GRAIN_SCAN].setValue(0.f);
			ph->params[XFXSamplerModule::CV_ATTEN1].setValue(0.f);
			ph->inputs[XFXSamplerModule::CV1_INPUT].setVoltage(5.f, 0);
			for (int i = 0; i < 64; i++)
				ph->process(pargs);
			float still = ph->playheadNorm.load(std::memory_order_acquire);
			float out = ph->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
			std::snprintf(msg, sizeof msg, "%s phasor scrubs with speed 0 and scan 0", eng);
			fails += samplerFail(std::fabs(still - 0.5f) < 0.02f, msg);
			std::snprintf(msg, sizeof msg, "%s phasor is audible with speed 0 and scan 0", eng);
			fails += samplerFail(std::fabs(out / (0.0002f * 5.f) - still * (float)region) < 3.f, msg);
			delete ph;
		}
	}
	{
		m->params[XFXSamplerModule::PLAY_ENGINE].setValue(0.f);
		const int grainKnobs[] = {
			XFXSamplerModule::GRAIN_SIZE, XFXSamplerModule::GRAIN_DENSITY, XFXSamplerModule::GRAIN_POSITION,
			XFXSamplerModule::GRAIN_SPRAY, XFXSamplerModule::GRAIN_SCAN, XFXSamplerModule::GRAIN_SHAPE,
			XFXSamplerModule::GRAIN_DETUNE, XFXSamplerModule::GRAIN_SPREAD, XFXSamplerModule::GRAIN_BLUR
		};
		for (int id : grainKnobs) {
			std::string desc = m->paramQuantities[id]->getDescription();
			fails += samplerFail(desc == "Change engine to Granular", "grain knob tooltip asks for the Granular engine");
		}
		m->params[XFXSamplerModule::PLAY_ENGINE].setValue(1.f);
		fails += samplerFail(m->paramQuantities[XFXSamplerModule::GRAIN_SCAN]->getDescription() == "Change engine to Granular", "resample still hides the grain tooltip");
		m->params[XFXSamplerModule::PLAY_ENGINE].setValue(2.f);
		std::string scanDesc = m->paramQuantities[XFXSamplerModule::GRAIN_SCAN]->getDescription();
		fails += samplerFail(scanDesc.find("playhead") != std::string::npos, "granular scan tooltip is the normal description");
		fails += samplerFail(m->paramQuantities[XFXSamplerModule::GRAIN_SIZE]->getDescription().find("5 ms") != std::string::npos, "granular size tooltip is the normal description");
		m->params[XFXSamplerModule::PLAY_ENGINE].setValue(0.f);

		auto* recMode = dynamic_cast<SwitchQuantity*>(m->paramQuantities[XFXSamplerModule::LOOP_REC_MODE]);
		fails += samplerFail(recMode && recMode->labels.size() == 3, "record mode has three names");
		fails += samplerFail(recMode && recMode->labels[0] == "New take", "record mode 0 is New take");
		fails += samplerFail(recMode && recMode->labels[1] == "Punch-in", "record mode 1 is Punch-in");
		fails += samplerFail(recMode && recMode->labels[2] == "Dynamic", "record mode 2 is Dynamic");

		ui::Menu* rootMenu = new ui::Menu;
		live->appendContextMenu(rootMenu);
		int slicesMinus = 0;
		int slicesPlus = 0;
		int sliceMinus = 0;
		int slicePlus = 0;
		int slicesAnd = 0;
		for (Widget* child : rootMenu->children) {
			auto* item = dynamic_cast<ui::MenuItem*>(child);
			if (!item || item->text != "Playback")
				continue;
			ui::Menu* sub = item->createChildMenu();
			for (Widget* row : sub->children) {
				auto* mi = dynamic_cast<ui::MenuItem*>(row);
				if (!mi)
					continue;
				if (mi->text == "Slices -")
					slicesMinus++;
				if (mi->text == "Slices +")
					slicesPlus++;
				if (mi->text == "Slice -")
					sliceMinus++;
				if (mi->text == "Slice +")
					slicePlus++;
				if (mi->text == "slices - and +" || mi->text == "Slices - and +")
					slicesAnd++;
			}
			delete sub;
		}
		delete rootMenu;
		fails += samplerFail(slicesMinus == 1 && slicesPlus == 1, "playback menu has one Slices - and one Slices +");
		fails += samplerFail(sliceMinus == 1 && slicePlus == 1, "playback menu has one Slice - and one Slice +");
		fails += samplerFail(slicesAnd == 0, "playback menu has no duplicate slices - and + row");
	}
	{
		XFXSamplerModule* sw = new XFXSamplerModule;
		sw->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		sw->params[XFXSamplerModule::PLAY_SPEED].setValue(0.5f);
		sw->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		sw->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
		const int n = 2000;
		sw->store.setLength(0, n);
		sw->store.setLength(1, n);
		for (int i = 0; i < n; i++) {
			sw->store.write(0, i, 0.2f, 0.2f);
			sw->store.write(1, i, -0.4f, -0.4f);
		}
		sw->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
		for (int i = 0; i < 100; i++)
			sw->process(pargs);
		sw->params[XFXSamplerModule::FN_SWAP].setValue(1.f);
		sw->process(pargs);
		fails += samplerFail(sw->swapArmed == 1, "swap arms while the loop is playing");
		for (int i = 0; i < 2500; i++)
			sw->process(pargs);
		fails += samplerFail(sw->store.active == 0 && sw->swapArmed == 1, "slow loop does not swap before the playhead wraps");
		int guard = 0;
		for (; guard < 3000 && sw->store.active == 0; guard++)
			sw->process(pargs);
		fails += samplerFail(sw->store.active == 1, "slow loop swaps when the playhead wraps");
		fails += samplerFail(sw->params[XFXSamplerModule::FN_SWAP].getValue() < 0.5f, "swap turns off after it fires");

		sw->params[XFXSamplerModule::FN_SWAP].setValue(1.f);
		sw->process(pargs);
		fails += samplerFail(sw->swapArmed == 1, "swap can arm again");
		sw->params[XFXSamplerModule::FN_SWAP].setValue(0.f);
		sw->process(pargs);
		fails += samplerFail(sw->swapArmed == 0, "pressing swap again cancels the pending swap");
		int active = sw->store.active;
		for (int i = 0; i < 5000; i++)
			sw->process(pargs);
		fails += samplerFail(sw->store.active == active, "a cancelled swap does not change buffers");

		LcdCell* cell = new LcdCell;
		cell->module = sw;
		cell->index = 6;
		cell->paramId = XFXSamplerModule::FN_SWAP;
		sw->params[XFXSamplerModule::FN_SWAP].setValue(0.f);
		widget::EventContext ev;
		event::Button click;
		click.context = &ev;
		click.button = GLFW_MOUSE_BUTTON_LEFT;
		click.action = GLFW_PRESS;
		cell->onButton(click);
		fails += samplerFail(sw->params[XFXSamplerModule::FN_SWAP].getValue() > 0.5f, "swap cell turns on");
		click.context = &ev;
		cell->onButton(click);
		fails += samplerFail(sw->params[XFXSamplerModule::FN_SWAP].getValue() < 0.5f, "swap cell turns off");
		delete cell;

		XFXSamplerModule* loop = new XFXSamplerModule;
		loop->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		loop->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		loop->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
		loop->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
		loop->inputs[XFXSamplerModule::GATE_INPUT].channels = 1;
		loop->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
		loop->store.setLength(0, 1000);
		for (int i = 0; i < 1000; i++)
			loop->store.write(0, i, 0.3f, 0.3f);
		for (int i = 0; i < 200; i++)
			loop->process(pargs);
		float looping = std::fabs(loop->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0));
		loop->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(0.f, 0);
		for (int i = 0; i < 80; i++)
			loop->process(pargs);
		float still = std::fabs(loop->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0));
		fails += samplerFail(looping > 0.2f && still > 0.2f, "loop keeps playing when the gate goes low");
		fails += samplerFail(loop->params[XFXSamplerModule::FN_PLAY].getValue() > 0.5f, "gate low does not turn loop play off");
		delete loop;
		delete sw;

		XFXSamplerModule* rec = new XFXSamplerModule;
		Module::ProcessArgs slow = pargs;
		slow.sampleRate = 2.f;
		slow.sampleTime = 0.5f;
		rec->inputs[XFXSamplerModule::IN_L_INPUT].channels = 1;
		rec->params[XFXSamplerModule::LOOP_REC_MODE].setValue(0.f);
		rec->params[XFXSamplerModule::FN_REC].setValue(1.f);
		int cap = rec->recordCap(slow.sampleRate);
		for (int i = 0; i < cap + 40; i++) {
			rec->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(0.2f, 0);
			rec->process(slow);
		}
		fails += samplerFail(rec->store.length(0) <= cap, "recording stops at the 120 second cap");
		fails += samplerFail(rec->params[XFXSamplerModule::FN_REC].getValue() < 0.5f, "recording turns REC off at the cap");
		fails += samplerFail(rec->recOn == 0, "recording clears the REC state at the cap");
		int stopped = rec->store.length(0);
		for (int i = 0; i < 30; i++)
			rec->process(slow);
		fails += samplerFail(rec->store.length(0) == stopped, "recording does not grow after REC turns off");
		delete rec;

		XFXSamplerModule* note = new XFXSamplerModule;
		note->params[XFXSamplerModule::PLAY_MODE].setValue(0.f);
		note->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		note->params[XFXSamplerModule::SAMPLE_ATTACK].setValue(0.35f);
		note->params[XFXSamplerModule::SAMPLE_RELEASE].setValue(0.55f);
		note->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
		note->inputs[XFXSamplerModule::GATE_INPUT].channels = 1;
		note->store.setLength(0, 8000);
		for (int i = 0; i < 8000; i++)
			note->store.write(0, i, 0.4f, 0.4f);
		note->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
		int grew = 0;
		for (; grew < 20000 && note->voices[0].env < 0.95f; grew++)
			note->process(pargs);
		float sustain = std::fabs(note->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0));
		note->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(0.f, 0);
		note->process(pargs);
		note->inputs[XFXSamplerModule::GATE_INPUT].setVoltage(10.f, 0);
		note->process(pargs);
		float overlap = std::fabs(note->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0));
		int releasing = 0;
		for (int c = 1; c < kSamplerVoices; c++) {
			if (note->voices[c].envStage == 3 && note->voices[c].env > 0.5f)
				releasing++;
		}
		fails += samplerFail(grew < 20000 && sustain > 1.f, "the note reaches sustain before the retrigger");
		fails += samplerFail(note->voices[0].env < 0.35f, "the new gate starts a new attack");
		fails += samplerFail(releasing >= 1, "the previous note keeps a release voice");
		fails += samplerFail(overlap > sustain * 0.5f, "retrigger does not cut the release to silence");
		float prev = overlap;
		float maxStep = 0.f;
		for (int i = 0; i < 40; i++) {
			note->process(pargs);
			float y = std::fabs(note->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0));
			maxStep = std::max(maxStep, std::fabs(y - prev));
			prev = y;
		}
		fails += samplerFail(maxStep < 0.35f, "the overlapping release does not click");
		delete note;
	}
	{
		// Crop on a loaded sample must not jump the playhead or restart it.
		XFXSamplerModule* crop = new XFXSamplerModule;
		crop->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		crop->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		crop->params[XFXSamplerModule::PLAY_START].setValue(0.f);
		crop->params[XFXSamplerModule::PLAY_LENGTH].setValue(1.f);
		crop->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
		for (int i = 0; i < 8000; i++) {
			float s = (i >= 1500 && i < 6500) ? 0.4f : 0.f;
			crop->store.write(0, i, s, s);
		}
		crop->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
		for (int i = 0; i < 3000; i++)
			crop->process(pargs);
		double before = crop->voices[0].phase;
		float heard = crop->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
		crop->requestCrop = 1;
		crop->process(pargs);
		float after = crop->outputs[XFXSamplerModule::OUT_L_OUTPUT].getVoltage(0);
		fails += samplerFail(crop->store.length(0) < 7000, "crop shortens a loaded sample");
		fails += samplerFail(std::fabs(after - heard) < 0.25f, "crop does not jump the sounding sample");
		fails += samplerFail(crop->voices[0].phase > 200.0 && crop->voices[0].phase < before, "crop keeps the playhead on the same audio");
		delete crop;
	}
	{
		// Dynamic record while stopped replaces the buffer instead of appending.
		XFXSamplerModule* dyn = new XFXSamplerModule;
		dyn->params[XFXSamplerModule::LOOP_REC_MODE].setValue(2.f);
		dyn->params[XFXSamplerModule::LOOP_THRESHOLD].setValue(0.f);
		dyn->params[XFXSamplerModule::FN_PLAY].setValue(0.f);
		dyn->inputs[XFXSamplerModule::IN_L_INPUT].channels = 1;
		for (int i = 0; i < 4000; i++)
			dyn->store.write(0, i, 0.3f, 0.3f);
		dyn->params[XFXSamplerModule::FN_REC].setValue(1.f);
		for (int i = 0; i < 800; i++) {
			dyn->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(2.f, 0);
			dyn->process(pargs);
		}
		dyn->params[XFXSamplerModule::FN_REC].setValue(0.f);
		for (int i = 0; i < 8; i++)
			dyn->process(pargs);
		int taken = dyn->store.length(0);
		fails += samplerFail(taken > 400 && taken < 2000, "stopped dynamic record replaces the buffer");
		delete dyn;
	}
	{
		XFXSamplerModule* clear = new XFXSamplerModule;
		clear->params[XFXSamplerModule::PLAY_PITCH].setValue(7.f);
		clear->cvAssign[0] = XFXSamplerModule::PLAY_SPEED;
		for (int i = 0; i < 200; i++)
			clear->store.write(0, i, 0.2f, 0.2f);
		clear->requestClear = 1;
		clear->process(pargs);
		fails += samplerFail(clear->store.length(0) < 2, "clear current slot empties the buffer");
		fails += samplerFail(std::fabs(clear->params[XFXSamplerModule::PLAY_PITCH].getValue() - 7.f) < 1e-4f, "clear keeps parameters");
		fails += samplerFail(clear->cvAssign[0] == XFXSamplerModule::PLAY_SPEED, "clear keeps CV mapping");
		clear->store.write(1, 0, 0.2f, 0.2f);
		clear->store.write(1, 1, 0.2f, 0.2f);
		clear->requestClear = 2;
		clear->process(pargs);
		fails += samplerFail(clear->store.length(1) < 2, "clear all buffers empties B");
		delete clear;
	}
	{
		XFXSamplerModule* bg = new XFXSamplerModule;
		bg->bgRecord = 2;
		bg->dynReleaseMs = 100;
		json_t* saved = bg->dataToJson();
		bg->bgRecord = 0;
		bg->dynReleaseMs = 400;
		bg->dataFromJson(saved);
		json_decref(saved);
		fails += samplerFail(bg->bgRecord == 2 && bg->dynReleaseMs == 100, "background record and silence release survive a save");
		bg->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		bg->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		bg->params[XFXSamplerModule::LOOP_REC_MODE].setValue(0.f);
		bg->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
		bg->inputs[XFXSamplerModule::IN_L_INPUT].channels = 1;
		for (int i = 0; i < 2000; i++)
			bg->store.write(0, i, 0.2f, 0.2f);
		bg->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
		for (int i = 0; i < 40; i++)
			bg->process(pargs);
		bg->params[XFXSamplerModule::FN_REC].setValue(1.f);
		for (int i = 0; i < 80; i++) {
			bg->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(1.f, 0);
			bg->process(pargs);
		}
		fails += samplerFail(bg->recBuffer == 0, "same-slot record stays on the playing buffer");
		bg->params[XFXSamplerModule::FN_REC].setValue(0.f);
		delete bg;
	}
	{
		XFXSamplerModule* swap = new XFXSamplerModule;
		swap->bgRecord = 1;
		swap->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		swap->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		swap->params[XFXSamplerModule::LOOP_REC_MODE].setValue(0.f);
		swap->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
		swap->inputs[XFXSamplerModule::IN_L_INPUT].channels = 1;
		for (int i = 0; i < 2000; i++)
			swap->store.write(0, i, 0.2f, 0.2f);
		swap->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
		for (int i = 0; i < 40; i++)
			swap->process(pargs);
		swap->params[XFXSamplerModule::FN_REC].setValue(1.f);
		for (int i = 0; i < 120; i++) {
			swap->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(1.f, 0);
			swap->process(pargs);
		}
		fails += samplerFail(swap->recBuffer == 1 && swap->store.active == 0, "background record writes the other slot");
		swap->params[XFXSamplerModule::FN_REC].setValue(0.f);
		int swapped = 0;
		for (int i = 0; i < 4000 && !swapped; i++) {
			swap->process(pargs);
			if (swap->store.active == 1)
				swapped = 1;
		}
		fails += samplerFail(swapped, "auto-swap brings the new take forward");
		delete swap;
	}
	{
		XFXSamplerModule* gate = new XFXSamplerModule;
		gate->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		gate->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		gate->params[XFXSamplerModule::LOOP_REC_MODE].setValue(2.f);
		gate->params[XFXSamplerModule::LOOP_THRESHOLD].setValue(0.8f);
		gate->params[XFXSamplerModule::LOOP_FEEDBACK].setValue(1.f);
		gate->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
		gate->inputs[XFXSamplerModule::IN_L_INPUT].channels = 1;
		for (int i = 0; i < 2000; i++)
			gate->store.write(0, i, 0.f, 0.f);
		gate->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
		gate->params[XFXSamplerModule::FN_ODUB].setValue(1.f);
		for (int i = 0; i < 80; i++) {
			gate->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(0.f, 0);
			gate->process(pargs);
		}
		float quiet = 0.f, quietR = 0.f;
		gate->store.read(0, 10, quiet, quietR);
		fails += samplerFail(std::fabs(quiet) < 0.01f, "dynamic overdub ignores input under the threshold");
		for (int i = 0; i < 80; i++) {
			gate->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(5.f, 0);
			gate->process(pargs);
		}
		float loud = 0.f;
		for (int i = 0; i < 2000; i++) {
			float l = 0.f, r = 0.f;
			gate->store.read(0, i, l, r);
			if (std::fabs(l) > loud)
				loud = std::fabs(l);
		}
		fails += samplerFail(loud > 0.05f, "dynamic overdub writes input over the threshold");
		delete gate;
	}
	{
		// RESAMPLE loop at Kent's speed. A wrap used to miss the prepared
		// search and run a full alignment inside one sample.
		XFXSamplerModule* spike = new XFXSamplerModule;
		spike->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		spike->params[XFXSamplerModule::PLAY_ENGINE].setValue(1.f);
		spike->params[XFXSamplerModule::LOOP_MIX].setValue(1.f);
		spike->params[XFXSamplerModule::PLAY_SPEED].setValue(0.5413f);
		spike->params[XFXSamplerModule::PLAY_PITCH].setValue(0.f);
		spike->outputs[XFXSamplerModule::OUT_L_OUTPUT].channels = 1;
		const int n = 55434;
		for (int i = 0; i < n; i++) {
			float s = 0.4f * std::sin(2.f * 3.14159265f * 220.f * (float)i / 48000.f);
			spike->store.write(0, i, s, s);
		}
		spike->params[XFXSamplerModule::FN_PLAY].setValue(1.f);
		samplerAlignFullSearchReset();
		for (int i = 0; i < 2000; i++)
			spike->process(pargs);
		double worst = 0.0;
		double sum = 0.0;
		int wraps = 0;
		int worstAt = 0;
		double prev = spike->voices[0].analysis;
		const int steps = 48000 * 6;
		for (int i = 0; i < steps; i++) {
			struct timespec t0, t1;
			clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t0);
			spike->process(pargs);
			clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t1);
			double us = (double)(t1.tv_sec - t0.tv_sec) * 1e6 + (double)(t1.tv_nsec - t0.tv_nsec) / 1e3;
			sum += us;
			if (us > worst) {
				worst = us;
				worstAt = i;
			}
			double now = spike->voices[0].analysis;
			if (now + 1000.0 < prev)
				wraps++;
			prev = now;
		}
		double mean = sum / (double)steps;
		std::printf("resample loop speed 0.5413 wraps %d mean %.1f us worst %.1f us at %d full searches %d\n", wraps, mean, worst, worstAt, samplerAlignFullSearchCount());
		fails += samplerFail(wraps >= 2, "resample loop crosses several wraps at speed 0.5413");
		fails += samplerFail(samplerAlignFullSearchCount() == 0, "resample loop wrap does not run a full alignment search");
		fails += samplerFail(worst < 250.0, "resample loop wrap stays under 250 us");
		spike->params[XFXSamplerModule::FN_ODUB].setValue(1.f);
		spike->inputs[XFXSamplerModule::IN_L_INPUT].channels = 1;
		spike->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(1.f, 0);
		samplerAlignFullSearchReset();
		worst = 0.0;
		for (int i = 0; i < 48000; i++) {
			struct timespec t0, t1;
			clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t0);
			spike->process(pargs);
			clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t1);
			double us = (double)(t1.tv_sec - t0.tv_sec) * 1e6 + (double)(t1.tv_nsec - t0.tv_nsec) / 1e3;
			if (us > worst)
				worst = us;
		}
		std::printf("resample overdub worst %.1f us full searches %d\n", worst, samplerAlignFullSearchCount());
		fails += samplerFail(samplerAlignFullSearchCount() == 0, "overdub into the playing slot does not run a full alignment search");
		fails += samplerFail(worst < 250.0, "overdub into the playing slot stays under 250 us");
		delete spike;
	}
	{
		float recorded = samplerWaveLevel(0.275f, 0.3585f);
		float loaded = samplerWaveLevel(0.95f, 0.95f);
		float quiet = samplerWaveLevel(0.02f, 0.02f);
		fails += samplerFail(recorded > 0.7f && recorded <= 1.f, "a 1.8 V recorded take draws near full height");
		fails += samplerFail(loaded > 0.95f && loaded <= 1.f, "a full-scale WAV draws near full height");
		fails += samplerFail(quiet < 0.25f, "near-silence stays flat on the waveform");
		XFXSamplerModule* wave = new XFXSamplerModule;
		for (int i = 0; i < 4800; i++) {
			float s = 0.3585f * std::sin(2.f * 3.14159265f * 440.f * (float)i / 48000.f);
			wave->store.write(0, i, s, s);
		}
		float peak = 0.f;
		for (int i = 0; i < 4800; i++) {
			float l = 0.f, r = 0.f;
			wave->store.read(0, i, l, r);
			float a = std::fabs(l);
			if (a > peak)
				peak = a;
		}
		fails += samplerFail(peak > 0.35f && peak < 0.37f, "recorded overview peak matches the stored take");
		float cy = 0.f, amp = 0.f;
		samplerWaveBand(55.f, cy, amp);
		fails += samplerFail(cy - amp >= 13.f && cy + amp <= 51.f, "a full peak stays below the caption and above the frame");
		delete wave;
	}
	releaseSamplerWidget(live);
	delete preview;
	delete m2;
	delete loop;
	delete reloaded;
	delete plugin;
	contextSet(previous);
	if (!fails)
		std::printf("sampler buffers, looper, and engines ok\n");
	return fails;
}

int samplerCheckLeaks() {
	Module::ProcessArgs args;
	args.sampleRate = 48000.f;
	args.sampleTime = 1.f / 48000.f;
	for (int n = 0; n < 4; n++) {
		XFXSamplerModule* m = new XFXSamplerModule;
		m->params[XFXSamplerModule::PLAY_MODE].setValue(2.f);
		m->params[XFXSamplerModule::FN_REC].setValue(1.f);
		m->inputs[XFXSamplerModule::IN_L_INPUT].channels = 1;
		for (int i = 0; i < 64; i++) {
			m->inputs[XFXSamplerModule::IN_L_INPUT].setVoltage(0.2f, 0);
			m->process(args);
		}
		m->params[XFXSamplerModule::FN_REC].setValue(0.f);
		json_t* saved = m->dataToJson();
		m->dataFromJson(saved);
		json_decref(saved);
		m->store.publishSave(0, 48000, "/tmp/xfx-sampler-leak.wav");
		delete m;
	}
	std::printf("sampler construct/destruct ok\n");
	return 0;
}

#endif
