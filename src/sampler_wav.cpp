#include "sampler_wav.h"
#define DR_WAV_IMPLEMENTATION
#include "dr_wav.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <new>
#include <vector>

static float sinc8(float x) {
	if (x < 0.f)
		x = -x;
	if (x >= 4.f)
		return 0.f;
	if (x < 1e-6f)
		return 1.f;
	float s = std::sin(3.14159265358979323846f * x) / (3.14159265358979323846f * x);
	float w = 0.5f + 0.5f * std::cos(3.14159265358979323846f * x / 4.f);
	return s * w;
}

bool samplerWavWriteFile(const float* interleaved, int frames, int channels, int sampleRate, const char* path) {
	if (!interleaved || frames < 1 || channels < 1 || !path)
		return false;
	drwav_data_format format;
	format.container = drwav_container_riff;
	format.format = DR_WAVE_FORMAT_IEEE_FLOAT;
	format.channels = (drwav_uint32)channels;
	format.sampleRate = (drwav_uint32)sampleRate;
	format.bitsPerSample = 32;
	drwav wav;
	if (!drwav_init_file_write(&wav, path, &format))
		return false;
	drwav_uint64 written = drwav_write(&wav, (drwav_uint64)frames * (drwav_uint64)channels, interleaved);
	drwav_uninit(&wav);
	return written == (drwav_uint64)frames * (drwav_uint64)channels;
}

bool samplerWavReadFile(const char* path, float* interleaved, int maxFrames, int* frames, int* channels, int* sampleRate) {
	drwav wav;
	if (!drwav_init_file(&wav, path))
		return false;
	drwav_uint64 ch = wav.channels ? wav.channels : 1;
	drwav_uint64 total = wav.totalSampleCount;
	drwav_uint64 frameCount = total / ch;
	if (frameCount > (drwav_uint64)maxFrames)
		frameCount = (drwav_uint64)maxFrames;
	drwav_uint64 got = drwav_read_f32(&wav, frameCount * ch, interleaved);
	if (frames)
		*frames = (int)(got / ch);
	if (channels)
		*channels = (int)ch;
	if (sampleRate)
		*sampleRate = (int)wav.sampleRate;
	drwav_uninit(&wav);
	return got > 0;
}

void samplerResampleVectors(std::vector<float>& left, std::vector<float>& right, int fromRate, int toRate) {
	int frames = (int)left.size();
	if (frames < 2 || fromRate < 1 || toRate < 1 || fromRate == toRate)
		return;
	double ratio = (double)fromRate / (double)toRate;
	int outFrames = (int)((double)frames * (double)toRate / (double)fromRate);
	if (outFrames < 2)
		outFrames = 2;
	std::vector<float> outL((size_t)outFrames);
	std::vector<float> outR((size_t)outFrames);
	for (int i = 0; i < outFrames; i++) {
		double src = (double)i * ratio;
		int i0 = (int)src;
		float frac = (float)(src - (double)i0);
		float l = 0.f;
		float r = 0.f;
		float wsum = 0.f;
		for (int t = -3; t <= 4; t++) {
			int index = i0 + t;
			if (index < 0)
				index = 0;
			if (index >= frames)
				index = frames - 1;
			float w = sinc8(frac - (float)t);
			l += left[(size_t)index] * w;
			r += right[(size_t)index] * w;
			wsum += w;
		}
		if (wsum != 0.f) {
			l /= wsum;
			r /= wsum;
		}
		outL[(size_t)i] = l;
		outR[(size_t)i] = r;
	}
	left.swap(outL);
	right.swap(outR);
}

bool samplerDecodeWav(const char* path, int hostRate, int capFrames, std::vector<float>& left, std::vector<float>& right) {
	left.clear();
	right.clear();
	drwav wav;
	if (!drwav_init_file(&wav, path))
		return false;
	int ch = (int)wav.channels;
	if (ch < 1)
		ch = 1;
	int fileRate = (int)wav.sampleRate;
	// The read buffer is want frames times every channel. A fixed 8192-float
	// stack buffer overflows as soon as a file has more than two channels.
	int want = 8192 / ch;
	if (want < 1)
		want = 1;
	std::vector<float> block((size_t)want * (size_t)ch);
	for (;;) {
		drwav_uint64 got = drwav_read_f32(&wav, (drwav_uint64)want * (drwav_uint64)ch, block.data());
		if (got == 0)
			break;
		drwav_uint64 frames = got / (drwav_uint64)ch;
		for (drwav_uint64 i = 0; i < frames; i++) {
			float l = block[(size_t)i * (size_t)ch];
			float r = ch > 1 ? block[(size_t)i * (size_t)ch + 1] : l;
			left.push_back(l);
			right.push_back(r);
		}
	}
	drwav_uninit(&wav);
	if (left.empty())
		return false;
	// Resample the whole file first, then apply the 120 second cap in host time.
	if (hostRate > 0 && fileRate > 0 && hostRate != fileRate)
		samplerResampleVectors(left, right, fileRate, hostRate);
	if (capFrames > 0 && (int)left.size() > capFrames) {
		left.resize((size_t)capFrames);
		right.resize((size_t)capFrames);
	}
	return true;
}

static SamplerPage* allocPrivate() {
	float* l = new (std::nothrow) float[kPageFrames];
	float* r = new (std::nothrow) float[kPageFrames];
	if (!l || !r) {
		delete[] l;
		delete[] r;
		return 0;
	}
	SamplerPage* page = new (std::nothrow) SamplerPage();
	if (!page) {
		delete[] l;
		delete[] r;
		return 0;
	}
	page->left = l;
	page->right = r;
	page->refs.store(1);
	std::memset(l, 0, sizeof(float) * kPageFrames);
	std::memset(r, 0, sizeof(float) * kPageFrames);
	return page;
}

SamplerTake* samplerTakeFromFrames(int buffer, const std::vector<float>& left, const std::vector<float>& right) {
	SamplerTake* take = new SamplerTake();
	take->buffer = buffer;
	take->pooled = 0;
	int frames = (int)left.size();
	if ((int)right.size() < frames)
		frames = (int)right.size();
	take->table.frames = frames;
	for (int i = 0; i < frames; i++) {
		int pageIndex = i / kPageFrames;
		int offset = i - pageIndex * kPageFrames;
		if (pageIndex >= kMaxPages)
			break;
		if (!take->table.pages[pageIndex]) {
			SamplerPage* page = allocPrivate();
			if (!page) {
				for (int p = 0; p < take->ownedCount; p++) {
					delete[] take->owned[p]->left;
					delete[] take->owned[p]->right;
					delete take->owned[p];
				}
				delete take;
				return 0;
			}
			take->table.pages[pageIndex] = page;
			take->owned[take->ownedCount++] = page;
		}
		take->table.pages[pageIndex]->left[offset] = left[(size_t)i];
		take->table.pages[pageIndex]->right[offset] = right[(size_t)i];
	}
	return take;
}

static void mapSnapshot(const SamplerSnapshot& snap, int logical, int& physical) {
	const SamplerInsert& map = snap.map;
	if (map.on) {
		if (logical < map.head)
			physical = map.base + logical;
		else if (logical < map.head + map.added)
			physical = map.src + (logical - map.head);
		else
			physical = map.base + map.head + (logical - map.head - map.added);
	}
	else {
		physical = snap.origin + logical;
	}
}

bool samplerWriteSnapshot(const SamplerSnapshot& snap) {
	if (!snap.path[0] || snap.frames < 1)
		return false;
	drwav_data_format format;
	format.container = drwav_container_riff;
	format.format = DR_WAVE_FORMAT_IEEE_FLOAT;
	format.channels = 2;
	format.sampleRate = (drwav_uint32)snap.sampleRate;
	format.bitsPerSample = 32;
	drwav wav;
	if (!drwav_init_file_write(&wav, snap.path, &format))
		return false;
	float chunk[8192];
	int done = 0;
	bool ok = true;
	while (done < snap.frames) {
		int n = snap.frames - done;
		if (n > 4096)
			n = 4096;
		for (int i = 0; i < n; i++) {
			int physical = 0;
			mapSnapshot(snap, done + i, physical);
			int pageIndex = physical / kPageFrames;
			int offset = physical - pageIndex * kPageFrames;
			float l = 0.f;
			float r = 0.f;
			if (pageIndex >= 0 && pageIndex < kMaxPages && snap.table.pages[pageIndex]) {
				l = snap.table.pages[pageIndex]->left[offset];
				r = snap.table.pages[pageIndex]->right[offset];
			}
			chunk[i * 2] = l;
			chunk[i * 2 + 1] = r;
		}
		drwav_uint64 wrote = drwav_write(&wav, (drwav_uint64)n * 2, chunk);
		if (wrote != (drwav_uint64)n * 2) {
			ok = false;
			break;
		}
		done += n;
	}
	drwav_uninit(&wav);
	return ok;
}

bool samplerStoreSaveWav(SamplerStore& store, int buffer, int sampleRate, const char* path) {
	int frames = store.length(buffer);
	if (frames < 1 || !path)
		return false;
	std::vector<float> interleaved((size_t)frames * 2);
	for (int i = 0; i < frames; i++) {
		float l, r;
		store.read(buffer, i, l, r);
		interleaved[(size_t)i * 2] = l;
		interleaved[(size_t)i * 2 + 1] = r;
	}
	return samplerWavWriteFile(interleaved.data(), frames, 2, sampleRate, path);
}

bool samplerStoreLoadWav(SamplerStore& store, int buffer, const char* path, int hostRate) {
	std::vector<float> left;
	std::vector<float> right;
	int cap = kRecordCapFrames;
	if (hostRate > 0) {
		int seconds = (int)(120.0 * (double)hostRate);
		if (seconds < cap)
			cap = seconds;
	}
	if (!samplerDecodeWav(path, hostRate, cap, left, right))
		return false;
	store.clearInsert(buffer);
	store.setOrigin(buffer, 0);
	store.setLength(buffer, 0);
	for (int i = 0; i < (int)left.size(); i++) {
		if (!store.write(buffer, i, left[(size_t)i], right[(size_t)i]))
			return false;
	}
	return true;
}

void samplerResample(SamplerStore& store, int buffer, int fromRate, int toRate) {
	int frames = store.length(buffer);
	if (frames < 2 || fromRate < 1 || toRate < 1 || fromRate == toRate)
		return;
	std::vector<float> left((size_t)frames);
	std::vector<float> right((size_t)frames);
	for (int i = 0; i < frames; i++)
		store.read(buffer, i, left[i], right[i]);
	samplerResampleVectors(left, right, fromRate, toRate);
	if ((int)left.size() > kRecordCapFrames) {
		left.resize(kRecordCapFrames);
		right.resize(kRecordCapFrames);
	}
	store.clearInsert(buffer);
	store.setOrigin(buffer, 0);
	store.setLength(buffer, 0);
	for (int i = 0; i < (int)left.size(); i++)
		store.write(buffer, i, left[(size_t)i], right[(size_t)i]);
}
