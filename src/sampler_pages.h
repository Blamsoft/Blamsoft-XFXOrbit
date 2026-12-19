#pragma once
#include <atomic>
#include <mutex>
#include <stdint.h>
#include <thread>
#include <vector>

// Paged stereo buffers. A page is 16384 frames. The page table addresses
// 120 seconds at 96 kHz. The constructor primes a spare pool, and a worker
// thread keeps at least 24 spare pages. process() never allocates: a write
// only pops a page the worker already made, and copy-on-write does the same.

static const int kPageFrames = 16384;
static const int kMaxPages = 704;
static const int kPagePool = 2048;
static const int kPageQueue = 4096;
static const int kRecordCapFrames = 11520000;
static const int kEnvBlock = 64;
static const int kEnvBlocks = (kRecordCapFrames + kEnvBlock - 1) / kEnvBlock;

struct SamplerPage {
	float* left;
	float* right;
	std::atomic<int> refs;
	SamplerPage() : left(0), right(0), refs(0) {}
};

struct SamplerTable {
	SamplerPage* pages[kMaxPages];
	int frames;
	SamplerTable() : frames(0) {
		for (int i = 0; i < kMaxPages; i++)
			pages[i] = 0;
	}
};

// Logical view of an insert: head, then the inserted audio, then the tail.
// The worker flattens this into a contiguous table. Playback uses it immediately.
struct SamplerInsert {
	int on;
	int head;
	int added;
	int src;
	int base;
	SamplerInsert() : on(0), head(0), added(0), src(0), base(0) {}
};

// A finished buffer handed to the audio thread. Pages are private unless pooled.
struct SamplerTake {
	SamplerTable table;
	SamplerPage* owned[kMaxPages];
	int ownedCount;
	int buffer;
	int pooled;
	int flatten;
	int keep;
	unsigned gen;
	SamplerTake() : ownedCount(0), buffer(0), pooled(0), flatten(0), keep(0), gen(0) {
		for (int i = 0; i < kMaxPages; i++)
			owned[i] = 0;
	}
};

// Retained page table for a background WAV save. The audio thread releases it.
struct SamplerSnapshot {
	SamplerTable table;
	int origin;
	SamplerInsert map;
	int frames;
	int sampleRate;
	char path[512];
	SamplerSnapshot() : origin(0), frames(0), sampleRate(48000) { path[0] = 0; }
};

struct SamplerStore {
	SamplerTable buf[2];
	int active;
	SamplerPage* pool[kPagePool];
	std::atomic<int> poolFill;
	SamplerPage* spareSlots[kPageQueue];
	std::atomic<unsigned> spareHead;
	std::atomic<unsigned> spareTail;
	SamplerPage* garbageSlots[kPageQueue];
	std::atomic<unsigned> garbageHead;
	std::atomic<unsigned> garbageTail;
	std::atomic<int> stop;
	std::atomic<int> allocsInProcess;
	std::thread worker;
	char status[32];
	int origin[2];
	SamplerInsert insertMap[2];
	// Set while a Rack history restore is queued, so installing that take
	// does not record another edit.
	std::atomic<int> skipEditHistory;
	std::atomic<SamplerTake*> loadSlot[2];
	std::atomic<SamplerTake*> flattenInbox;
	std::atomic<unsigned> gen[2];
	std::atomic<int> dirty[2];
	std::atomic<int> inProcess;
	SamplerSnapshot snapPool[2];
	std::atomic<int> snapBusy[2];
	std::atomic<int> savesFinished;
	SamplerTake* discardSlots[256];
	std::atomic<unsigned> discardHead;
	std::atomic<unsigned> discardTail;
	std::atomic<int> flattenRequest;
	std::atomic<SamplerSnapshot*> saveInbox;
	std::atomic<SamplerSnapshot*> saveRelease;
	std::vector<SamplerPage*> extraOwned;
	// Every page createPage returns. Destroying a take removes its pages.
	// The destructor frees whatever is still here, including pages write()
	// made after the spare pool was empty. Those used to sit only in the
	// table and then the garbage queue, which the destructor never walked.
	std::mutex pageMu;
	std::vector<SamplerPage*> createdPages;
	float* envPeak[2];
	int envBlocksN[2];
	int envSeq[2];
	float envLevel[2];
	float envAtk;
	float envRel;
	float envRate;
	std::atomic<int> envDirty[2];

	SamplerStore();
	~SamplerStore();
	SamplerStore(const SamplerStore&) = delete;
	SamplerStore& operator=(const SamplerStore&) = delete;

	void clear(int buffer);
	int length(int buffer) const { return buf[buffer].frames; }
	void read(int buffer, int frame, float& l, float& r) const;
	bool write(int buffer, int frame, float l, float r);
	void setLength(int buffer, int frames);
	void setOrigin(int buffer, int value);
	void armInsert(int buffer, int head, int added, int src, int base);
	void clearInsert(int buffer);
	int physical(int buffer, int logical) const;
	void installTake(SamplerTake* take);
	void installFlatten(SamplerTake* take);
	void serviceHandoff();
	void publishSave(int buffer, int sampleRate, const char* path);
	void bump(int buffer);
	void queueDiscard(SamplerTake* take);
	// Retain the live table so a later write copies the page instead of
	// changing this snapshot. No allocation.
	void holdBuffer(SamplerTable& dst, int& originOut, SamplerInsert& mapOut, int buffer);
	void dropHeld(SamplerTable& table);
	void readHeld(const SamplerTable& table, int origin, const SamplerInsert& map, int frame, float& l, float& r) const;
	int spareCount() const;
	void stopWorker();
	void envSetRate(float sr);
	void envInvalidate(int buffer);
	// Max follower level over logical frames [frame0, frame1). A table lookup.
	float envMax(int buffer, int frame0, int frame1) const;
	void beginAudio();
	void endAudio();
	SamplerPage* popSpare();
	void pushGarbage(SamplerPage* page);
	void forgetPage(SamplerPage* page);

private:
	void workerMain();
	void pushSpare(SamplerPage* page);
	void envCoeffs();
	void envReset(int buffer);
	void envFeed(int buffer, int frame, float l, float r);
	void envRebuild(int buffer);
	SamplerPage* popGarbage();
	SamplerPage* createPage();
	void setStatus(const char* text);
	void releaseUnused(int buffer);
	void readPhysical(const SamplerTable& table, int frame, float& l, float& r) const;
	SamplerTake* buildFlatten(int buffer);
};

inline int SamplerStore::physical(int buffer, int logical) const {
	const SamplerInsert& map = insertMap[buffer];
	if (map.on) {
		if (logical < map.head)
			return map.base + logical;
		if (logical < map.head + map.added)
			return map.src + (logical - map.head);
		return map.base + map.head + (logical - map.head - map.added);
	}
	return origin[buffer] + logical;
}

inline void SamplerStore::readPhysical(const SamplerTable& table, int frame, float& l, float& r) const {
	l = 0.f;
	r = 0.f;
	if (frame < 0)
		return;
	int pageIndex = frame / kPageFrames;
	int offset = frame - pageIndex * kPageFrames;
	if (pageIndex < 0 || pageIndex >= kMaxPages)
		return;
	SamplerPage* page = table.pages[pageIndex];
	if (!page)
		return;
	l = page->left[offset];
	r = page->right[offset];
}

inline void SamplerStore::read(int buffer, int frame, float& l, float& r) const {
	l = 0.f;
	r = 0.f;
	if (buffer < 0 || buffer > 1 || frame < 0 || frame >= buf[buffer].frames)
		return;
	readPhysical(buf[buffer], physical(buffer, frame), l, r);
}
