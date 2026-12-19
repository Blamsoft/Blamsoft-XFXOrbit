#include "sampler_pages.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>

static void destroyTake(SamplerStore* store, SamplerTake* take);
static void retireTake(SamplerStore* store, SamplerTake* take);
static void releaseTable(SamplerStore* store, SamplerTable& table);

static void zeroPage(SamplerPage* page) {
	std::memset(page->left, 0, sizeof(float) * kPageFrames);
	std::memset(page->right, 0, sizeof(float) * kPageFrames);
}

struct StoreRegistry {
	SamplerStore* stores[64];
	int count;
	std::mutex mu;
	StoreRegistry() : count(0) {
		for (int i = 0; i < 64; i++)
			stores[i] = 0;
	}
};

static StoreRegistry& storeRegistry() {
	static StoreRegistry registry;
	return registry;
}

static void stopRegisteredStores() {
	StoreRegistry& registry = storeRegistry();
	SamplerStore* copy[64];
	int n = 0;
	{
		std::lock_guard<std::mutex> lock(registry.mu);
		n = registry.count;
		for (int i = 0; i < n; i++)
			copy[i] = registry.stores[i];
	}
	for (int i = 0; i < n; i++) {
		if (copy[i])
			copy[i]->stopWorker();
	}
}

static void registerStore(SamplerStore* store) {
	StoreRegistry& registry = storeRegistry();
	std::lock_guard<std::mutex> lock(registry.mu);
	static bool armed = false;
	if (!armed) {
		::atexit(stopRegisteredStores);
		armed = true;
	}
	if (registry.count < 64)
		registry.stores[registry.count++] = store;
}

static void unregisterStore(SamplerStore* store) {
	StoreRegistry& registry = storeRegistry();
	std::lock_guard<std::mutex> lock(registry.mu);
	for (int i = 0; i < registry.count; i++) {
		if (registry.stores[i] != store)
			continue;
		registry.stores[i] = registry.stores[registry.count - 1];
		registry.stores[registry.count - 1] = 0;
		registry.count--;
		return;
	}
}

void SamplerStore::setStatus(const char* text) {
	std::snprintf(status, sizeof(status), "%s", text ? text : "");
}

static int& audioThreadFlag() {
	static thread_local int flag = 0;
	return flag;
}

void SamplerStore::beginAudio() { audioThreadFlag() = 1; }
void SamplerStore::endAudio() { audioThreadFlag() = 0; }

SamplerPage* SamplerStore::createPage() {
	// The audio thread must not allocate. The worker and file load may.
	if (audioThreadFlag()) {
		allocsInProcess.fetch_add(1);
		setStatus("NO MEMORY");
		return 0;
	}
	float* left = new (std::nothrow) float[kPageFrames];
	float* right = new (std::nothrow) float[kPageFrames];
	if (!left || !right) {
		delete[] left;
		delete[] right;
		setStatus("NO MEMORY");
		return 0;
	}
	SamplerPage* page = new (std::nothrow) SamplerPage();
	if (!page) {
		delete[] left;
		delete[] right;
		setStatus("NO MEMORY");
		return 0;
	}
	page->left = left;
	page->right = right;
	page->refs.store(0);
	zeroPage(page);
	std::lock_guard<std::mutex> lock(pageMu);
	createdPages.push_back(page);
	return page;
}

void SamplerStore::forgetPage(SamplerPage* page) {
	if (!page)
		return;
	std::lock_guard<std::mutex> lock(pageMu);
	for (size_t i = 0; i < createdPages.size(); i++) {
		if (createdPages[i] != page)
			continue;
		createdPages[i] = createdPages.back();
		createdPages.pop_back();
		return;
	}
}

SamplerStore::SamplerStore()
	: active(0), poolFill(0), spareHead(0), spareTail(0), garbageHead(0), garbageTail(0), stop(0), allocsInProcess(0), flattenInbox(0), flattenRequest(-1), saveInbox(0), saveRelease(0), skipEditHistory(0) {
	loadSlot[0].store(0);
	loadSlot[1].store(0);
	gen[0].store(0);
	gen[1].store(0);
	dirty[0].store(0);
	dirty[1].store(0);
	inProcess.store(0);
	snapBusy[0].store(0);
	snapBusy[1].store(0);
	savesFinished.store(0);
	discardHead.store(0);
	discardTail.store(0);
	for (int i = 0; i < 256; i++)
		discardSlots[i] = 0;
	extraOwned.reserve(kPagePool);
	for (int b = 0; b < 2; b++) {
		origin[b] = 0;
		envPeak[b] = new float[kEnvBlocks];
		std::memset(envPeak[b], 0, sizeof(float) * kEnvBlocks);
		envBlocksN[b] = 0;
		envSeq[b] = -1;
		envLevel[b] = 0.f;
		envDirty[b].store(0);
	}
	envRate = 48000.f;
	envCoeffs();
	status[0] = 0;
	for (int i = 0; i < kPagePool; i++)
		pool[i] = 0;
	for (int i = 0; i < kPageQueue; i++) {
		spareSlots[i] = 0;
		garbageSlots[i] = 0;
	}
	int primed = 0;
	for (int i = 0; i < 32; i++) {
		SamplerPage* page = createPage();
		if (!page)
			break;
		pool[primed] = page;
		spareSlots[primed] = page;
		primed++;
	}
	poolFill.store(primed);
	spareTail.store((unsigned)primed);
	registerStore(this);
	worker = std::thread(&SamplerStore::workerMain, this);
}

void SamplerStore::stopWorker() {
	stop.store(1);
	if (worker.joinable())
		worker.join();
}

SamplerStore::~SamplerStore() {
	stopWorker();
	unregisterStore(this);
	// Release every table while the pages are still alive. A pending save
	// snapshot shares those pages; freeing the pool first is a use-after-free.
	for (int b = 0; b < 2; b++)
		releaseTable(this, buf[b]);
	SamplerSnapshot* save = saveInbox.exchange(0);
	if (save)
		releaseTable(this, save->table);
	save = saveRelease.exchange(0);
	if (save)
		releaseTable(this, save->table);
	for (;;) {
		unsigned head = discardHead.load();
		unsigned tail = discardTail.load();
		if (head == tail)
			break;
		SamplerTake* take = discardSlots[head & 255];
		discardHead.store(head + 1);
		retireTake(this, take);
	}
	destroyTake(this, loadSlot[0].exchange(0));
	destroyTake(this, loadSlot[1].exchange(0));
	destroyTake(this, flattenInbox.exchange(0));
	// Pool and extraOwned pages were registered in createPage. Free that
	// list once. Takes destroyed above have already removed their pages.
	std::vector<SamplerPage*> leftover;
	{
		std::lock_guard<std::mutex> lock(pageMu);
		leftover.swap(createdPages);
	}
	for (size_t i = 0; i < leftover.size(); i++) {
		SamplerPage* page = leftover[i];
		if (!page)
			continue;
		delete[] page->left;
		delete[] page->right;
		delete page;
	}
	delete[] envPeak[0];
	delete[] envPeak[1];
	envPeak[0] = 0;
	envPeak[1] = 0;
}

void SamplerStore::workerMain() {
	while (!stop.load()) {
		for (;;) {
			unsigned head = discardHead.load();
			unsigned tail = discardTail.load();
			if (head == tail)
				break;
			SamplerTake* take = discardSlots[head & 255];
			discardHead.store(head + 1);
			retireTake(this, take);
		}
		for (;;) {
			SamplerPage* page = popGarbage();
			if (!page)
				break;
			page->refs.store(0);
			pushSpare(page);
		}
		unsigned head = spareHead.load();
		unsigned tail = spareTail.load();
		int available = (int)(tail - head);
		int filled = poolFill.load();
		if (available < 24 && filled < kPagePool) {
			SamplerPage* page = createPage();
			if (page) {
				pool[filled] = page;
				poolFill.store(filled + 1);
				pushSpare(page);
			}
		}
		int flattenBuffer = flattenRequest.exchange(-1);
		if (flattenBuffer >= 0) {
			SamplerTake* take = buildFlatten(flattenBuffer);
			if (take) {
				SamplerTake* expected = 0;
				if (!flattenInbox.compare_exchange_strong(expected, take)) {
					flattenRequest.store(flattenBuffer);
					destroyTake(this, take);
				}
			}
		}
		for (int b = 0; b < 2; b++) {
			if (envDirty[b].load())
				envRebuild(b);
		}
		std::this_thread::sleep_for(std::chrono::milliseconds(10));
	}
}

int SamplerStore::spareCount() const {
	unsigned head = spareHead.load();
	unsigned tail = spareTail.load();
	return (int)(tail - head);
}

SamplerPage* SamplerStore::popSpare() {
	unsigned head = spareHead.load();
	unsigned tail = spareTail.load();
	if (head == tail)
		return 0;
	SamplerPage* page = spareSlots[head & (kPageQueue - 1)];
	spareHead.store(head + 1);
	return page;
}

void SamplerStore::pushSpare(SamplerPage* page) {
	if (!page)
		return;
	unsigned tail = spareTail.load();
	unsigned head = spareHead.load();
	if (tail - head >= kPageQueue - 1)
		return;
	spareSlots[tail & (kPageQueue - 1)] = page;
	spareTail.store(tail + 1);
}

void SamplerStore::pushGarbage(SamplerPage* page) {
	if (!page)
		return;
	unsigned tail = garbageTail.load();
	unsigned head = garbageHead.load();
	if (tail - head >= kPageQueue - 1)
		return;
	garbageSlots[tail & (kPageQueue - 1)] = page;
	garbageTail.store(tail + 1);
}

SamplerPage* SamplerStore::popGarbage() {
	unsigned head = garbageHead.load();
	unsigned tail = garbageTail.load();
	if (head == tail)
		return 0;
	SamplerPage* page = garbageSlots[head & (kPageQueue - 1)];
	garbageHead.store(head + 1);
	return page;
}

static void retainTable(SamplerTable& table) {
	for (int i = 0; i < kMaxPages; i++) {
		if (table.pages[i])
			table.pages[i]->refs.fetch_add(1);
	}
}

static void releaseTable(SamplerStore* store, SamplerTable& table) {
	for (int i = 0; i < kMaxPages; i++) {
		SamplerPage* page = table.pages[i];
		table.pages[i] = 0;
		if (!page)
			continue;
		int previous = page->refs.fetch_sub(1);
		if (previous <= 1)
			store->pushGarbage(page);
	}
	table.frames = 0;
}

void SamplerStore::clear(int buffer) {
	if (buffer < 0 || buffer > 1)
		return;
	releaseTable(this, buf[buffer]);
	origin[buffer] = 0;
	insertMap[buffer] = SamplerInsert();
	dirty[buffer].store(1);
	bump(buffer);
	envReset(buffer);
}

bool SamplerStore::write(int buffer, int frame, float l, float r) {
	if (buffer < 0 || buffer > 1 || frame < 0)
		return false;
	int slot = physical(buffer, frame);
	if (slot < 0 || slot >= kMaxPages * kPageFrames)
		return false;
	int pageIndex = slot / kPageFrames;
	int offset = slot - pageIndex * kPageFrames;
	SamplerPage* page = buf[buffer].pages[pageIndex];
	if (!page) {
		page = popSpare();
		if (!page && !audioThreadFlag())
			page = createPage();
		if (!page) {
			setStatus("NO MEMORY");
			return false;
		}
		zeroPage(page);
		page->refs.store(1);
		buf[buffer].pages[pageIndex] = page;
	}
	else if (page->refs.load() > 1) {
		SamplerPage* copy = popSpare();
		if (!copy && !audioThreadFlag())
			copy = createPage();
		if (!copy) {
			setStatus("NO MEMORY");
			return false;
		}
		std::memcpy(copy->left, page->left, sizeof(float) * kPageFrames);
		std::memcpy(copy->right, page->right, sizeof(float) * kPageFrames);
		copy->refs.store(1);
		int previous = page->refs.fetch_sub(1);
		if (previous <= 1)
			pushGarbage(page);
		buf[buffer].pages[pageIndex] = copy;
		page = copy;
	}
	page->left[offset] = l;
	page->right[offset] = r;
	if (frame >= buf[buffer].frames)
		buf[buffer].frames = frame + 1;
	envFeed(buffer, frame, l, r);
	status[0] = 0;
	dirty[buffer].store(1);
	bump(buffer);
	return true;
}

void SamplerStore::bump(int buffer) {
	if (buffer < 0 || buffer > 1)
		return;
	gen[buffer].fetch_add(1);
}

void SamplerStore::envCoeffs() {
	float sr = envRate;
	if (sr < 1000.f)
		sr = 48000.f;
	envAtk = 1.f - std::exp(-1.f / (0.001f * sr));
	envRel = 1.f - std::exp(-1.f / (0.030f * sr));
}

void SamplerStore::envSetRate(float sr) {
	if (sr < 1000.f)
		sr = 48000.f;
	if (std::fabs(sr - envRate) < 0.5f)
		return;
	envRate = sr;
	envCoeffs();
	envInvalidate(0);
	envInvalidate(1);
}

void SamplerStore::envReset(int buffer) {
	if (buffer < 0 || buffer > 1)
		return;
	envSeq[buffer] = 0;
	envLevel[buffer] = 0.f;
	envBlocksN[buffer] = 0;
	envDirty[buffer].store(0);
}

void SamplerStore::envInvalidate(int buffer) {
	if (buffer < 0 || buffer > 1)
		return;
	envSeq[buffer] = -1;
	envBlocksN[buffer] = 0;
	envDirty[buffer].store(1);
}

void SamplerStore::envFeed(int buffer, int frame, float l, float r) {
	if (buffer < 0 || buffer > 1 || !envPeak[buffer] || frame < 0)
		return;
	if (envDirty[buffer].load())
		return;
	if (envSeq[buffer] < 0) {
		if (frame != 0) {
			envDirty[buffer].store(1);
			return;
		}
		envLevel[buffer] = 0.f;
		envSeq[buffer] = 0;
	}
	if (frame != envSeq[buffer]) {
		envSeq[buffer] = -1;
		envDirty[buffer].store(1);
		return;
	}
	float x = std::fabs(l) > std::fabs(r) ? std::fabs(l) : std::fabs(r);
	float level = envLevel[buffer];
	level += (x - level) * (x > level ? envAtk : envRel);
	envLevel[buffer] = level;
	int block = frame / kEnvBlock;
	if (block >= 0 && block < kEnvBlocks) {
		if ((frame % kEnvBlock) == 0 || level > envPeak[buffer][block])
			envPeak[buffer][block] = level;
		envBlocksN[buffer] = block + 1;
	}
	envSeq[buffer] = frame + 1;
}

void SamplerStore::envRebuild(int buffer) {
	if (buffer < 0 || buffer > 1 || !envPeak[buffer])
		return;
	unsigned stamp = gen[buffer].load();
	float level = 0.f;
	int n = buf[buffer].frames;
	int blocks = 0;
	for (int i = 0; i < n; i++) {
		float l = 0.f, r = 0.f;
		read(buffer, i, l, r);
		float x = std::fabs(l) > std::fabs(r) ? std::fabs(l) : std::fabs(r);
		level += (x - level) * (x > level ? envAtk : envRel);
		int block = i / kEnvBlock;
		if (block < 0 || block >= kEnvBlocks)
			break;
		if ((i % kEnvBlock) == 0 || level > envPeak[buffer][block])
			envPeak[buffer][block] = level;
		blocks = block + 1;
	}
	envLevel[buffer] = level;
	envBlocksN[buffer] = blocks;
	if (gen[buffer].load() != stamp) {
		envSeq[buffer] = -1;
		envDirty[buffer].store(1);
		return;
	}
	envSeq[buffer] = n;
	envDirty[buffer].store(0);
}

float SamplerStore::envMax(int buffer, int frame0, int frame1) const {
	if (buffer < 0 || buffer > 1 || !envPeak[buffer] || envBlocksN[buffer] <= 0)
		return 0.f;
	if (frame1 <= frame0)
		frame1 = frame0 + 1;
	if (frame0 < 0)
		frame0 = 0;
	int b0 = frame0 / kEnvBlock;
	int b1 = (frame1 - 1) / kEnvBlock;
	if (b0 < 0)
		b0 = 0;
	if (b1 >= envBlocksN[buffer])
		b1 = envBlocksN[buffer] - 1;
	if (b1 < b0)
		return 0.f;
	float m = 0.f;
	for (int b = b0; b <= b1; b++) {
		if (envPeak[buffer][b] > m)
			m = envPeak[buffer][b];
	}
	return m;
}

void SamplerStore::queueDiscard(SamplerTake* take) {
	if (!take)
		return;
	unsigned tail = discardTail.load();
	unsigned head = discardHead.load();
	if (tail - head >= 255) {
		retireTake(this, take);
		return;
	}
	discardSlots[tail & 255] = take;
	discardTail.store(tail + 1);
}

void SamplerStore::releaseUnused(int buffer) {
	if (insertMap[buffer].on)
		return;
	int start = origin[buffer];
	if (start < 0)
		start = 0;
	int end = start + buf[buffer].frames;
	int first = start / kPageFrames;
	int last = end > start ? (end - 1) / kPageFrames : -1;
	for (int i = 0; i < kMaxPages; i++) {
		if (i >= first && i <= last)
			continue;
		SamplerPage* page = buf[buffer].pages[i];
		if (!page)
			continue;
		buf[buffer].pages[i] = 0;
		int previous = page->refs.fetch_sub(1);
		if (previous <= 1)
			pushGarbage(page);
	}
}

void SamplerStore::setLength(int buffer, int frames) {
	if (buffer < 0 || buffer > 1)
		return;
	if (frames < 0)
		frames = 0;
	if (frames > kMaxPages * kPageFrames)
		frames = kMaxPages * kPageFrames;
	int shrinking = frames < buf[buffer].frames;
	buf[buffer].frames = frames;
	if (shrinking)
		releaseUnused(buffer);
	dirty[buffer].store(1);
	bump(buffer);
	envInvalidate(buffer);
}

void SamplerStore::setOrigin(int buffer, int value) {
	if (buffer < 0 || buffer > 1)
		return;
	if (value < 0)
		value = 0;
	origin[buffer] = value;
	releaseUnused(buffer);
	dirty[buffer].store(1);
	bump(buffer);
	envInvalidate(buffer);
}

void SamplerStore::armInsert(int buffer, int head, int added, int src, int base) {
	if (buffer < 0 || buffer > 1)
		return;
	insertMap[buffer].on = 1;
	insertMap[buffer].head = head;
	insertMap[buffer].added = added;
	insertMap[buffer].src = src;
	insertMap[buffer].base = base;
	flattenRequest.store(buffer);
}

void SamplerStore::clearInsert(int buffer) {
	if (buffer < 0 || buffer > 1)
		return;
	insertMap[buffer] = SamplerInsert();
	bump(buffer);
}

void SamplerStore::holdBuffer(SamplerTable& dst, int& originOut, SamplerInsert& mapOut, int buffer) {
	if (buffer < 0 || buffer > 1) {
		dst = SamplerTable();
		originOut = 0;
		mapOut = SamplerInsert();
		return;
	}
	dst = buf[buffer];
	originOut = origin[buffer];
	mapOut = insertMap[buffer];
	retainTable(dst);
}

void SamplerStore::dropHeld(SamplerTable& table) {
	releaseTable(this, table);
}

void SamplerStore::readHeld(const SamplerTable& table, int origin, const SamplerInsert& map, int frame, float& l, float& r) const {
	int physical = origin + frame;
	if (map.on) {
		if (frame < map.head)
			physical = map.base + frame;
		else if (frame < map.head + map.added)
			physical = map.src + (frame - map.head);
		else
			physical = map.base + map.head + (frame - map.head - map.added);
	}
	readPhysical(table, physical, l, r);
}

static void destroyTake(SamplerStore* store, SamplerTake* take) {
	if (!take)
		return;
	for (int i = 0; i < take->ownedCount; i++) {
		SamplerPage* page = take->owned[i];
		if (!page)
			continue;
		if (store)
			store->forgetPage(page);
		delete[] page->left;
		delete[] page->right;
		delete page;
	}
	delete take;
}

static void adoptTakePages(SamplerStore* store, SamplerTake* take) {
	for (int i = 0; i < take->ownedCount; i++) {
		store->extraOwned.push_back(take->owned[i]);
		take->owned[i] = 0;
	}
	take->ownedCount = 0;
}

// The worker owns extraOwned growth. The audio thread only sets keep and queues the take.
static void retireTake(SamplerStore* store, SamplerTake* take) {
	if (!take)
		return;
	if (take->keep)
		adoptTakePages(store, take);
	destroyTake(store, take);
}

void SamplerStore::installTake(SamplerTake* take) {
	if (!take)
		return;
	int buffer = take->buffer;
	if (buffer < 0 || buffer > 1) {
		queueDiscard(take);
		return;
	}
	releaseTable(this, buf[buffer]);
	buf[buffer] = take->table;
	origin[buffer] = 0;
	insertMap[buffer] = SamplerInsert();
	take->keep = 1;
	queueDiscard(take);
	status[0] = 0;
	dirty[buffer].store(1);
	bump(buffer);
	envInvalidate(buffer);
}

void SamplerStore::installFlatten(SamplerTake* take) {
	if (!take)
		return;
	int buffer = take->buffer;
	if (buffer < 0 || buffer > 1) {
		queueDiscard(take);
		return;
	}
	releaseTable(this, buf[buffer]);
	buf[buffer] = take->table;
	origin[buffer] = 0;
	insertMap[buffer] = SamplerInsert();
	take->keep = 1;
	queueDiscard(take);
	status[0] = 0;
	bump(buffer);
	envInvalidate(buffer);
}

void SamplerStore::serviceHandoff() {
	for (int b = 0; b < 2; b++) {
		SamplerTake* load = loadSlot[b].exchange(0);
		if (load)
			installTake(load);
	}
	SamplerTake* flat = flattenInbox.exchange(0);
	if (flat) {
		int buffer = flat->buffer;
		bool current = buffer >= 0 && buffer <= 1 && flat->flatten && flat->gen == gen[buffer].load();
		if (current)
			installFlatten(flat);
		else {
			bool again = buffer >= 0 && buffer <= 1 && insertMap[buffer].on != 0;
			queueDiscard(flat);
			if (again)
				flattenRequest.store(buffer);
		}
	}
	SamplerSnapshot* done = saveRelease.exchange(0);
	if (done) {
		releaseTable(this, done->table);
		int index = (int)(done - snapPool);
		if (index >= 0 && index < 2)
			snapBusy[index].store(0);
	}
}

void SamplerStore::publishSave(int buffer, int sampleRate, const char* path) {
	if (buffer < 0 || buffer > 1 || !path || saveInbox.load())
		return;
	SamplerSnapshot* snap = 0;
	for (int i = 0; i < 2; i++) {
		int expected = 0;
		if (snapBusy[i].compare_exchange_strong(expected, 1)) {
			snap = &snapPool[i];
			break;
		}
	}
	if (!snap)
		return;
	snap->table = buf[buffer];
	retainTable(snap->table);
	snap->origin = origin[buffer];
	snap->map = insertMap[buffer];
	snap->frames = buf[buffer].frames;
	snap->sampleRate = sampleRate > 0 ? sampleRate : 48000;
	std::snprintf(snap->path, sizeof(snap->path), "%s", path);
	unsigned seen = gen[buffer].load();
	saveInbox.store(snap);
	if (gen[buffer].load() == seen)
		dirty[buffer].store(0);
}

SamplerTake* SamplerStore::buildFlatten(int buffer) {
	if (buffer < 0 || buffer > 1 || !insertMap[buffer].on)
		return 0;
	int frames = buf[buffer].frames;
	if (frames < 1)
		return 0;
	unsigned seen = gen[buffer].load();
	SamplerTake* take = new SamplerTake();
	take->buffer = buffer;
	take->pooled = 0;
	take->flatten = 1;
	take->gen = seen;
	take->table.frames = frames;
	for (int i = 0; i < frames; i++) {
		float l, r;
		read(buffer, i, l, r);
		int pageIndex = i / kPageFrames;
		int offset = i - pageIndex * kPageFrames;
		if (pageIndex >= kMaxPages)
			break;
		if (!take->table.pages[pageIndex]) {
			SamplerPage* page = createPage();
			if (!page) {
				destroyTake(this, take);
				setStatus("NO MEMORY");
				return 0;
			}
			page->refs.store(1);
			take->table.pages[pageIndex] = page;
			if (take->ownedCount < kMaxPages)
				take->owned[take->ownedCount++] = page;
		}
		take->table.pages[pageIndex]->left[offset] = l;
		take->table.pages[pageIndex]->right[offset] = r;
	}
	if (!insertMap[buffer].on) {
		destroyTake(this, take);
		return 0;
	}
	if (gen[buffer].load() != seen) {
		flattenRequest.store(buffer);
		destroyTake(this, take);
		return 0;
	}
	return take;
}
