#pragma once
#include "sampler_pages.h"
#include <vector>

// WAV load, save, and sample-rate conversion.
// Decode and snapshot writes do not touch the spare queue. Installing a take
// is the audio thread's job. Rack history is recorded by the module, off
// that thread.
bool samplerWavWriteFile(const float* interleaved, int frames, int channels, int sampleRate, const char* path);
bool samplerWavReadFile(const char* path, float* interleaved, int maxFrames, int* frames, int* channels, int* sampleRate);
bool samplerDecodeWav(const char* path, int hostRate, int capFrames, std::vector<float>& left, std::vector<float>& right);
SamplerTake* samplerTakeFromFrames(int buffer, const std::vector<float>& left, const std::vector<float>& right);
bool samplerWriteSnapshot(const SamplerSnapshot& snap);
bool samplerStoreSaveWav(SamplerStore& store, int buffer, int sampleRate, const char* path);
bool samplerStoreLoadWav(SamplerStore& store, int buffer, const char* path, int hostRate);
void samplerResampleVectors(std::vector<float>& left, std::vector<float>& right, int fromRate, int toRate);
void samplerResample(SamplerStore& store, int buffer, int fromRate, int toRate);
