#include "XFXChain.hpp"

Plugin* pluginInstance;

void init(rack::Plugin* p) {
	pluginInstance = p;
	p->addModel(modelXFXChain);
	p->addModel(modelXFXSampler);
}
