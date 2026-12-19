#include <math.h>
#include "types.h"
#include "debug.h"
#include "simd.h"
#include "circular.h"
#include "resample.h"

#define PI 3.14159265358979323846f

static inline int quickFloor(double value) {
	if (value < 0) {
		return (int)value - 1;
	}
	else {
		return (int)value;
	}
}

// kaiser
static unsigned int factorial(unsigned int x) {
	unsigned int accumulator;
	if (x <= 1) {
		return 1;
	}
	accumulator = x*factorial(x-1);
	return accumulator;
}

static TJBox_Float32 bessel(TJBox_Float32 x) {
	TJBox_Float32 y = 0;
	for (int k = 0; k < 10; k++) {
		y += pow(pow(x/2, k)/factorial((unsigned int)k), 2);
	}
	return y;
}

static TJBox_Float32 kaiser(int n, int M, int beta) {
	// see sasp/Kaiser_Window.html
	if (n > 0.5*(M-1)) {
		return 0.0;
	}
	else {
		return bessel(beta*sqrt(1 - pow((TJBox_Float32)n/((TJBox_Float32)M/2), 2)))/bessel((TJBox_Float32)beta);
	}
}

static TJBox_Float32 sinc(TJBox_Float32 x) {
	if (x == 0) {
		return 1;
	}
	else {
		return sin(PI*x)/(PI*x);
	}
}

resample_t::resample_t(void) {
	int h_size = SAMPLES_PER_ZERO_CROSSING*NUMBER_OF_ZERO_CROSSINGS;
	h = new TJBox_Float32[h_size];
	create_window(NUMBER_OF_ZERO_CROSSINGS);
    index_up = 0.0;
    index_dn = 0.0;
}

resample_t::~resample_t() {
	delete[] h;
}

void resample_t::reset() {
	index_up = 0.0;
	index_dn = 0.0;
}

void resample_t::create_window(int number_of_zero_crossings) {
	int h_size = SAMPLES_PER_ZERO_CROSSING*number_of_zero_crossings;
	int M = 2*h_size;
	int j = 0;
	for (TJBox_Float32 i = 0; i < number_of_zero_crossings; i += 1.0/SAMPLES_PER_ZERO_CROSSING) {
		h[j] = sinc(i)*kaiser(j, M, RESAMPLE_KAISER_BETA);
		//WriteDebug("w[%d] = %f, M = %d\n", j, h[j], M);
		j++;
	}
}

int resample_t::ccrma(circular_buffer_t *input,  
					  circular_buffer_t *output, 
					  double rho) {
	bool downsampling;
	if (rho < 1.0) {
		downsampling = true;
	}
	else {
		downsampling = false;
	}
	// ccrma.stanford.edu/~jos/resample
	int h_size = SAMPLES_PER_ZERO_CROSSING*NUMBER_OF_ZERO_CROSSINGS;
	// receive the index
	double i_double = 0.0;
	// latency calculation
	int k_max;
	if (!(rho > 1.0e-8) || rho > 1.0e6)
		rho = 1.0;
	if (downsampling) { // down
		double span = (double)NUMBER_OF_ZERO_CROSSINGS / rho;
		// A 10 V/oct jump is hundreds of times the kernel. Cap it so the
		// read stays inside the circular buffer and the block cannot hang.
		if (span > 4096.0)
			span = 4096.0;
		k_max = (int)ceil(span);
        i_double = index_dn;
	}
	else { // up
		k_max = NUMBER_OF_ZERO_CROSSINGS;
        i_double = index_up;
	}
	// process
	int j = 0;
    int in_size = input->offset();
	while (i_double < in_size) {
        float4x32 sum = {0.0, 0.0, 0.0, 0.0};
		int i_int = quickFloor(i_double);
		TJBox_Float32 frac = (TJBox_Float32)(i_double - i_int);
		// left side convolution
		TJBox_Float32 l_TJBox_Float32_incr;
		if (downsampling) { // down
			l_TJBox_Float32_incr = (TJBox_Float32)(rho*SAMPLES_PER_ZERO_CROSSING);
		}
		else { // up
			l_TJBox_Float32_incr = SAMPLES_PER_ZERO_CROSSING;
		}
		TJBox_Float32 l_TJBox_Float32 = frac*l_TJBox_Float32_incr;
		int k = 0;
		if (!(l_TJBox_Float32_incr > 1.0e-6f))
			l_TJBox_Float32 = h_size;
		while (l_TJBox_Float32 < h_size) {
			int l_int = (int)l_TJBox_Float32; // Always positive - floor(l_TJBox_Float32);
			if (l_int < 0 || l_int >= h_size)
				break;
			TJBox_Float32 eta = l_TJBox_Float32 - l_int;
			if (l_int+1 == h_size) {
                TJBox_Float32 mult = (1-eta)*h[l_int];
                float4x32 mult_vec = {mult, mult, mult, mult};
				sum += input->readSample(i_int-k-k_max)*mult_vec;
			}
			else {
                TJBox_Float32 mult = (1-eta)*h[l_int] + eta*h[l_int+1];
                float4x32 mult_vec = {mult, mult, mult, mult};
				sum += input->readSample(i_int-k-k_max)*mult_vec;
			}
			k++;
			l_TJBox_Float32 += l_TJBox_Float32_incr;
		}
		// right side convolution
		l_TJBox_Float32 = (1 - frac)*l_TJBox_Float32_incr;
		k = 0;
		if (!(l_TJBox_Float32_incr > 1.0e-6f))
			l_TJBox_Float32 = h_size;
		while (l_TJBox_Float32 < h_size) {
			int l_int = (int)l_TJBox_Float32; // Always positive - floor(l_TJBox_Float32);
			if (l_int < 0 || l_int >= h_size)
				break;
			TJBox_Float32 eta = l_TJBox_Float32 - l_int;
			if (l_int+1 == h_size) {
                TJBox_Float32 mult = (1-eta)*h[l_int];
                float4x32 mult_vec = {mult, mult, mult, mult};
				sum += input->readSample(i_int+1+k-k_max)*mult_vec;
			}
			else {
                TJBox_Float32 mult = (1-eta)*h[l_int] + eta*h[l_int+1];
                float4x32 mult_vec = {mult, mult, mult, mult};
				sum += input->readSample(i_int+1+k-k_max)*mult_vec;
			}
			k++;
			l_TJBox_Float32 += l_TJBox_Float32_incr;
		}
		if (downsampling) { // down
			TJBox_Float32 rho_float = (TJBox_Float32)rho;
            float4x32 rho_vec = {rho_float, rho_float, rho_float, rho_float};
			output->pushSample(rho_vec*sum);
		}
		else { // up
			output->pushSample(sum);
		}
		i_double += 1/rho;
		j++;
	}
	i_double -= in_size;
	input->moveTail((int)in_size);
	// store the index

    if (downsampling) { // down
        index_dn = i_double;
    }
    else { // up
        index_up = i_double;
    }
	return j;
}

