#define SAMPLES_PER_ZERO_CROSSING 512
#define RESAMPLE_KAISER_BETA 8
#define NUMBER_OF_ZERO_CROSSINGS 6

class circular_buffer_t;

class resample_t {
public:
    resample_t(void);
    ~resample_t();
    resample_t(const resample_t&) = delete;
    resample_t& operator=(const resample_t&) = delete;
    int ccrma(circular_buffer_t *input,  
              circular_buffer_t *output, 
              double rho);
    // Drop the fractional input cursor. A new slice starts at its own origin.
    void reset();
private:
    void create_window(int number_of_zero_crossings);
    // windowed sinc
    TJBox_Float32 *h;
    double index_up;
    double index_dn;
};
