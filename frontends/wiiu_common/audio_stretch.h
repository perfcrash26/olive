// D2: a WSOLA time stretcher for the audio output (no Wii U dependencies; tests/host/stretch_test.cpp runs it on WAVs).
// Stereo int16 in, stereo int16 out. tempo t in [0.5, 1]: output lasts 1/t as long as the input, the pitch unchanged.
// Grains of N frames (Hann window, 50 % overlap: synthesis hop HS = N / 2) are taken from the input at analysis hop
// t x HS; each grain's start is moved within +-R frames to where it best continues the previous grain (normalised
// cross-correlation on a decimated mono signal), R growing with 1 - t. At t = 1, R = 0 and the windows sum to one: the
// output is the input (up to float rounding).
#pragma once
#include <stdint.h>

namespace audio_stretch {

class Stretch {
public:
    static constexpr int N = 1024, HS = N / 2, MAXR = 256;
    static constexpr int CAP = 16384;  // input frames held at most
    Stretch();
    int push(const int16_t *lr, int frames);  // appends; returns frames taken (the rest did not fit)
    int level() const;                        // input frames not yet passed by the analysis position
    int space() const { return CAP - in_n_; }
    // writes up to `frames` output frames at tempo t; returns how many (fewer when the input runs short)
    int produce(int16_t *out, int frames, float tempo);
    void reset();

private:
    float in_[CAP * 2];   // stereo, linear: frame 0 is the oldest kept
    int in_n_ = 0;        // frames held
    double apos_ = 0;     // the next grain's nominal start (frames into in_)
    int prev_ = -1;       // the previous grain's start (-1: none yet)
    float tail_[HS * 2];  // the previous grain's second half, windowed
    int16_t out_[HS * 2]; // one hop of output not yet handed out
    int out_n_ = 0, out_pos_ = 0;
    float win_[N];
    bool hop(float tempo);
    void compact();
};

}  // namespace audio_stretch
