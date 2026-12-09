// D2: WSOLA time stretcher (see audio_stretch.h)
#include "audio_stretch.h"

#include <math.h>
#include <string.h>

namespace audio_stretch {

Stretch::Stretch()
{
    for (int n = 0; n < N; n++) win_[n] = 0.5f - 0.5f * cosf(6.2831853f * (float)n / (float)N);  // periodic Hann: halves sum to 1
    reset();
}

void Stretch::reset()
{
    in_n_ = 0, apos_ = 0, prev_ = -1, out_n_ = out_pos_ = 0;
    memset(tail_, 0, sizeof tail_);
}

int Stretch::push(const int16_t *lr, int frames)
{
    if (frames > CAP - in_n_) compact();
    if (frames > CAP - in_n_) frames = CAP - in_n_;
    float *d = &in_[in_n_ * 2];
    for (int i = 0; i < frames * 2; i++) d[i] = (float)lr[i];
    in_n_ += frames;
    return frames;
}

int Stretch::level() const
{
    const int a = (int)apos_;
    return in_n_ > a ? in_n_ - a : 0;
}

// drop input no longer reachable: before the earliest grain start a search may pick and the previous grain's
// continuation
void Stretch::compact()
{
    int keep = (int)apos_ - MAXR;
    if (prev_ >= 0 && prev_ + HS < keep) keep = prev_ + HS;
    if (keep <= 0) return;
    if (keep > in_n_) keep = in_n_;
    memmove(in_, &in_[keep * 2], (size_t)(in_n_ - keep) * 2 * sizeof(float));
    in_n_ -= keep, apos_ -= keep;
    if (prev_ >= 0) prev_ -= keep;
}

// one synthesis hop (HS output frames) into out_; false when the input is too short
bool Stretch::hop(float tempo)
{
    if (tempo > 1.0f) tempo = 1.0f;
    if (tempo < 0.5f) tempo = 0.5f;
    int r = (int)((1.0f - tempo) * 1024.0f) & ~1;
    if (r > MAXR) r = MAXR;
    const int a = (int)apos_;
    if (a + N > in_n_) return false;
    if (a + r + N > in_n_) r = (in_n_ - a - N) & ~1;  // short input: a narrower search rather than a gap
    if (prev_ >= 0 && prev_ + HS + N / 2 > in_n_) return false;
    int best = a;
    if (r > 0 && prev_ >= 0) {  // where the grain best continues the previous one (mono, every 4th frame)
        const int target = prev_ + HS, L = N / 2;
        float bc = -2.0f;
        for (int d = -r; d <= r; d += 2) {
            const int s = a + d;
            if (s < 0) continue;
            float c = 0, e = 1e-3f;
            for (int k = 0; k < L; k += 4) {
                const float x = in_[(s + k) * 2] + in_[(s + k) * 2 + 1];
                const float y = in_[(target + k) * 2] + in_[(target + k) * 2 + 1];
                c += x * y, e += x * x;
            }
            const float nc = c / sqrtf(e);
            if (nc > bc) bc = nc, best = s;
        }
    }
    const float *g = &in_[best * 2];
    for (int n = 0; n < HS; n++) {
        for (int c = 0; c < 2; c++) {
            float v = tail_[n * 2 + c] + g[n * 2 + c] * win_[n];
            v = v > 32767.0f ? 32767.0f : v < -32768.0f ? -32768.0f : v;
            out_[n * 2 + c] = (int16_t)lrintf(v);
            tail_[n * 2 + c] = g[(HS + n) * 2 + c] * win_[HS + n];
        }
    }
    out_n_ = HS, out_pos_ = 0;
    prev_ = best;
    apos_ += (double)HS * tempo;
    if (apos_ - MAXR > CAP / 2) compact();
    return true;
}

int Stretch::produce(int16_t *out, int frames, float tempo)
{
    int done = 0;
    while (done < frames) {
        if (out_pos_ == out_n_ && !hop(tempo)) break;
        int n = out_n_ - out_pos_;
        if (n > frames - done) n = frames - done;
        memcpy(&out[done * 2], &out_[out_pos_ * 2], (size_t)n * 2 * sizeof(int16_t));
        out_pos_ += n, done += n;
    }
    return done;
}

}  // namespace audio_stretch
