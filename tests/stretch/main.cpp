// D2 gate: the WSOLA stretcher (frontends/wiiu_common/audio_stretch.cpp) on synthetic stereo signals.
// 1. tempo 1: the output is the input (after the first hop's fade-in), within 1 LSB
// 2. tempo 0.6 / 0.75: the output lasts 1/t as long; a 440 Hz tone keeps its pitch (zero crossings within 1 %);
//    no jumps larger than the tone's own sample-to-sample steps x 1.5 (no splices)
#include "../../frontends/wiiu_common/audio_stretch.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>

static std::vector<int16_t> tone(int frames, double hz, double amp)
{
    std::vector<int16_t> v(frames * 2);
    for (int i = 0; i < frames; i++) {
        const double s = amp * sin(2 * M_PI * hz * i / 48000.0);
        v[i * 2] = (int16_t)lrint(s), v[i * 2 + 1] = (int16_t)lrint(s * 0.5);
    }
    return v;
}

// feeds the input in 144-frame pieces (as the AX callback would), pulls output in 144-frame pieces
static std::vector<int16_t> run(const std::vector<int16_t> &in, float t)
{
    static audio_stretch::Stretch st;
    st.reset();
    std::vector<int16_t> out;
    const int frames = (int)in.size() / 2;
    int fed = 0;
    int16_t buf[144 * 2];
    for (;;) {
        while (fed < frames && st.level() < 4096) {
            const int n = frames - fed < 144 ? frames - fed : 144;
            fed += st.push(&in[fed * 2], n);
        }
        const int got = st.produce(buf, 144, t);
        out.insert(out.end(), buf, buf + got * 2);
        if (got < 144 && fed >= frames) break;
    }
    return out;
}

int main()
{
    int fails = 0;
    const int F = 48000 * 2;
    {  // identity
        std::vector<int16_t> in = tone(F, 440, 12000), ch = tone(F, 3170, 6000);
        for (size_t i = 0; i < in.size(); i++) in[i] = (int16_t)(in[i] + ch[i] + (int)((i * 7919) % 2001) - 1000);
        std::vector<int16_t> out = run(in, 1.0f);
        int maxd = 0;
        const size_t n = std::min(in.size(), out.size());
        for (size_t i = audio_stretch::Stretch::HS * 2; i < n; i++) maxd = std::max(maxd, abs(in[i] - out[i]));
        const bool ok = maxd <= 1 && out.size() + audio_stretch::Stretch::N * 2 >= in.size();
        printf("stretch tempo 1.00: %zu of %zu frames out, max diff %d: %s\n", out.size() / 2, in.size() / 2, maxd, ok ? "ok" : "FAIL");
        fails += !ok;
    }
    for (float t : {0.75f, 0.6f, 0.5f}) {
        std::vector<int16_t> in = tone(F, 440, 12000), out = run(in, t);
        const double want = (double)(in.size() / 2) / t, got = (double)(out.size() / 2);
        int zc = 0, jump = 0;
        const size_t a = 4096, b = out.size() / 2 - 4096;  // away from the ends
        for (size_t i = a + 1; i < b; i++) {
            if ((out[(i - 1) * 2] < 0) != (out[i * 2] < 0)) zc++;
            jump = std::max(jump, abs(out[i * 2] - out[(i - 1) * 2]));
        }
        const double hz = zc / 2.0 / ((double)(b - a - 1) / 48000.0);
        const int tone_step = (int)ceil(12000 * 2 * M_PI * 440 / 48000.0);
        const bool ok = fabs(got - want) < want * 0.02 && fabs(hz - 440) < 4.4 && jump <= tone_step * 3 / 2;
        printf("stretch tempo %.2f: %.0f frames out (want %.0f), tone %.1f Hz, largest step %d (tone %d): %s\n", t, got, want, hz,
               jump, tone_step, ok ? "ok" : "FAIL");
        fails += !ok;
    }
    printf(fails ? "stretch: FAIL\n" : "stretch: PASS\n");
    return fails != 0;
}
