/* Standalone tests: real RIFF parsing and conversion, no weights or GPU. */
#include "tsac_wrap.inc"
#include <math.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%d: %s\n", __LINE__, #x); return 1; } } while (0)

static FILE *scratch(void)
{
#ifdef _WIN32
    /* Microsoft's tmpfile may require write access to the drive root. */
    return fopen("test_wav_fixture.tmp", "w+bTD");
#else
    return tmpfile();
#endif
}

/* Two samples at +0.5 and -0.5. Exercise both ordinary and extensible fmt
 * chunks, metadata before fmt, and odd-sized metadata with RIFF padding. */
static int test_pcm(unsigned width, int extensible, unsigned rate)
{
    FILE *f = scratch();
    CHECK(f != NULL);
    uint8_t fmt[40] = {0};
    size_t fmt_size = extensible ? 40 : 16;
    fmt[0] = 1;
    fmt[2] = 1;
    wav_put32(fmt + 4, rate);
    wav_put32(fmt + 8, rate * width);
    fmt[12] = (uint8_t)width;
    fmt[14] = (uint8_t)(8 * width);
    if (extensible) {
        const uint8_t guid[] = {1,0,0,0,0,0,0x10,0,0x80,0,0,0xaa,0,0x38,0x9b,0x71};
        fmt[0] = 0xfe;
        fmt[1] = 0xff;
        fmt[16] = 22;
        fmt[18] = fmt[14];
        fmt[20] = 4;
        memcpy(fmt + 24, guid, 16);
    }
    uint8_t data[8] = {0};
    data[width - 1] = width == 1 ? 192 : 64;
    data[2 * width - 1] = width == 1 ? 64 : 192;
    uint8_t header[] = "RIFF....WAVEJUNK\004\0\0\0skipfmt ....";
    uint8_t extra[] = "JUNK\003\0\0\0abc\0data....";
    wav_put32(header + 4, (uint32_t)(sizeof(header) + sizeof(extra) + fmt_size + width * 2 - 10));
    wav_put32(header + 28, (uint32_t)fmt_size);
    wav_put32(extra + 16, width * 2);
    CHECK(fwrite(header, sizeof(header) - 1, 1, f) == 1);
    CHECK(fwrite(fmt, fmt_size, 1, f) == 1);
    CHECK(fwrite(extra, sizeof(extra) - 1, 1, f) == 1);
    CHECK(fwrite(data, width, 2, f) == 2);
    rewind(f);
    int frames = 0, ch = 0;
    float *pcm = NULL;
    int ret = wav_read(f, &pcm, &frames, &ch);
    if (rate == 44100) {
        CHECK(ret == TSAC_OK && frames == 2 && ch == 1);
        CHECK(pcm[0] == 0.5f && pcm[1] == -0.5f);
    } else CHECK(ret == TSAC_ERR_FORMAT && pcm == NULL);
    free(pcm);
    CHECK(fclose(f) == 0);
    return 0;
}

int main(void)
{
    for (unsigned width = 1; width <= 4; width++) {
        CHECK(test_pcm(width, 0, 44100) == 0);
        CHECK(test_pcm(width, 1, 44100) == 0);
    }
    CHECK(test_pcm(2, 0, 48000) == 0);
    const float src[4] = {0.125f, -0.25f, -1.0f, 1.0f};
    float *pcm = NULL;
    int frames = 0, ch = 0;
    FILE *f = scratch();
    CHECK(f != NULL);
    CHECK(wav_write(f, src, 2, 2) == TSAC_OK);
    rewind(f);
    CHECK(wav_read(f, &pcm, &frames, &ch) == TSAC_OK);
    CHECK(frames == 2 && ch == 2 && !memcmp(pcm, src, sizeof(src)));
    free(pcm);
    CHECK(fclose(f) == 0);
    CHECK(wav_fits_riff(977205u * 512u, 2));
    CHECK(!wav_fits_riff(1048576u * 512u, 2));
    CHECK(!wav_fits_riff(2097152u * 512u, 1));
    return 0;
}
