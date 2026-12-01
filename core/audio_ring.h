/* SPDX-License-Identifier: AGPL-3.0-only */
/*
 * The game's sound, for the server: the wrapped core's samples as it sends them (before the
 * pause's fade), in a shared ring file next to the frames' (PALIMPSEST_AUDIO, default
 * palimpsest-audio in the temporary folder; "off" turns it off).
 *
 * The file is a header, then AUDIO_MARKS positions, then the ring of int16 stereo samples:
 *   magic "PLMPAUD1", the sample rate (double), the ring's length in stereo frames, AUDIO_MARKS,
 *   `written`: stereo frames written since the file was made (the ring holds the last
 *   `capacity` of them, frame k at k % capacity), and `seq`: the video frame's number (the frames
 *   ring's) when they were.
 * marks[s % AUDIO_MARKS] is `written` when video frame s was kept: the sound and the picture line
 * up to the frame. `written` is stored after the samples, with release order, so a reader that
 * reads it first (acquire) never takes samples not yet there; a reader more than `capacity`
 * behind has lost the oldest ones.
 *
 * Included once, by palimpsest_core.c, after map_shared and shared_path.
 */

struct audio_header {
    char magic[8];      /* "PLMPAUD1" */
    double rate;        /* samples per second, as the core's av info gave it */
    uint32_t capacity;  /* stereo frames in the ring */
    uint32_t marks;     /* AUDIO_MARKS */
    uint64_t written;   /* stereo frames written since the file was made */
    uint64_t seq;       /* the video frame's number at the last write */
};

#define AUDIO_CAPACITY (1u << 20)  /* about 24 s at 44.1 kHz, 4 MB: the server reads every few tens of ms */
#define AUDIO_MARKS 4096           /* about 68 s of video frames at 60 fps */

static uint8_t *audio_map;   /* the shared file, or NULL */
static bool audio_asked;     /* the file was made, or found off */
static uint64_t *audio_marks;
static int16_t *audio_ring;

static void audio_ring_open(double rate) {
    audio_asked = true;
    const char *v = getenv("PALIMPSEST_AUDIO");
    if (v && !strcmp(v, "off")) return;
    char path[1024];
    bool kept;
    size_t len = sizeof(struct audio_header) + AUDIO_MARKS * sizeof(uint64_t) + (size_t)AUDIO_CAPACITY * 4;
    audio_map = map_channel(CH_AUDIO, shared_path("PALIMPSEST_AUDIO", "palimpsest-audio", path, sizeof path), len, &kept);
    if (!audio_map) {
        fprintf(stderr, "[palimpsest] cannot map the audio ring %s\n", path);
        return;
    }
    memset(audio_map, 0, len);
    struct audio_header h = { .rate = rate, .capacity = AUDIO_CAPACITY, .marks = AUDIO_MARKS };
    memcpy(h.magic, "PLMPAUD1", 8);
    memcpy(audio_map, &h, sizeof h);
    audio_marks = (uint64_t *)(audio_map + sizeof h);
    audio_ring = (int16_t *)(audio_marks + AUDIO_MARKS);
}

/* The core's samples, `frames` stereo frames of them. */
static void audio_ring_write(const int16_t *data, size_t frames, double rate, uint64_t seq) {
    if (!audio_asked) audio_ring_open(rate);
    if (!audio_map || !frames) return;
    struct audio_header *h = (struct audio_header *)audio_map;
    uint64_t at = h->written;
    if (frames > AUDIO_CAPACITY) { data += 2 * (frames - AUDIO_CAPACITY); at += frames - AUDIO_CAPACITY; frames = AUDIO_CAPACITY; }
    size_t k = (size_t)(at % AUDIO_CAPACITY), first = AUDIO_CAPACITY - k < frames ? AUDIO_CAPACITY - k : frames;
    memcpy(audio_ring + 2 * k, data, first * 4);
    if (first < frames) memcpy(audio_ring, data + 2 * first, (frames - first) * 4);
    h->seq = seq;
    __atomic_store_n(&h->written, at + frames, __ATOMIC_RELEASE);
}

/* Video frame `seq` was kept: where the sound stood then. */
static void audio_ring_mark(uint64_t seq) {
    if (!audio_map) return;
    struct audio_header *h = (struct audio_header *)audio_map;
    __atomic_store_n(&audio_marks[seq % AUDIO_MARKS], __atomic_load_n(&h->written, __ATOMIC_RELAXED), __ATOMIC_RELEASE);
}
