#ifndef PYOKO_H
#define PYOKO_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PyokoModel PyokoModel;
typedef struct PyokoStream PyokoStream;

/* Render directly. All weights are in [0, 1] except form.
   The sum of the vowels carries articulation strength. */
typedef struct PyokoFrame {
    uint64_t tick;   /* End of a 10 ms interval. Zero is the initial pose. */
    float vowels[5]; /* A, I, U, E, O (VRM aa, ih, ou, ee, oh) */
    float open;      /* Live2D ParamMouthOpenY */
    float form;      /* Live2D ParamMouthForm, rounded (-1) to spread (+1) */
    float closure;   /* Bilabial contact for /m/, /b/, /p/ */
    float speech;    /* Speech activity, including consonants */
} PyokoFrame;

uint32_t pyoko_abi_version(void);

/* Models can be shared across threads. Constructors return NULL on failure.
   The GGUF bytes can be released immediately after loading. */
PyokoModel *pyoko_model_bundled(void);
PyokoModel *pyoko_model_load(const uint8_t *bytes, size_t len);
size_t pyoko_model_lookahead(const PyokoModel *model); /* 10 ms ticks */
void pyoko_model_free(PyokoModel *model);

/* One mono source per stream, 8000 to 192000 Hz. A stream keeps its own
   model reference and must only be used from one thread at a time. */
PyokoStream *pyoko_stream_new(const PyokoModel *model, uint32_t sample_rate);
void pyoko_stream_free(PyokoStream *stream);

/* Push and flush return the frame count, -1 for invalid arguments or -2 for
   insufficient capacity. Errors leave the stream unchanged. Buffers must be
   aligned, valid and disjoint. Pass NULL and zero capacity to skip intermediate
   frames and retrieve the latest pose with pyoko_read. */

/* Reserve ceil(100.0 * len / sample_rate) frames for len mono float samples. */
ptrdiff_t pyoko_push(PyokoStream *stream, const float *pcm, size_t len,
                     PyokoFrame *output, size_t capacity);

/* Drain the final partial interval and lookahead. Reserve lookahead + 1 frames. */
ptrdiff_t pyoko_flush(PyokoStream *stream, PyokoFrame *output, size_t capacity);

/* Copy the latest frame. Returns false for NULL arguments. */
bool pyoko_read(const PyokoStream *stream, PyokoFrame *output);

/* Discard pending audio and return to the initial pose at tick zero. */
void pyoko_reset(PyokoStream *stream);

#ifdef __cplusplus
}
#endif

#endif
